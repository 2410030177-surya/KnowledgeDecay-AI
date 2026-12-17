"""Candidate passage selection and metadata-aware NLI contradiction detection."""

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from config.settings import Settings
from src.analysis.nli_classifier import LocalNLIClassifier, NLIModelError, NLIPrediction
from src.db.repository import ContradictionFindingRecord, DocumentRepository
from src.embeddings.vector_store import FaissVectorStore


@dataclass(frozen=True)
class ContradictionScanResult:
    """Summary returned after scanning indexed documents for potential contradictions."""

    status: str  # "success", "empty_index", "up_to_date", or "error"
    message: str
    documents_scanned: int = 0
    chunks_evaluated: int = 0
    candidate_pairs_analyzed: int = 0
    new_findings_stored: int = 0
    total_findings: int = 0
    elapsed_seconds: float = 0.0
    findings: list[dict[str, Any]] = field(default_factory=list)


def _has_sufficient_factual_content(text: str) -> bool:
    """Skip very short heading-only or non-factual fragments from candidate comparison."""
    cleaned = (text or "").strip()
    if len(cleaned) < 20:
        return False
    return len(cleaned.split()) >= 4


def _dates_are_disjoint(doc_a: dict[str, Any], doc_b: dict[str, Any]) -> bool:
    """Return True when both documents have non-overlapping effective date windows."""
    start_a = doc_a.get("effective_start_date")
    end_a = doc_a.get("effective_end_date")
    start_b = doc_b.get("effective_start_date")
    end_b = doc_b.get("effective_end_date")

    if end_a and start_b and end_a < start_b:
        return True
    if end_b and start_a and end_b < start_a:
        return True
    return False


def _classify_finding_context(
    chunk_a: dict[str, Any],
    chunk_b: dict[str, Any],
    nli: NLIPrediction,
    contradiction_threshold: float,
    ambiguous_threshold: float,
) -> tuple[str, str, str] | None:
    """Apply scope, date, approval, and probability thresholds to NLI output.

    Returns (conflict_category, review_status, review_reason) or None if the pair
    shows no contradiction signal worth storing.
    """
    is_strong_contradiction = (
        nli.label == "contradiction" and nli.contradiction_prob >= contradiction_threshold
    )
    is_ambiguous = nli.contradiction_prob >= ambiguous_threshold

    if not is_strong_contradiction and not is_ambiguous:
        return None

    # 1. Check historical / superseded / non-approved status first.
    doc_a_id = chunk_a["doc_id"]
    doc_b_id = chunk_b["doc_id"]
    supersedes_link = (
        chunk_a.get("superseded_doc_id") == doc_b_id
        or chunk_b.get("superseded_doc_id") == doc_a_id
    )
    non_approved = (
        chunk_a.get("approval_status") != "Approved"
        or chunk_b.get("approval_status") != "Approved"
    )
    disjoint_dates = _dates_are_disjoint(chunk_a, chunk_b)

    if supersedes_link or non_approved or disjoint_dates:
        return (
            "historical_or_non_current",
            "needs_review_historical",
            (
                "Textual conflict across separate effective dates, supersession links, or "
                f"non-approved statuses ({chunk_a['approval_status']} vs {chunk_b['approval_status']}); "
                "flagged for review rather than confirmed as an active contradiction."
            ),
        )

    # 2. Check whether the two documents govern different applicable scopes.
    scope_a = (chunk_a.get("applicable_scope") or "").strip()
    scope_b = (chunk_b.get("applicable_scope") or "").strip()
    if scope_a and scope_b and scope_a.lower() != scope_b.lower():
        return (
            "scope_difference",
            "needs_review_scope",
            (
                f"Textual difference across separate scopes ('{scope_a}' vs '{scope_b}'); "
                "verify whether both policies legitimately apply to different groups or regions."
            ),
        )

    # 3. Active, same-scope documents: require bidirectional agreement for high-confidence conflict.
    if is_strong_contradiction and nli.bidirectional_agreement:
        return (
            "potential_contradiction",
            "pending_review",
            (
                f"High bidirectional NLI contradiction probability ({nli.contradiction_prob:.3f}, "
                f"direction {nli.direction}) across active documents with matching scope "
                f"('{scope_a or 'unspecified'}'). Requires human policy review."
            ),
        )

    reason_note = (
        "Directional NLI disagreement (only one premise->hypothesis direction predicted "
        "contradiction); flagged as ambiguous for human review."
        if is_strong_contradiction and not nli.bidirectional_agreement
        else (
            f"Moderate/ambiguous contradiction score ({nli.contradiction_prob:.3f}, NLI label "
            f"'{nli.label}', direction {nli.direction}). Flagged for human review."
        )
    )
    return (
        "ambiguous_conflict",
        "needs_review_ambiguous",
        reason_note,
    )


class ContradictionDetector:
    """Detects potential cross-document contradictions using FAISS candidates + CPU NLI."""

    def __init__(
        self,
        settings: Settings,
        repository: DocumentRepository,
        vector_store: FaissVectorStore,
        nli_classifier: LocalNLIClassifier,
        llm_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.vector_store = vector_store
        self.nli_classifier = nli_classifier
        self.llm_client = llm_client

    def _select_candidate_pairs(
        self,
        chunks: list[dict[str, Any]],
        min_similarity: float,
        max_candidates_per_chunk: int,
        skip_existing: bool,
    ) -> tuple[list[tuple[dict[str, Any], dict[str, Any], float]], str | None]:
        """Select unique cross-document chunk pairs above min_similarity using FAISS."""
        index, load_err = self.vector_store.load_index()
        if index is None:
            return [], f"Vector index unavailable: {load_err} Please index your documents first."
        if index.ntotal == 0:
            return [], "FAISS vector index is empty. Index your documents before scanning."

        consistency = self.vector_store.verify_consistency()
        if not consistency["is_consistent"]:
            return [], (
                "FAISS index and SQLite chunk records are out of sync. "
                "Please rebuild the FAISS index before scanning for contradictions."
            )

        chunk_by_faiss_id = {int(c["faiss_id"]): c for c in chunks}
        existing_pair_keys = (
            self.repository.get_existing_finding_pair_keys() if skip_existing else set()
        )

        seen_pairs: set[str] = set()
        candidate_pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []

        # Query enough neighbors to still find cross-document candidates after filtering same-doc hits.
        search_k = min(int(index.ntotal), max(max_candidates_per_chunk * 4, 8))

        for chunk_i in chunks:
            if not _has_sufficient_factual_content(chunk_i["chunk_text"]):
                continue

            fid_i = int(chunk_i["faiss_id"])
            try:
                vec = np.asarray(index.reconstruct(fid_i), dtype=np.float32).reshape(1, -1)
            except Exception:
                # Fallback if index type does not support reconstruct.
                vec = self.vector_store.embedder.embed_texts([chunk_i["chunk_text"]])

            scores, neighbor_ids = index.search(vec, search_k)
            added_for_chunk = 0

            for score, raw_id in zip(scores[0], neighbor_ids[0]):
                fid_j = int(raw_id)
                if fid_j == -1 or fid_j == fid_i:
                    continue
                if float(score) < min_similarity:
                    continue

                chunk_j = chunk_by_faiss_id.get(fid_j)
                if chunk_j is None:
                    continue
                # Compare across different documents only; avoid self-comparisons.
                if chunk_j["doc_id"] == chunk_i["doc_id"]:
                    continue
                if not _has_sufficient_factual_content(chunk_j["chunk_text"]):
                    continue

                # Canonical pair ordering avoids duplicate (A, B) and (B, A) evaluations.
                if chunk_i["chunk_id"] < chunk_j["chunk_id"]:
                    left, right = chunk_i, chunk_j
                else:
                    left, right = chunk_j, chunk_i

                pair_key = f"{left['chunk_id']}::{right['chunk_id']}"
                if pair_key in seen_pairs or pair_key in existing_pair_keys:
                    continue

                seen_pairs.add(pair_key)
                candidate_pairs.append((left, right, float(score)))
                added_for_chunk += 1
                if added_for_chunk >= max_candidates_per_chunk:
                    break

        return candidate_pairs, None

    def scan_documents(
        self,
        min_similarity: float | None = None,
        contradiction_threshold: float | None = None,
        ambiguous_threshold: float | None = None,
        max_candidates_per_chunk: int | None = None,
        rescan_all: bool = False,
        unload_after_scan: bool = True,
    ) -> ContradictionScanResult:
        """Run two-stage candidate selection and CPU NLI contradiction detection."""
        t0 = time.perf_counter()

        sim_threshold = (
            self.settings.nli_candidate_min_similarity
            if min_similarity is None
            else min_similarity
        )
        contra_thresh = (
            self.settings.nli_contradiction_threshold
            if contradiction_threshold is None
            else contradiction_threshold
        )
        ambig_thresh = (
            self.settings.nli_ambiguous_threshold
            if ambiguous_threshold is None
            else ambiguous_threshold
        )
        max_cands = (
            self.settings.nli_max_candidates_per_chunk
            if max_candidates_per_chunk is None
            else max_candidates_per_chunk
        )

        config_sig = json.dumps(
            {
                "min_similarity": round(float(sim_threshold), 4),
                "contradiction_threshold": round(float(contra_thresh), 4),
                "ambiguous_threshold": round(float(ambig_thresh), 4),
                "max_candidates_per_chunk": int(max_cands),
            },
            sort_keys=True,
        )
        previous_sig = self.repository.get_scan_state("contradiction_scan_config")
        thresholds_changed = previous_sig is not None and previous_sig != config_sig
        effective_rescan = rescan_all or thresholds_changed

        # Memory guard: unload Ollama LLM and CPU embedder so only one heavy model loads at a time.
        if self.llm_client is not None:
            self.llm_client.unload_model()

        chunks = self.repository.get_all_indexed_chunks_with_docs()
        docs_count = len({c["doc_id"] for c in chunks})
        if not chunks:
            return ContradictionScanResult(
                status="empty_index",
                message="No indexed document chunks found. Upload and index documents first.",
                elapsed_seconds=time.perf_counter() - t0,
            )

        if docs_count < 2:
            return ContradictionScanResult(
                status="up_to_date",
                message="At least two distinct indexed documents are needed for cross-document checks.",
                documents_scanned=docs_count,
                chunks_evaluated=len(chunks),
                total_findings=len(self.repository.list_contradiction_findings()),
                elapsed_seconds=time.perf_counter() - t0,
            )

        if effective_rescan:
            self.repository.clear_contradiction_findings()

        candidate_pairs, select_err = self._select_candidate_pairs(
            chunks=chunks,
            min_similarity=sim_threshold,
            max_candidates_per_chunk=max_cands,
            skip_existing=not effective_rescan,
        )

        # Ensure embedding model is unloaded before loading the NLI model.
        if self.vector_store.embedder.is_loaded:
            self.vector_store.embedder.unload()

        if select_err is not None:
            return ContradictionScanResult(
                status="empty_index",
                message=select_err,
                documents_scanned=docs_count,
                chunks_evaluated=len(chunks),
                elapsed_seconds=time.perf_counter() - t0,
            )

        if not candidate_pairs:
            now_empty_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self.repository.set_scan_state("contradiction_scan_config", config_sig, now_empty_iso)
            self.repository.set_scan_state(
                "contradiction_assessed_docs",
                json.dumps(sorted({c["doc_id"] for c in chunks})),
                now_empty_iso,
            )
            from src.analysis.health_dashboard import record_analysis_health_snapshot

            record_analysis_health_snapshot(self.repository, "contradiction")
            existing_findings = self.repository.list_contradiction_findings()
            return ContradictionScanResult(
                status="up_to_date",
                message="No new cross-document candidate pairs exceeded the similarity threshold.",
                documents_scanned=docs_count,
                chunks_evaluated=len(chunks),
                candidate_pairs_analyzed=0,
                new_findings_stored=0,
                total_findings=len(existing_findings),
                elapsed_seconds=time.perf_counter() - t0,
                findings=existing_findings,
            )

        # Stage 2: Run bidirectional NLI on candidate pairs in batches, then unload model.
        pair_inputs: list[tuple[str, str]] = []
        for left, right, _ in candidate_pairs:
            pair_inputs.append((left["chunk_text"], right["chunk_text"]))
            pair_inputs.append((right["chunk_text"], left["chunk_text"]))

        try:
            all_preds = self.nli_classifier.predict_pairs(pair_inputs)
        except (NLIModelError, ValueError) as exc:
            return ContradictionScanResult(
                status="error",
                message=str(exc),
                documents_scanned=docs_count,
                chunks_evaluated=len(chunks),
                elapsed_seconds=time.perf_counter() - t0,
            )
        finally:
            if unload_after_scan:
                self.nli_classifier.unload()

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        new_records: list[ContradictionFindingRecord] = []

        for idx, (left, right, sim_score) in enumerate(candidate_pairs):
            fwd_pred = all_preds[2 * idx]
            bwd_pred = all_preds[2 * idx + 1]
            combined = self.nli_classifier.select_bidirectional_result(fwd_pred, bwd_pred)

            classified = _classify_finding_context(
                chunk_a=left,
                chunk_b=right,
                nli=combined,
                contradiction_threshold=contra_thresh,
                ambiguous_threshold=ambig_thresh,
            )
            if classified is None:
                continue

            conflict_category, review_status, review_reason = classified
            pair_key = f"{left['chunk_id']}::{right['chunk_id']}"
            new_records.append(
                ContradictionFindingRecord(
                    finding_id=f"CONF-{uuid.uuid4().hex[:8].upper()}",
                    pair_key=pair_key,
                    doc_id_a=left["doc_id"],
                    doc_id_b=right["doc_id"],
                    chunk_id_a=left["chunk_id"],
                    chunk_id_b=right["chunk_id"],
                    page_number_a=int(left["page_number"]),
                    page_number_b=int(right["page_number"]),
                    section_a=left.get("section_heading"),
                    section_b=right.get("section_heading"),
                    passage_a=left["chunk_text"],
                    passage_b=right["chunk_text"],
                    nli_label=combined.label,
                    contradiction_prob=combined.contradiction_prob,
                    entailment_prob=combined.entailment_prob,
                    neutral_prob=combined.neutral_prob,
                    similarity_score=sim_score,
                    conflict_category=conflict_category,
                    review_reason=review_reason,
                    review_status=review_status,
                    detected_at=now_iso,
                )
            )

        inserted = self.repository.save_contradiction_findings(new_records)
        self.repository.set_scan_state("contradiction_scan_config", config_sig, now_iso)
        self.repository.set_scan_state(
            "contradiction_assessed_docs",
            json.dumps(sorted({c["doc_id"] for c in chunks})),
            now_iso,
        )
        from src.analysis.health_dashboard import record_analysis_health_snapshot

        record_analysis_health_snapshot(self.repository, "contradiction")
        all_findings = self.repository.list_contradiction_findings()
        elapsed = time.perf_counter() - t0

        return ContradictionScanResult(
            status="success",
            message=(
                f"Scanned {docs_count} document(s), analyzed {len(candidate_pairs)} candidate "
                f"pair(s), and stored {inserted} new potential finding(s)."
            ),
            documents_scanned=docs_count,
            chunks_evaluated=len(chunks),
            candidate_pairs_analyzed=len(candidate_pairs),
            new_findings_stored=inserted,
            total_findings=len(all_findings),
            elapsed_seconds=elapsed,
            findings=all_findings,
        )
