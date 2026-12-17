"""Metadata-, authority-, and NLI-aware outdated information detector."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import numpy as np

from config.settings import Settings
from src.analysis.nli_classifier import LocalNLIClassifier, NLIModelError
from src.db.repository import DocumentRepository, OutdatedFindingRecord
from src.embeddings.vector_store import FaissVectorStore

_TIER4_EXEC_KEYWORDS = (
    "executive",
    "board",
    "ceo",
    "cfo",
    "cto",
    "ciso",
    "legal",
    "general counsel",
    "regulatory",
    "audit committee",
)
_TIER1_SECONDARY_KEYWORDS = (
    "faq",
    "support",
    "helpdesk",
    "wiki",
    "knowledge base",
    "newsletter",
    "memo",
    "notes",
    "blog",
)
_TIER2_SOP_KEYWORDS = ("sop", "handbook", "manual", "procedure", "operations", "runbook")
_TIER3_POLICY_CATEGORIES = frozenset(
    {"Policy", "Compliance", "HR", "IT Security", "Finance", "Engineering"}
)
_TIER3_POLICY_KEYWORDS = (
    "corporate policy",
    "policy office",
    "compliance",
    "hr",
    "human resources",
    "it security",
    "security",
    "finance",
    "engineering",
)


def parse_reference_date(raw_date: date | str | None = None) -> date:
    """Validate and convert an explicit reference date (defaults to today's local date)."""
    if raw_date is None:
        return date.today()
    if isinstance(raw_date, datetime):
        return raw_date.date()
    if isinstance(raw_date, date):
        return raw_date
    cleaned = str(raw_date).strip()
    if not cleaned:
        return date.today()
    return date.fromisoformat(cleaned)


def _parse_optional_date(raw: str | None) -> date | None:
    if not raw:
        return None
    stripped = str(raw).strip()
    return date.fromisoformat(stripped) if stripped else None


def compute_authority_rank(doc: dict[str, Any]) -> tuple[int, str]:
    """Return an explainable (tier, tier_label) authority rank from document metadata.

    Version numbers are intentionally excluded so version strings alone never
    determine policy authority.
    """
    authority = (doc.get("source_authority") or "").strip().lower()
    category = (doc.get("category") or "").strip()
    title = (doc.get("doc_title") or doc.get("title") or "").strip().lower()
    combined = f"{authority} {title}".strip()

    if any(kw in authority for kw in _TIER4_EXEC_KEYWORDS):
        return 4, "Executive / Legal Governance"
    if any(kw in combined for kw in _TIER1_SECONDARY_KEYWORDS):
        return 1, "Secondary Support / FAQ / Notes"
    if category == "SOP" or any(kw in authority for kw in _TIER2_SOP_KEYWORDS):
        return 2, "Operational SOP / Handbook"
    if category in _TIER3_POLICY_CATEGORIES or any(kw in authority for kw in _TIER3_POLICY_KEYWORDS):
        return 3, "Official Policy / Functional Department"
    return 1, "Informational / Unclassified Authority"


def evaluate_document_lifecycle(
    doc: dict[str, Any],
    reference_date: date,
    active_superseding_docs: dict[str, list[dict[str, Any]]],
) -> str:
    """Classify a document's lifecycle state relative to reference_date."""
    status = (doc.get("approval_status") or "").strip()
    if status in ("Draft", "Under Review"):
        return "unapproved_draft"

    start = _parse_optional_date(doc.get("effective_start_date"))
    end = _parse_optional_date(doc.get("effective_end_date"))

    if status in ("Deprecated", "Archived"):
        return "historical_preserved"
    if end is not None and end < reference_date:
        return "historical_preserved"

    if status == "Approved":
        if start is not None and start > reference_date:
            return "future_effective"
        if doc["doc_id"] in active_superseding_docs:
            return "active_but_superseded"
        return "active_dated" if start is not None else "active_undated"

    return "unapproved_draft"


def _has_sufficient_text(text: str) -> bool:
    cleaned = (text or "").strip()
    return len(cleaned) >= 20 and len(cleaned.split()) >= 4


def _format_temporal_meta(doc: dict[str, Any]) -> str:
    start = doc.get("effective_start_date") or "missing"
    end = doc.get("effective_end_date") or "open"
    tier, tier_label = compute_authority_rank(doc)
    sup = doc.get("superseded_doc_id") or "none"
    return (
        f"v{doc.get('version', '?')} | {doc.get('approval_status', '?')} | "
        f"Auth: {doc.get('source_authority', '?')} (Tier {tier}: {tier_label}) | "
        f"Scope: {doc.get('applicable_scope', '?')} | Dates: {start}..{end} | Supersedes: {sup}"
    )


def _select_active_superseding_map(
    docs_by_id: dict[str, dict[str, Any]],
    reference_date: date,
) -> dict[str, list[dict[str, Any]]]:
    """Map doc_id -> active Approved documents on reference_date that explicitly supersede it."""
    superseding_map: dict[str, list[dict[str, Any]]] = {}
    for doc in docs_by_id.values():
        target_id = doc.get("superseded_doc_id")
        if not target_id:
            continue
        if (doc.get("approval_status") or "").strip() != "Approved":
            continue
        start = _parse_optional_date(doc.get("effective_start_date"))
        end = _parse_optional_date(doc.get("effective_end_date"))
        if start is not None and start > reference_date:
            continue
        if end is not None and end < reference_date:
            continue
        superseding_map.setdefault(target_id, []).append(doc)
    return superseding_map


def _classify_outdated_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    combined_nli: Any,
    contradiction_threshold: float,
    ambiguous_threshold: float,
) -> tuple[str, str, str, dict[str, Any], dict[str, Any]] | None:
    """Resolve active same-scope conflicting passages using supersession, dates, and authority.

    Returns (finding_type, review_status, reason, outdated_doc, authoritative_doc) or None.
    """
    is_strong_conflict = (
        combined_nli.label == "contradiction"
        and combined_nli.contradiction_prob >= contradiction_threshold
    ) or combined_nli.contradiction_prob >= contradiction_threshold
    is_moderate_conflict = combined_nli.contradiction_prob >= ambiguous_threshold

    if not is_strong_conflict and not is_moderate_conflict:
        return None

    scope = (left.get("applicable_scope") or "").strip() or (right.get("applicable_scope") or "").strip()
    doc_l, doc_r = left["doc_id"], right["doc_id"]

    # 1. Explicit supersession link between the two active documents.
    if right.get("superseded_doc_id") == doc_l:
        return (
            "outdated_information",
            "pending_review",
            (
                f"Active document '{left['doc_title']}' conflicts with its approved replacement "
                f"'{right['doc_title']}' (explicitly supersedes '{doc_l}'; NLI P(contradiction)="
                f"{combined_nli.contradiction_prob:.3f}, scope '{scope}')."
            ),
            left,
            right,
        )
    if left.get("superseded_doc_id") == doc_r:
        return (
            "outdated_information",
            "pending_review",
            (
                f"Active document '{right['doc_title']}' conflicts with its approved replacement "
                f"'{left['doc_title']}' (explicitly supersedes '{doc_r}'; NLI P(contradiction)="
                f"{combined_nli.contradiction_prob:.3f}, scope '{scope}')."
            ),
            right,
            left,
        )

    start_l = _parse_optional_date(left.get("effective_start_date"))
    start_r = _parse_optional_date(right.get("effective_start_date"))
    tier_l, label_l = compute_authority_rank(left)
    tier_r, label_r = compute_authority_rank(right)

    # 2. Missing effective dates or missing scope require uncertainty / human review.
    if start_l is None or start_r is None or not scope:
        if tier_l > tier_r:
            outdated, authoritative = right, left
        else:
            outdated, authoritative = left, right
        return (
            "uncertain_missing_metadata",
            "needs_review_uncertain",
            (
                f"Conflicting active statements (NLI P(contradiction)={combined_nli.contradiction_prob:.3f}) "
                f"with missing effective start date metadata ({left.get('effective_start_date') or 'missing'} "
                f"vs {right.get('effective_start_date') or 'missing'}). Cannot determine currency "
                "automatically; flagged for human review."
            ),
            outdated,
            authoritative,
        )

    # 3. Equal authority without explicit supersession must remain unresolved.
    if tier_l == tier_r:
        return (
            "unresolved_equal_authority",
            "needs_review_equal_authority",
            (
                f"Equal-authority active conflict (both Tier {tier_l}: {label_l}; "
                f"v{left['version']} vs v{right['version']}, start {start_l} vs {start_r}) "
                "with no supersession link. Version numbers and dates alone do not establish an "
                "automatic winner; requires human resolution."
            ),
            left,
            right,
        )

    # 4. Strictly higher-tier authority vs lower-tier active document.
    if tier_l > tier_r:
        higher, lower = left, right
        higher_start, lower_start = start_l, start_r
        higher_tier, lower_tier = tier_l, tier_r
    else:
        higher, lower = right, left
        higher_start, lower_start = start_r, start_l
        higher_tier, lower_tier = tier_r, tier_l

    has_replacement_evidence = (
        higher_start >= lower_start or bool(higher.get("superseded_doc_id"))
    )
    if is_strong_conflict and has_replacement_evidence:
        return (
            "outdated_information",
            "pending_review",
            (
                f"Active document '{lower['doc_title']}' (Tier {lower_tier}, effective {lower_start}) "
                f"contradicts newer/authoritative policy '{higher['doc_title']}' (Tier {higher_tier}, "
                f"effective {higher_start}, supersedes={higher.get('superseded_doc_id') or 'none'}; "
                f"NLI P(contradiction)={combined_nli.contradiction_prob:.3f})."
            ),
            lower,
            higher,
        )

    return (
        "uncertain_outdated_review",
        "needs_review_uncertain",
        (
            f"Conflicting active statements between '{lower['doc_title']}' (Tier {lower_tier}, "
            f"effective {lower_start}) and '{higher['doc_title']}' (Tier {higher_tier}, effective "
            f"{higher_start}; NLI P(contradiction)={combined_nli.contradiction_prob:.3f}) with "
            "ambiguous timeline or moderate NLI score; flagged for human review."
        ),
        lower,
        higher,
    )


@dataclass(frozen=True)
class OutdatedScanResult:
    """Summary returned after running temporal/authority-aware outdated detection."""

    status: str  # "success", "empty_index", "up_to_date", or "error"
    message: str
    reference_date: str
    documents_scanned: int = 0
    candidate_pairs_selected: int = 0
    candidate_pairs_nli_analyzed: int = 0
    outdated_findings_count: int = 0
    uncertain_findings_count: int = 0
    equal_authority_count: int = 0
    skipped_historical: int = 0
    skipped_unapproved_drafts: int = 0
    skipped_future_effective: int = 0
    skipped_scope_exceptions: int = 0
    new_findings_stored: int = 0
    total_findings: int = 0
    elapsed_seconds: float = 0.0
    findings: list[dict[str, Any]] = field(default_factory=list)


class OutdatedDetector:
    """Detects potentially outdated active statements without invalidating historical/scope exceptions."""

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
        """Select unique cross-document FAISS candidate pairs above min_similarity."""
        index, load_err = self.vector_store.load_index()
        if index is None:
            return [], f"Vector index unavailable: {load_err} Please index your documents first."
        if index.ntotal == 0:
            return [], "FAISS vector index is empty. Index your documents before scanning."

        consistency = self.vector_store.verify_consistency()
        if not consistency["is_consistent"]:
            return [], (
                "FAISS index and SQLite chunk records are out of sync. "
                "Please rebuild the FAISS index before scanning for outdated content."
            )

        chunk_by_fid = {int(c["faiss_id"]): c for c in chunks}
        existing_keys = (
            self.repository.get_existing_outdated_pair_keys() if skip_existing else set()
        )
        seen_pairs: set[str] = set()
        pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        search_k = min(int(index.ntotal), max(max_candidates_per_chunk * 4, 8))

        for chunk_i in chunks:
            if not _has_sufficient_text(chunk_i["chunk_text"]):
                continue
            fid_i = int(chunk_i["faiss_id"])
            try:
                vec = np.asarray(index.reconstruct(fid_i), dtype=np.float32).reshape(1, -1)
            except Exception:
                vec = self.vector_store.embedder.embed_texts([chunk_i["chunk_text"]])

            scores, neighbor_ids = index.search(vec, search_k)
            added = 0
            for score, raw_id in zip(scores[0], neighbor_ids[0]):
                fid_j = int(raw_id)
                if fid_j == -1 or fid_j == fid_i or float(score) < min_similarity:
                    continue
                chunk_j = chunk_by_fid.get(fid_j)
                if chunk_j is None or chunk_j["doc_id"] == chunk_i["doc_id"]:
                    continue
                if not _has_sufficient_text(chunk_j["chunk_text"]):
                    continue

                left, right = (
                    (chunk_i, chunk_j)
                    if chunk_i["chunk_id"] < chunk_j["chunk_id"]
                    else (chunk_j, chunk_i)
                )
                pair_key = f"outdated::{left['chunk_id']}::{right['chunk_id']}"
                if pair_key in seen_pairs or pair_key in existing_keys:
                    continue
                seen_pairs.add(pair_key)
                pairs.append((left, right, float(score)))
                added += 1
                if added >= max_candidates_per_chunk:
                    break

        return pairs, None

    def scan_documents(
        self,
        reference_date: date | str | None = None,
        min_similarity: float | None = None,
        contradiction_threshold: float | None = None,
        ambiguous_threshold: float | None = None,
        max_candidates_per_chunk: int | None = None,
        rescan_all: bool = False,
        unload_after_scan: bool = True,
    ) -> OutdatedScanResult:
        """Evaluate active documents for outdated claims at reference_date."""
        t0 = time.perf_counter()
        try:
            ref_date = parse_reference_date(reference_date)
        except ValueError as exc:
            return OutdatedScanResult(
                status="error",
                message=f"Invalid reference_date '{reference_date}'. Use YYYY-MM-DD.",
                reference_date=str(reference_date),
                elapsed_seconds=time.perf_counter() - t0,
            )

        ref_date_str = ref_date.isoformat()
        sim_thresh = (
            self.settings.outdated_candidate_min_similarity
            if min_similarity is None
            else min_similarity
        )
        contra_thresh = (
            self.settings.outdated_nli_contradiction_threshold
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
                "reference_date": ref_date_str,
                "min_similarity": round(float(sim_thresh), 4),
                "contradiction_threshold": round(float(contra_thresh), 4),
                "ambiguous_threshold": round(float(ambig_thresh), 4),
                "max_candidates_per_chunk": int(max_cands),
            },
            sort_keys=True,
        )
        previous_sig = self.repository.get_scan_state("outdated_scan_config")
        config_changed = previous_sig is not None and previous_sig != config_sig
        effective_rescan = rescan_all or config_changed

        if self.llm_client is not None:
            self.llm_client.unload_model()

        all_docs = self.repository.list_documents()
        chunks = self.repository.get_all_indexed_chunks_with_docs()
        if not chunks:
            return OutdatedScanResult(
                status="empty_index",
                message="No indexed document chunks found. Upload and index documents first.",
                reference_date=ref_date_str,
                elapsed_seconds=time.perf_counter() - t0,
            )

        if effective_rescan:
            self.repository.clear_outdated_findings()

        docs_by_id = {d["doc_id"]: d for d in all_docs}
        active_superseding_map = _select_active_superseding_map(docs_by_id, ref_date)
        lifecycles = {
            doc_id: evaluate_document_lifecycle(doc, ref_date, active_superseding_map)
            for doc_id, doc in docs_by_id.items()
        }

        candidate_pairs, select_err = self._select_candidate_pairs(
            chunks=chunks,
            min_similarity=sim_thresh,
            max_candidates_per_chunk=max_cands,
            skip_existing=not effective_rescan,
        )

        if self.vector_store.embedder.is_loaded:
            self.vector_store.embedder.unload()

        if select_err is not None:
            return OutdatedScanResult(
                status="empty_index",
                message=select_err,
                reference_date=ref_date_str,
                documents_scanned=len(all_docs),
                elapsed_seconds=time.perf_counter() - t0,
            )

        # Pre-filter historical documents, unapproved drafts, future policies, and separate scopes before NLI.
        skipped_hist = 0
        skipped_draft = 0
        skipped_future = 0
        skipped_scope = 0
        nli_candidates: list[tuple[dict[str, Any], dict[str, Any], float]] = []

        for left, right, sim_score in candidate_pairs:
            lc_l = lifecycles.get(left["doc_id"], "unapproved_draft")
            lc_r = lifecycles.get(right["doc_id"], "unapproved_draft")

            if lc_l == "historical_preserved" or lc_r == "historical_preserved":
                skipped_hist += 1
                continue
            if lc_l == "unapproved_draft" or lc_r == "unapproved_draft":
                skipped_draft += 1
                continue
            if lc_l == "future_effective" or lc_r == "future_effective":
                skipped_future += 1
                continue

            scope_l = (left.get("applicable_scope") or "").strip()
            scope_r = (right.get("applicable_scope") or "").strip()
            if scope_l and scope_r and scope_l.lower() != scope_r.lower():
                skipped_scope += 1
                continue

            nli_candidates.append((left, right, sim_score))

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        new_records: list[OutdatedFindingRecord] = []
        covered_doc_pairs: set[tuple[str, str]] = set()

        if nli_candidates:
            pair_inputs: list[tuple[str, str]] = []
            for left, right, _ in nli_candidates:
                pair_inputs.append((left["chunk_text"], right["chunk_text"]))
                pair_inputs.append((right["chunk_text"], left["chunk_text"]))
            try:
                all_preds = self.nli_classifier.predict_pairs(pair_inputs)
            except (NLIModelError, ValueError) as exc:
                return OutdatedScanResult(
                    status="error",
                    message=str(exc),
                    reference_date=ref_date_str,
                    documents_scanned=len(all_docs),
                    elapsed_seconds=time.perf_counter() - t0,
                )
            finally:
                if unload_after_scan:
                    self.nli_classifier.unload()

            for idx, (left, right, sim_score) in enumerate(nli_candidates):
                combined = self.nli_classifier.select_bidirectional_result(
                    all_preds[2 * idx], all_preds[2 * idx + 1]
                )
                outcome = _classify_outdated_pair(
                    left=left,
                    right=right,
                    combined_nli=combined,
                    contradiction_threshold=contra_thresh,
                    ambiguous_threshold=ambig_thresh,
                )
                if outcome is None:
                    continue

                finding_type, review_status, reason, outdated_c, auth_c = outcome
                covered_doc_pairs.add(tuple(sorted((left["doc_id"], right["doc_id"]))))
                canonical_left, canonical_right = (
                    (left, right) if left["chunk_id"] < right["chunk_id"] else (right, left)
                )
                pair_key = f"outdated::{canonical_left['chunk_id']}::{canonical_right['chunk_id']}"
                new_records.append(
                    OutdatedFindingRecord(
                        finding_id=f"OUT-{uuid.uuid4().hex[:8].upper()}",
                        pair_key=pair_key,
                        finding_type=finding_type,
                        outdated_doc_id=outdated_c["doc_id"],
                        authoritative_doc_id=auth_c["doc_id"],
                        outdated_chunk_id=outdated_c["chunk_id"],
                        authoritative_chunk_id=auth_c["chunk_id"],
                        outdated_page_number=int(outdated_c["page_number"]),
                        authoritative_page_number=int(auth_c["page_number"]),
                        outdated_section=outdated_c.get("section_heading"),
                        authoritative_section=auth_c.get("section_heading"),
                        outdated_passage=outdated_c["chunk_text"],
                        authoritative_passage=auth_c["chunk_text"],
                        similarity_score=sim_score,
                        contradiction_prob=combined.contradiction_prob,
                        nli_label=combined.label,
                        metadata_summary=(
                            f"Flagged: {_format_temporal_meta(outdated_c)} || "
                            f"Compared: {_format_temporal_meta(auth_c)}"
                        ),
                        detection_reason=reason,
                        reference_date=ref_date_str,
                        review_status=review_status,
                        detected_at=now_iso,
                    )
                )

        # Metadata-level check: documents explicitly superseded by an active replacement that remain 'Approved'.
        existing_keys = (
            set() if effective_rescan else self.repository.get_existing_outdated_pair_keys()
        )
        for old_id, repl_docs in active_superseding_map.items():
            if lifecycles.get(old_id) != "active_but_superseded":
                continue
            old_doc = docs_by_id[old_id]
            for repl_doc in repl_docs:
                doc_pair = tuple(sorted((old_id, repl_doc["doc_id"])))
                if doc_pair in covered_doc_pairs:
                    continue
                pair_key = f"meta_superseded::{old_id}::{repl_doc['doc_id']}"
                if pair_key in existing_keys:
                    continue
                old_pages = self.repository.get_document_pages(old_id)
                repl_pages = self.repository.get_document_pages(repl_doc["doc_id"])
                old_excerpt = (old_pages[0]["page_text"][:400] if old_pages else old_doc["title"])
                repl_excerpt = (
                    repl_pages[0]["page_text"][:400] if repl_pages else repl_doc["title"]
                )
                new_records.append(
                    OutdatedFindingRecord(
                        finding_id=f"OUT-{uuid.uuid4().hex[:8].upper()}",
                        pair_key=pair_key,
                        finding_type="superseded_still_active",
                        outdated_doc_id=old_id,
                        authoritative_doc_id=repl_doc["doc_id"],
                        outdated_chunk_id=None,
                        authoritative_chunk_id=None,
                        outdated_page_number=1,
                        authoritative_page_number=1,
                        outdated_section=old_pages[0].get("section_heading") if old_pages else None,
                        authoritative_section=(
                            repl_pages[0].get("section_heading") if repl_pages else None
                        ),
                        outdated_passage=old_excerpt,
                        authoritative_passage=repl_excerpt,
                        similarity_score=1.0,
                        contradiction_prob=None,
                        nli_label=None,
                        metadata_summary=(
                            f"Superseded Active: {_format_temporal_meta(old_doc)} || "
                            f"Replacement: {_format_temporal_meta(repl_doc)}"
                        ),
                        detection_reason=(
                            f"Document '{old_doc['title']}' remains marked Approved with open/active "
                            f"dates on {ref_date_str}, even though '{repl_doc['title']}' explicitly "
                            f"supersedes '{old_id}'."
                        ),
                        reference_date=ref_date_str,
                        review_status="pending_review",
                        detected_at=now_iso,
                    )
                )

        inserted = self.repository.save_outdated_findings(new_records)
        self.repository.set_scan_state("outdated_scan_config", config_sig, now_iso)
        self.repository.set_scan_state(
            "outdated_assessed_docs",
            json.dumps({"reference_date": ref_date_str, "doc_ids": sorted({c["doc_id"] for c in chunks})}),
            now_iso,
        )
        from src.analysis.health_dashboard import record_analysis_health_snapshot

        record_analysis_health_snapshot(self.repository, "outdated", reference_date=ref_date_str)
        all_findings = self.repository.list_outdated_findings()
        elapsed = time.perf_counter() - t0

        outdated_count = sum(
            1
            for f in all_findings
            if f["finding_type"] in ("outdated_information", "superseded_still_active")
        )
        uncertain_count = sum(
            1
            for f in all_findings
            if f["finding_type"] in ("uncertain_missing_metadata", "uncertain_outdated_review")
        )
        equal_count = sum(
            1 for f in all_findings if f["finding_type"] == "unresolved_equal_authority"
        )

        return OutdatedScanResult(
            status="success" if inserted > 0 or all_findings else "up_to_date",
            message=(
                f"Evaluated {len(all_docs)} document(s) against reference date {ref_date_str}: "
                f"stored {inserted} new finding(s) ({len(all_findings)} total)."
            ),
            reference_date=ref_date_str,
            documents_scanned=len(all_docs),
            candidate_pairs_selected=len(candidate_pairs),
            candidate_pairs_nli_analyzed=len(nli_candidates),
            outdated_findings_count=outdated_count,
            uncertain_findings_count=uncertain_count,
            equal_authority_count=equal_count,
            skipped_historical=skipped_hist,
            skipped_unapproved_drafts=skipped_draft,
            skipped_future_effective=skipped_future,
            skipped_scope_exceptions=skipped_scope,
            new_findings_stored=inserted,
            total_findings=len(all_findings),
            elapsed_seconds=elapsed,
            findings=all_findings,
        )
