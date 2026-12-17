"""Exact and semantic duplicate information detection across SQLite and FAISS."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from config.settings import Settings
from src.analysis.nli_classifier import LocalNLIClassifier, NLIModelError
from src.db.repository import DocumentRepository, DuplicateFindingRecord
from src.embeddings.vector_store import FaissVectorStore

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
}

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "neither",
        "nor",
        "without",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wont",
        "mustnt",
        "prohibited",
        "forbidden",
        "banned",
        "exempt",
        "optional",
        "waived",
    }
)


def normalize_text(text: str) -> str:
    """Collapse consecutive whitespace so formatting changes do not mask exact repeats."""
    return re.sub(r"\s+", " ", (text or "")).strip()


def sha256_normalized(text: str) -> str:
    """Return lowercase SHA-256 hex digest of whitespace-normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_numeric_tokens(text: str) -> set[str]:
    """Extract digits, percentages, and unambiguous cardinal number words."""
    lowered = (text or "").lower()
    digits = {tok.rstrip("%") for tok in re.findall(r"\b\d+(?:\.\d+)?%?\b", lowered)}
    words = set(re.findall(r"\b[a-z]+\b", lowered))
    mapped_words = {_NUMBER_WORDS[w] for w in words if w in _NUMBER_WORDS}
    return digits | mapped_words


def has_negation_mismatch(text_a: str, text_b: str) -> bool:
    """Return True when one passage carries explicit negation/exemption cues and the other does not."""
    tokens_a = {t.replace("'", "") for t in re.findall(r"\b[a-zA-Z']+\b", (text_a or "").lower())}
    tokens_b = {t.replace("'", "") for t in re.findall(r"\b[a-zA-Z']+\b", (text_b or "").lower())}
    has_neg_a = bool(tokens_a & _NEGATION_TOKENS)
    has_neg_b = bool(tokens_b & _NEGATION_TOKENS)
    return has_neg_a != has_neg_b


def _is_meaningful_block(text: str, min_chars: int = 40, min_words: int = 6) -> bool:
    """Filter out tiny labels/headings so exact block checks focus on substantive sentences."""
    norm = normalize_text(text)
    return len(norm) >= min_chars and len(norm.split()) >= min_words


_HEADING_BREAK_RE = re.compile(
    r"^\s*(?:#{1,4}\s+.{2,100}|section\s+\d+[\.:]?\s+.*|\d+(?:\.\d+)*[\.\)]?\s+[A-Z].{2,85})$",
    re.IGNORECASE,
)


def _split_heading_lines(page_text: str) -> str:
    """Separate standalone heading lines from following body paragraphs before block splitting."""
    out_lines: list[str] = []
    for line in (page_text or "").splitlines():
        stripped = line.strip()
        out_lines.append(line)
        if not stripped:
            continue
        is_heading = bool(_HEADING_BREAK_RE.match(stripped)) and not stripped.endswith((".", "!", "?"))
        if not is_heading:
            alphas = [ch for ch in stripped if ch.isalpha()]
            is_heading = (
                4 <= len(alphas) <= 60
                and stripped.isupper()
                and not stripped.endswith((".", "!", "?"))
            )
        if is_heading:
            out_lines.append("")
    return "\n".join(out_lines)


def _split_paragraphs_and_sentences(page_text: str) -> tuple[list[str], list[str]]:
    """Return meaningful paragraphs and sentences extracted from one page."""
    separated = _split_heading_lines(page_text)
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n+", separated)
        if _is_meaningful_block(p)
    ]
    sentences: list[str] = []
    for para in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+", normalize_text(para))
        for part in parts:
            if _is_meaningful_block(part):
                sentences.append(part.strip())
    return paragraphs, sentences


def _format_doc_meta(chunk_or_page: dict[str, Any]) -> str:
    """Format compact metadata summary for duplicate finding auditability."""
    return (
        f"v{chunk_or_page.get('version', '?')} | {chunk_or_page.get('approval_status', '?')} | "
        f"Authority: {chunk_or_page.get('source_authority', '?')} | "
        f"Scope: {chunk_or_page.get('applicable_scope', '?')}"
    )


@dataclass(frozen=True)
class DuplicateScanResult:
    """Summary returned after running exact and semantic duplicate detection."""

    status: str  # "success", "empty", "up_to_date", or "error"
    message: str
    documents_scanned: int = 0
    exact_document_duplicates: int = 0
    exact_passage_duplicates: int = 0
    within_document_repeats: int = 0
    semantic_duplicates: int = 0
    uncertain_semantic_duplicates: int = 0
    semantic_candidates_analyzed: int = 0
    filtered_numeric_mismatch: int = 0
    filtered_contradiction_or_negation: int = 0
    new_findings_stored: int = 0
    total_findings: int = 0
    elapsed_seconds: float = 0.0
    upload_protection_active: bool = True
    chunk_dedup_note: str = (
        "Ingestion rejects identical raw files by SHA-256; DocumentChunker deduplicates "
        "identical within-document chunks, so within-document repeats are inspected from "
        "preserved original page text in document_pages."
    )
    findings: list[dict[str, Any]] = field(default_factory=list)


class DuplicateDetector:
    """Detects exact SHA-256 duplicates and NLI-guarded semantic duplicates."""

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

    def _find_exact_document_duplicates(
        self,
        pages: list[dict[str, Any]],
        existing_pair_keys: set[str],
        now_iso: str,
    ) -> list[DuplicateFindingRecord]:
        """Detect separate ingested documents whose normalized full text hashes identically."""
        by_doc: dict[str, dict[str, Any]] = {}
        for row in pages:
            doc_id = row["doc_id"]
            entry = by_doc.setdefault(
                doc_id,
                {"meta": row, "texts": [], "first_section": row.get("section_heading")},
            )
            if row.get("page_text"):
                entry["texts"].append(row["page_text"])

        by_hash: dict[str, list[dict[str, Any]]] = {}
        for doc_id, info in by_doc.items():
            full_norm = normalize_text("\n".join(info["texts"]))
            if not full_norm:
                continue
            digest = hashlib.sha256(full_norm.encode("utf-8")).hexdigest()
            by_hash.setdefault(digest, []).append({"doc_id": doc_id, **info, "full_norm": full_norm})

        findings: list[DuplicateFindingRecord] = []
        for digest, group in by_hash.items():
            if len(group) < 2:
                continue
            ordered = sorted(group, key=lambda d: d["doc_id"])
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    left, right = ordered[i], ordered[j]
                    pair_key = f"exact_doc::{left['doc_id']}::{right['doc_id']}"
                    if pair_key in existing_pair_keys:
                        continue
                    excerpt = left["full_norm"][:400]
                    findings.append(
                        DuplicateFindingRecord(
                            finding_id=f"DUP-{uuid.uuid4().hex[:8].upper()}",
                            pair_key=pair_key,
                            finding_type="exact_document_duplicate",
                            doc_id_a=left["doc_id"],
                            doc_id_b=right["doc_id"],
                            chunk_id_a=None,
                            chunk_id_b=None,
                            page_number_a=1,
                            page_number_b=1,
                            section_a=left["first_section"],
                            section_b=right["first_section"],
                            passage_a=excerpt,
                            passage_b=right["full_norm"][:400],
                            similarity_score=1.0,
                            nli_label=None,
                            entailment_prob=None,
                            contradiction_prob=None,
                            metadata_summary=(
                                f"Doc A ({_format_doc_meta(left['meta'])}) vs "
                                f"Doc B ({_format_doc_meta(right['meta'])})"
                            ),
                            detection_reason=(
                                f"Normalized full-document text SHA-256 matches identically "
                                f"({digest[:12]}...) across two separate stored files."
                            ),
                            review_status="pending_review",
                            detected_at=now_iso,
                        )
                    )
        return findings

    def _find_exact_cross_doc_passages(
        self,
        chunks: list[dict[str, Any]],
        pages: list[dict[str, Any]],
        existing_pair_keys: set[str],
        now_iso: str,
    ) -> tuple[list[DuplicateFindingRecord], set[tuple[str, str]]]:
        """Detect identical chunks and identical paragraphs across distinct documents."""
        findings: list[DuplicateFindingRecord] = []
        covered_exact_pairs: set[tuple[str, str]] = set()
        covered_doc_text: set[tuple[str, str, str]] = set()

        # 1. Chunk-hash matches across different documents.
        by_chunk_hash: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunks:
            if _is_meaningful_block(chunk["chunk_text"], min_chars=25, min_words=5):
                by_chunk_hash.setdefault(chunk["chunk_hash"], []).append(chunk)

        for digest, group in by_chunk_hash.items():
            if len(group) < 2:
                continue
            ordered = sorted(group, key=lambda c: c["chunk_id"])
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    left, right = ordered[i], ordered[j]
                    if left["doc_id"] == right["doc_id"]:
                        continue
                    pair_key = f"exact_chunk::{left['chunk_id']}::{right['chunk_id']}"
                    covered_exact_pairs.add((left["chunk_id"], right["chunk_id"]))
                    covered_doc_text.add(
                        (
                            min(left["doc_id"], right["doc_id"]),
                            max(left["doc_id"], right["doc_id"]),
                            digest,
                        )
                    )
                    if pair_key in existing_pair_keys:
                        continue
                    findings.append(
                        DuplicateFindingRecord(
                            finding_id=f"DUP-{uuid.uuid4().hex[:8].upper()}",
                            pair_key=pair_key,
                            finding_type="exact_passage_duplicate",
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
                            similarity_score=1.0,
                            nli_label=None,
                            entailment_prob=None,
                            contradiction_prob=None,
                            metadata_summary=(
                                f"Doc A ({_format_doc_meta(left)}) vs "
                                f"Doc B ({_format_doc_meta(right)})"
                            ),
                            detection_reason=(
                                f"Exact chunk text SHA-256 match ({digest[:12]}...) across two "
                                "different documents."
                            ),
                            review_status="pending_review",
                            detected_at=now_iso,
                        )
                    )

        # 2. Paragraph and sentence exact matches from document_pages (catches shifted chunk boundaries).
        by_para_hash: dict[str, list[dict[str, Any]]] = {}
        by_sent_hash: dict[str, list[dict[str, Any]]] = {}
        for page in pages:
            paragraphs, sentences = _split_paragraphs_and_sentences(page.get("page_text", ""))
            for idx, para in enumerate(paragraphs):
                p_hash = sha256_normalized(para)
                by_para_hash.setdefault(p_hash, []).append(
                    {"page": page, "text": para, "idx": idx}
                )
            for idx, sent in enumerate(sentences):
                s_hash = sha256_normalized(sent)
                by_sent_hash.setdefault(s_hash, []).append(
                    {"page": page, "text": sent, "idx": idx}
                )

        for label_prefix, block_map, reason_kind in (
            ("exact_para", by_para_hash, "paragraph"),
            ("exact_sent", by_sent_hash, "sentence"),
        ):
            for b_hash, occs in block_map.items():
                if len(occs) < 2:
                    continue
                for i in range(len(occs)):
                    for j in range(i + 1, len(occs)):
                        p_i, p_j = occs[i]["page"], occs[j]["page"]
                        if p_i["doc_id"] == p_j["doc_id"]:
                            continue
                        doc_min, doc_max = sorted((p_i["doc_id"], p_j["doc_id"]))
                        if (doc_min, doc_max, b_hash) in covered_doc_text:
                            continue
                        covered_doc_text.add((doc_min, doc_max, b_hash))
                        if (p_i["doc_id"], int(p_i["page_number"]), occs[i]["idx"]) <= (
                            p_j["doc_id"],
                            int(p_j["page_number"]),
                            occs[j]["idx"],
                        ):
                            left, right = occs[i], occs[j]
                        else:
                            left, right = occs[j], occs[i]
                        pair_key = (
                            f"{label_prefix}::{left['page']['doc_id']}:p{left['page']['page_number']}:{left['idx']}"
                            f"::{right['page']['doc_id']}:p{right['page']['page_number']}:{right['idx']}"
                        )
                        if pair_key in existing_pair_keys:
                            continue
                        findings.append(
                            DuplicateFindingRecord(
                                finding_id=f"DUP-{uuid.uuid4().hex[:8].upper()}",
                                pair_key=pair_key,
                                finding_type="exact_passage_duplicate",
                                doc_id_a=left["page"]["doc_id"],
                                doc_id_b=right["page"]["doc_id"],
                                chunk_id_a=None,
                                chunk_id_b=None,
                                page_number_a=int(left["page"]["page_number"]),
                                page_number_b=int(right["page"]["page_number"]),
                                section_a=left["page"].get("section_heading"),
                                section_b=right["page"].get("section_heading"),
                                passage_a=left["text"],
                                passage_b=right["text"],
                                similarity_score=1.0,
                                nli_label=None,
                                entailment_prob=None,
                                contradiction_prob=None,
                                metadata_summary=(
                                    f"Doc A ({_format_doc_meta(left['page'])}) vs "
                                    f"Doc B ({_format_doc_meta(right['page'])})"
                                ),
                                detection_reason=(
                                    f"Exact normalized {reason_kind} SHA-256 match ({b_hash[:12]}...) "
                                    "found in preserved document_pages."
                                ),
                                review_status="pending_review",
                                detected_at=now_iso,
                            )
                        )

        return findings, covered_exact_pairs

    def _find_within_document_repeats(
        self,
        pages: list[dict[str, Any]],
        existing_pair_keys: set[str],
        now_iso: str,
    ) -> list[DuplicateFindingRecord]:
        """Detect repeated paragraphs/sentences inside preserved document_pages of one document."""
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for row in pages:
            by_doc.setdefault(row["doc_id"], []).append(row)

        findings: list[DuplicateFindingRecord] = []
        for doc_id, doc_pages in by_doc.items():
            para_map: dict[str, list[dict[str, Any]]] = {}
            sent_map: dict[str, list[dict[str, Any]]] = {}

            for page in doc_pages:
                paragraphs, sentences = _split_paragraphs_and_sentences(page.get("page_text", ""))
                for idx, para in enumerate(paragraphs):
                    para_map.setdefault(sha256_normalized(para), []).append(
                        {"page": page, "text": para, "pos": f"p{page['page_number']}_para{idx}"}
                    )
                for idx, sent in enumerate(sentences):
                    sent_map.setdefault(sha256_normalized(sent), []).append(
                        {"page": page, "text": sent, "pos": f"p{page['page_number']}_sent{idx}"}
                    )

            repeated_para_hashes = {h for h, occs in para_map.items() if len(occs) >= 2}
            for h, occs in para_map.items():
                if len(occs) < 2:
                    continue
                first, second = occs[0], occs[1]
                pair_key = f"within_para::{doc_id}::{h}::{first['pos']}::{second['pos']}"
                if pair_key in existing_pair_keys:
                    continue
                findings.append(
                    DuplicateFindingRecord(
                        finding_id=f"DUP-{uuid.uuid4().hex[:8].upper()}",
                        pair_key=pair_key,
                        finding_type="within_document_repeat",
                        doc_id_a=doc_id,
                        doc_id_b=doc_id,
                        chunk_id_a=None,
                        chunk_id_b=None,
                        page_number_a=int(first["page"]["page_number"]),
                        page_number_b=int(second["page"]["page_number"]),
                        section_a=first["page"].get("section_heading"),
                        section_b=second["page"].get("section_heading"),
                        passage_a=first["text"],
                        passage_b=second["text"],
                        similarity_score=1.0,
                        nli_label=None,
                        entailment_prob=None,
                        contradiction_prob=None,
                        metadata_summary=_format_doc_meta(first["page"]),
                        detection_reason=(
                            f"Paragraph repeated {len(occs)} times within the same document "
                            f"(SHA-256 {h[:12]}... in preserved document_pages)."
                        ),
                        review_status="pending_review",
                        detected_at=now_iso,
                    )
                )

            for h, occs in sent_map.items():
                if len(occs) < 2 or h in repeated_para_hashes:
                    continue
                first, second = occs[0], occs[1]
                pair_key = f"within_sent::{doc_id}::{h}::{first['pos']}::{second['pos']}"
                if pair_key in existing_pair_keys:
                    continue
                findings.append(
                    DuplicateFindingRecord(
                        finding_id=f"DUP-{uuid.uuid4().hex[:8].upper()}",
                        pair_key=pair_key,
                        finding_type="within_document_repeat",
                        doc_id_a=doc_id,
                        doc_id_b=doc_id,
                        chunk_id_a=None,
                        chunk_id_b=None,
                        page_number_a=int(first["page"]["page_number"]),
                        page_number_b=int(second["page"]["page_number"]),
                        section_a=first["page"].get("section_heading"),
                        section_b=second["page"].get("section_heading"),
                        passage_a=first["text"],
                        passage_b=second["text"],
                        similarity_score=1.0,
                        nli_label=None,
                        entailment_prob=None,
                        contradiction_prob=None,
                        metadata_summary=_format_doc_meta(first["page"]),
                        detection_reason=(
                            f"Sentence repeated {len(occs)} times within the same document "
                            f"(SHA-256 {h[:12]}... in preserved document_pages)."
                        ),
                        review_status="pending_review",
                        detected_at=now_iso,
                    )
                )

        return findings

    def _select_semantic_candidates(
        self,
        indexed_chunks: list[dict[str, Any]],
        semantic_threshold: float,
        max_candidates_per_chunk: int,
        covered_exact_pairs: set[tuple[str, str]],
        existing_pair_keys: set[str],
    ) -> tuple[list[tuple[dict[str, Any], dict[str, Any], float]], int, int, str | None]:
        """Select high-similarity cross-doc candidates and filter numeric/negation false positives."""
        index, load_err = self.vector_store.load_index()
        if index is None or index.ntotal == 0:
            return [], 0, 0, f"FAISS index unavailable for semantic duplicate scan: {load_err or 'empty'}"

        consistency = self.vector_store.verify_consistency()
        if not consistency["is_consistent"]:
            return [], 0, 0, "FAISS index is out of sync with SQLite; rebuild the index before semantic scan."

        chunk_by_fid = {int(c["faiss_id"]): c for c in indexed_chunks}
        search_k = min(int(index.ntotal), max(max_candidates_per_chunk * 4, 8))
        seen_pairs: set[str] = set()
        candidates: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        filtered_numeric = 0
        filtered_negation = 0

        for chunk_i in indexed_chunks:
            if not _is_meaningful_block(chunk_i["chunk_text"], min_chars=25, min_words=5):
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
                if fid_j == -1 or fid_j == fid_i or float(score) < semantic_threshold:
                    continue
                chunk_j = chunk_by_fid.get(fid_j)
                if chunk_j is None or chunk_j["doc_id"] == chunk_i["doc_id"]:
                    continue
                if not _is_meaningful_block(chunk_j["chunk_text"], min_chars=25, min_words=5):
                    continue

                left, right = (
                    (chunk_i, chunk_j) if chunk_i["chunk_id"] < chunk_j["chunk_id"] else (chunk_j, chunk_i)
                )
                if (left["chunk_id"], right["chunk_id"]) in covered_exact_pairs:
                    continue
                if sha256_normalized(left["chunk_text"]) == sha256_normalized(right["chunk_text"]):
                    continue

                pair_key = f"sem_dup::{left['chunk_id']}::{right['chunk_id']}"
                if pair_key in seen_pairs or pair_key in existing_pair_keys:
                    continue
                seen_pairs.add(pair_key)

                # Guard 1: Different numeric quantities mean different policy values, not duplicates.
                if extract_numeric_tokens(left["chunk_text"]) != extract_numeric_tokens(right["chunk_text"]):
                    filtered_numeric += 1
                    continue
                # Guard 2: Opposite polarity/negation cues are not semantic duplicates.
                if has_negation_mismatch(left["chunk_text"], right["chunk_text"]):
                    filtered_negation += 1
                    continue

                candidates.append((left, right, float(score)))
                added += 1
                if added >= max_candidates_per_chunk:
                    break

        return candidates, filtered_numeric, filtered_negation, None

    def scan_documents(
        self,
        semantic_threshold: float | None = None,
        entailment_threshold: float | None = None,
        max_candidates_per_chunk: int | None = None,
        rescan_all: bool = False,
        unload_after_scan: bool = True,
    ) -> DuplicateScanResult:
        """Run exact SHA-256 duplicate checks plus NLI-guarded semantic duplicate checks."""
        t0 = time.perf_counter()
        sem_thresh = (
            self.settings.duplicate_semantic_threshold
            if semantic_threshold is None
            else semantic_threshold
        )
        ent_thresh = (
            self.settings.duplicate_entailment_threshold
            if entailment_threshold is None
            else entailment_threshold
        )
        max_cands = (
            self.settings.duplicate_max_candidates_per_chunk
            if max_candidates_per_chunk is None
            else max_candidates_per_chunk
        )

        config_sig = json.dumps(
            {
                "semantic_threshold": round(float(sem_thresh), 4),
                "entailment_threshold": round(float(ent_thresh), 4),
                "max_candidates_per_chunk": int(max_cands),
            },
            sort_keys=True,
        )
        previous_sig = self.repository.get_scan_state("duplicate_scan_config")
        thresholds_changed = previous_sig is not None and previous_sig != config_sig
        effective_rescan = rescan_all or thresholds_changed

        if self.llm_client is not None:
            self.llm_client.unload_model()

        docs = self.repository.list_documents()
        if not docs:
            return DuplicateScanResult(
                status="empty",
                message="No documents in SQLite yet. Upload documents before running duplicate detection.",
                elapsed_seconds=time.perf_counter() - t0,
            )

        if effective_rescan:
            self.repository.clear_duplicate_findings()

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        existing_keys = (
            set() if effective_rescan else self.repository.get_existing_duplicate_pair_keys()
        )
        pages = self.repository.get_all_pages_with_docs()
        all_chunks = self.repository.get_all_chunks_with_hash_and_docs()
        indexed_chunks = [c for c in all_chunks if c.get("indexed_at") is not None]

        # Stage 1: Exact SHA-256 checks across SQLite documents, chunks, and preserved pages.
        new_records: list[DuplicateFindingRecord] = []
        exact_doc = self._find_exact_document_duplicates(pages, existing_keys, now_iso)
        exact_cross, covered_exact_pairs = self._find_exact_cross_doc_passages(
            all_chunks, pages, existing_keys, now_iso
        )
        within_repeats = self._find_within_document_repeats(pages, existing_keys, now_iso)
        new_records.extend(exact_doc)
        new_records.extend(exact_cross)
        new_records.extend(within_repeats)

        # Stage 2: FAISS high-similarity semantic candidates + NLI false-positive rejection.
        semantic_candidates: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        filtered_num = 0
        filtered_contra_neg = 0
        sem_note: str | None = None

        if len(indexed_chunks) >= 2:
            semantic_candidates, filtered_num, filtered_neg, sem_note = self._select_semantic_candidates(
                indexed_chunks=indexed_chunks,
                semantic_threshold=sem_thresh,
                max_candidates_per_chunk=max_cands,
                covered_exact_pairs=covered_exact_pairs,
                existing_pair_keys=existing_keys,
            )
            filtered_contra_neg += filtered_neg

        if self.vector_store.embedder.is_loaded:
            self.vector_store.embedder.unload()

        if semantic_candidates:
            pair_inputs: list[tuple[str, str]] = []
            for left, right, _ in semantic_candidates:
                pair_inputs.append((left["chunk_text"], right["chunk_text"]))
                pair_inputs.append((right["chunk_text"], left["chunk_text"]))
            try:
                all_preds = self.nli_classifier.predict_pairs(pair_inputs)
            except (NLIModelError, ValueError) as exc:
                return DuplicateScanResult(
                    status="error",
                    message=str(exc),
                    documents_scanned=len(docs),
                    elapsed_seconds=time.perf_counter() - t0,
                )
            finally:
                if unload_after_scan:
                    self.nli_classifier.unload()

            for idx, (left, right, sim_score) in enumerate(semantic_candidates):
                fwd = all_preds[2 * idx]
                bwd = all_preds[2 * idx + 1]
                combined = self.nli_classifier.select_bidirectional_result(fwd, bwd)

                # Reject contradictions/opposite claims caught by NLI.
                if (
                    fwd.label == "contradiction"
                    or bwd.label == "contradiction"
                    or combined.contradiction_prob >= 0.45
                ):
                    filtered_contra_neg += 1
                    continue

                scope_a = (left.get("applicable_scope") or "").strip()
                scope_b = (right.get("applicable_scope") or "").strip()
                both_entail = (
                    fwd.label == "entailment"
                    and bwd.label == "entailment"
                    and min(fwd.entailment_prob, bwd.entailment_prob) >= ent_thresh
                )
                avg_entail = 0.5 * (fwd.entailment_prob + bwd.entailment_prob)

                if scope_a and scope_b and scope_a.lower() != scope_b.lower():
                    finding_type = "uncertain_semantic_duplicate"
                    review_status = "needs_review_scope"
                    reason = (
                        f"High semantic similarity ({sim_score:.3f}, NLI '{combined.label}') across "
                        f"different valid scopes ('{scope_a}' vs '{scope_b}'); NOT treated as a "
                        "confirmed redundant duplicate without human review."
                    )
                elif both_entail:
                    finding_type = "semantic_duplicate"
                    review_status = "pending_review"
                    reason = (
                        f"High cosine similarity ({sim_score:.3f}) confirmed by bidirectional NLI "
                        f"entailment (avg {avg_entail:.3f}) with matching numeric values and scope "
                        f"('{scope_a or 'unspecified'}')."
                    )
                else:
                    finding_type = "uncertain_semantic_duplicate"
                    review_status = "needs_review_uncertain"
                    reason = (
                        f"High cosine similarity ({sim_score:.3f}) without full bidirectional NLI "
                        f"entailment ({fwd.label} / {bwd.label}); flagged as uncertain semantic "
                        "overlap requiring human review."
                    )

                new_records.append(
                    DuplicateFindingRecord(
                        finding_id=f"DUP-{uuid.uuid4().hex[:8].upper()}",
                        pair_key=f"sem_dup::{left['chunk_id']}::{right['chunk_id']}",
                        finding_type=finding_type,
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
                        similarity_score=sim_score,
                        nli_label=combined.label,
                        entailment_prob=avg_entail,
                        contradiction_prob=combined.contradiction_prob,
                        metadata_summary=(
                            f"Doc A ({_format_doc_meta(left)}) vs "
                            f"Doc B ({_format_doc_meta(right)})"
                        ),
                        detection_reason=reason,
                        review_status=review_status,
                        detected_at=now_iso,
                    )
                )

        inserted = self.repository.save_duplicate_findings(new_records)
        self.repository.set_scan_state("duplicate_scan_config", config_sig, now_iso)
        assessed_ids = sorted({p["doc_id"] for p in pages} | {c["doc_id"] for c in all_chunks})
        self.repository.set_scan_state("duplicate_assessed_docs", json.dumps(assessed_ids), now_iso)
        from src.analysis.health_dashboard import record_analysis_health_snapshot

        record_analysis_health_snapshot(self.repository, "duplicate")
        all_findings = self.repository.list_duplicate_findings()
        elapsed = time.perf_counter() - t0

        counts = {
            "exact_document_duplicate": sum(
                1 for f in all_findings if f["finding_type"] == "exact_document_duplicate"
            ),
            "exact_passage_duplicate": sum(
                1 for f in all_findings if f["finding_type"] == "exact_passage_duplicate"
            ),
            "within_document_repeat": sum(
                1 for f in all_findings if f["finding_type"] == "within_document_repeat"
            ),
            "semantic_duplicate": sum(
                1 for f in all_findings if f["finding_type"] == "semantic_duplicate"
            ),
            "uncertain_semantic_duplicate": sum(
                1 for f in all_findings if f["finding_type"] == "uncertain_semantic_duplicate"
            ),
        }

        msg = (
            f"Scanned {len(docs)} document(s): stored {inserted} new finding(s) "
            f"({len(all_findings)} total duplicate/repeat findings)."
        )
        if sem_note:
            msg += f" Note: {sem_note}"

        return DuplicateScanResult(
            status="success" if inserted > 0 or all_findings else "up_to_date",
            message=msg,
            documents_scanned=len(docs),
            exact_document_duplicates=counts["exact_document_duplicate"],
            exact_passage_duplicates=counts["exact_passage_duplicate"],
            within_document_repeats=counts["within_document_repeat"],
            semantic_duplicates=counts["semantic_duplicate"],
            uncertain_semantic_duplicates=counts["uncertain_semantic_duplicate"],
            semantic_candidates_analyzed=len(semantic_candidates),
            filtered_numeric_mismatch=filtered_num,
            filtered_contradiction_or_negation=filtered_contra_neg,
            new_findings_stored=inserted,
            total_findings=len(all_findings),
            elapsed_seconds=elapsed,
            findings=all_findings,
        )
