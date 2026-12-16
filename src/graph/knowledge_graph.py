"""NetworkX document knowledge graph and BFS change impact analysis."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import networkx as nx
import numpy as np

from config.settings import Settings
from src.analysis.outdated_detector import (
    _select_active_superseding_map,
    compute_authority_rank,
    evaluate_document_lifecycle,
    parse_reference_date,
)
from src.db.repository import DocumentRepository
from src.embeddings.vector_store import FaissVectorStore

STRUCTURAL_AND_FINDING_RELATIONSHIP_TYPES = (
    "supersedes",
    "references",
    "outdated_against",
    "contradicts",
    "duplicates",
)
ALL_RELATIONSHIP_TYPES = (*STRUCTURAL_AND_FINDING_RELATIONSHIP_TYPES, "related_to")

# Priority order breaks ties ONLY at equal BFS depth; shorter paths always win.
_TRAVERSAL_EDGE_PRIORITY: dict[str, int] = {
    "references": 0,
    "outdated_against": 1,
    "supersedes": 2,
    "duplicates": 3,
    "contradicts": 4,
}


def _classify_finding_provenance(review_status: str | None) -> str:
    """Return 'human_confirmed' only when explicitly reviewed by a human; else 'machine_detected'."""
    normalized = (review_status or "").strip().lower()
    if normalized in ("human_confirmed", "confirmed", "resolved_by_human"):
        return "human_confirmed"
    return "machine_detected"

_DOC_ID_MENTION_RE = re.compile(r"\bDOC-[A-Z0-9_-]+\b", re.IGNORECASE)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def extract_document_references(
    docs_by_id: dict[str, dict[str, Any]],
    pages_by_doc: dict[str, list[dict[str, Any]]],
) -> list[tuple[str, str, str]]:
    """Identify explicit inter-document references from doc IDs or exact titles in text.

    Returns list of (source_doc_id, target_doc_id, evidence_snippet).
    """
    candidates_by_target: list[tuple[str, str]] = []
    for target_id, target_doc in docs_by_id.items():
        title = _normalize_whitespace(target_doc.get("title") or "")
        candidates_by_target.append((target_id, title))

    discovered: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for src_id, pages in pages_by_doc.items():
        full_text = _normalize_whitespace("\n".join(p.get("page_text") or "" for p in pages))
        if not full_text:
            continue

        # 1. Explicit doc_id mentions anywhere in source text.
        for match in _DOC_ID_MENTION_RE.finditer(full_text):
            target_id_raw = match.group(0)
            matched_id = next(
                (did for did in docs_by_id if did.lower() == target_id_raw.lower()),
                None,
            )
            if matched_id and matched_id != src_id and (src_id, matched_id) not in seen_pairs:
                seen_pairs.add((src_id, matched_id))
                start = max(0, match.start() - 45)
                end = min(len(full_text), match.end() + 75)
                discovered.append(
                    (
                        src_id,
                        matched_id,
                        f"Explicitly cites document ID '{matched_id}': \"...{full_text[start:end]}...\"",
                    )
                )

        # 2. Exact document title mentions (require >= 8 chars and >= 2 words to avoid generic word hits).
        # Sort longest titles first so specific titles match clearly.
        for target_id, title in sorted(candidates_by_target, key=lambda x: len(x[1]), reverse=True):
            if target_id == src_id or (src_id, target_id) in seen_pairs:
                continue
            if len(title) < 8 or len(title.split()) < 2:
                continue
            title_pattern = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(title)}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            m = title_pattern.search(full_text)
            if m:
                seen_pairs.add((src_id, target_id))
                start = max(0, m.start() - 45)
                end = min(len(full_text), m.end() + 75)
                discovered.append(
                    (
                        src_id,
                        target_id,
                        f"Explicitly references title '{title}': \"...{full_text[start:end]}...\"",
                    )
                )

    return discovered


@dataclass(frozen=True)
class KnowledgeGraphBuildResult:
    """Built NetworkX MultiDiGraph plus audit counts and consistency diagnostics."""

    status: str  # "success", "empty", or "error"
    message: str
    graph: nx.MultiDiGraph
    reference_date: str
    node_count: int = 0
    edge_count: int = 0
    explicit_metadata_edge_count: int = 0
    machine_detected_edge_count: int = 0
    inferred_similarity_edge_count: int = 0
    human_confirmed_edge_count: int = 0
    edge_counts_by_type: dict[str, int] = field(default_factory=dict)
    stale_outdated_findings_skipped: int = 0
    consistency_notes: list[str] = field(default_factory=list)
    build_seconds: float = 0.0


@dataclass(frozen=True)
class ImpactedDocumentItem:
    """One document potentially affected by a change to target_doc_id."""

    doc_id: str
    title: str
    category: str
    version: str
    applicable_scope: str
    approval_status: str
    effective_period: str
    source_authority: str
    lifecycle_status: str
    impact_depth: int
    impact_level: str  # "direct" (depth == 1) or "indirect" (depth >= 2)
    impact_tier: str  # "explicit_metadata", "machine_detected", "human_confirmed", or "potential_inferred"
    edge_provenance: str  # provenance of the traversed relationship edge
    review_status: str  # review state preserved from metadata or SQLite finding
    path_nodes: list[str]
    path_edge_types: list[str]
    review_reason: str
    advisory_only: bool = False


@dataclass(frozen=True)
class ImpactAnalysisResult:
    """Complete BFS change impact report separating confirmed, inferred, and preserved items."""

    status: str  # "success", "not_found", "empty", or "error"
    message: str
    target_doc_id: str
    target_title: str
    reference_date: str
    max_depth: int
    directly_affected: list[ImpactedDocumentItem] = field(default_factory=list)
    indirectly_affected: list[ImpactedDocumentItem] = field(default_factory=list)
    potential_inferred: list[ImpactedDocumentItem] = field(default_factory=list)
    preserved_historical_notes: list[str] = field(default_factory=list)
    preserved_scope_exceptions: list[str] = field(default_factory=list)
    source_lifecycle_warning: str | None = None
    traversal_seconds: float = 0.0


class KnowledgeGraphService:
    """Builds a SQLite-backed NetworkX MultiDiGraph and runs BFS impact analysis."""

    def __init__(
        self,
        settings: Settings,
        repository: DocumentRepository,
        vector_store: FaissVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.vector_store = vector_store

    def _compute_faiss_related_pairs(
        self,
        min_similarity: float,
        max_related_per_doc: int,
    ) -> tuple[list[tuple[str, str, float]], list[str]]:
        """Extract bounded cross-document semantic similarity edges from existing FAISS vectors."""
        if self.vector_store is None:
            return [], ["Vector store not configured; skipped inferred 'related_to' similarity edges."]

        consistency = self.vector_store.verify_consistency()
        if not consistency["is_consistent"]:
            return [], [
                "FAISS index is missing or out of sync with SQLite; skipped inferred 'related_to' edges."
            ]

        index, load_err = self.vector_store.load_index()
        if index is None or index.ntotal == 0:
            return [], [f"FAISS index unavailable ({load_err or 'empty'}); skipped 'related_to' edges."]

        chunks = self.repository.get_all_indexed_chunks_with_docs()
        if len({c["doc_id"] for c in chunks}) < 2:
            return [], []

        chunk_by_fid = {int(c["faiss_id"]): c for c in chunks}
        # Track best similarity score observed per unordered document pair (doc_a, doc_b).
        best_doc_pair_score: dict[tuple[str, str], float] = {}
        search_k = min(int(index.ntotal), max(max_related_per_doc * 5, 10))

        for chunk in chunks:
            fid_i = int(chunk["faiss_id"])
            try:
                vec = np.asarray(index.reconstruct(fid_i), dtype=np.float32).reshape(1, -1)
            except Exception:
                continue

            scores, neighbor_ids = index.search(vec, search_k)
            for score, raw_id in zip(scores[0], neighbor_ids[0]):
                fid_j = int(raw_id)
                if fid_j == -1 or fid_j == fid_i or float(score) < min_similarity:
                    continue
                other = chunk_by_fid.get(fid_j)
                if other is None or other["doc_id"] == chunk["doc_id"]:
                    continue
                pair = (
                    (chunk["doc_id"], other["doc_id"])
                    if chunk["doc_id"] < other["doc_id"]
                    else (other["doc_id"], chunk["doc_id"])
                )
                prev = best_doc_pair_score.get(pair, 0.0)
                if float(score) > prev:
                    best_doc_pair_score[pair] = float(score)

        # Keep only top max_related_per_doc neighbors per document to avoid overcrowded graphs.
        neighbors_by_doc: dict[str, list[tuple[float, tuple[str, str]]]] = {}
        for (doc_a, doc_b), sim in best_doc_pair_score.items():
            neighbors_by_doc.setdefault(doc_a, []).append((sim, (doc_a, doc_b)))
            neighbors_by_doc.setdefault(doc_b, []).append((sim, (doc_a, doc_b)))

        selected_pairs: dict[tuple[str, str], float] = {}
        for doc_id, entries in neighbors_by_doc.items():
            entries.sort(key=lambda x: x[0], reverse=True)
            for sim, pair in entries[:max_related_per_doc]:
                selected_pairs[pair] = sim

        ordered = sorted(
            ((a, b, sim) for (a, b), sim in selected_pairs.items()),
            key=lambda x: x[2],
            reverse=True,
        )
        return ordered, []

    def build_graph(
        self,
        reference_date: date | str | None = None,
        related_min_similarity: float | None = None,
        max_related_per_doc: int | None = None,
        include_similarity_edges: bool = True,
    ) -> KnowledgeGraphBuildResult:
        """Rebuild the NetworkX MultiDiGraph cleanly from SQLite metadata, findings, and FAISS."""
        t0 = time.perf_counter()
        try:
            ref_date = parse_reference_date(reference_date)
        except ValueError:
            return KnowledgeGraphBuildResult(
                status="error",
                message=f"Invalid reference_date '{reference_date}'. Use YYYY-MM-DD.",
                graph=nx.MultiDiGraph(),
                reference_date=str(reference_date),
                build_seconds=time.perf_counter() - t0,
            )

        ref_str = ref_date.isoformat()
        rel_thresh = (
            self.settings.graph_related_min_similarity
            if related_min_similarity is None
            else related_min_similarity
        )
        max_rel = (
            self.settings.graph_max_related_per_doc
            if max_related_per_doc is None
            else max_related_per_doc
        )

        docs = self.repository.list_documents()
        graph = nx.MultiDiGraph()
        if not docs:
            return KnowledgeGraphBuildResult(
                status="empty",
                message="No documents in SQLite yet. Upload documents before building the graph.",
                graph=graph,
                reference_date=ref_str,
                build_seconds=time.perf_counter() - t0,
            )

        docs_by_id = {d["doc_id"]: d for d in docs}
        active_superseding = _select_active_superseding_map(docs_by_id, ref_date)
        consistency_notes: list[str] = []

        # 1. Add document nodes with complete metadata + lifecycle/authority labels.
        for doc_id, doc in docs_by_id.items():
            lifecycle = evaluate_document_lifecycle(doc, ref_date, active_superseding)
            tier, tier_label = compute_authority_rank(doc)
            eff_period = (
                f"{doc.get('effective_start_date') or 'unspecified'} .. "
                f"{doc.get('effective_end_date') or 'open'}"
            )
            graph.add_node(
                doc_id,
                doc_id=doc_id,
                title=doc["title"],
                category=doc["category"],
                version=doc["version"],
                applicable_scope=doc["applicable_scope"],
                approval_status=doc["approval_status"],
                effective_start_date=doc.get("effective_start_date"),
                effective_end_date=doc.get("effective_end_date"),
                effective_period=eff_period,
                source_authority=doc["source_authority"],
                authority_tier=tier,
                authority_label=tier_label,
                superseded_doc_id=doc.get("superseded_doc_id"),
                lifecycle_status=lifecycle,
            )

        # Helper to prevent duplicate parallel edges of the same type between the same pair.
        def _add_edge_once(
            u: str,
            v: str,
            rel_type: str,
            provenance: str,
            reason: str,
            similarity: float | None = None,
            metadata_note: str = "",
            review_status: str = "unreviewed",
        ) -> None:
            if u == v or u not in graph or v not in graph:
                return
            if graph.has_edge(u, v, key=rel_type):
                return
            graph.add_edge(
                u,
                v,
                key=rel_type,
                relationship_type=rel_type,
                provenance=provenance,
                review_status=review_status,
                reason=reason,
                similarity=similarity,
                metadata_note=metadata_note,
            )

        # 2. Explicit supersession edges: NewDoc --[supersedes]--> OldDoc (explicit metadata)
        for doc_id, doc in docs_by_id.items():
            target_id = doc.get("superseded_doc_id")
            if target_id and target_id in docs_by_id and target_id != doc_id:
                _add_edge_once(
                    doc_id,
                    target_id,
                    "supersedes",
                    "explicit_metadata",
                    f"Explicit metadata link: '{doc['title']}' supersedes '{docs_by_id[target_id]['title']}'.",
                    metadata_note=f"Status={doc['approval_status']}, Start={doc.get('effective_start_date') or 'unspecified'}",
                    review_status="explicit_metadata",
                )
            elif target_id and target_id not in docs_by_id:
                consistency_notes.append(
                    f"Document '{doc_id}' references missing superseded_doc_id '{target_id}'."
                )

        # 3. Auto-extracted text reference edges: ReferencingDoc --[references]--> ReferencedDoc
        # Note: Regex/title extraction is machine-detected and requires review to confirm causal dependency.
        pages_by_doc = {
            doc_id: self.repository.get_document_pages(doc_id)
            for doc_id in docs_by_id
        }
        for src_id, target_id, snippet in extract_document_references(docs_by_id, pages_by_doc):
            _add_edge_once(
                src_id,
                target_id,
                "references",
                "machine_detected",
                f"{snippet} [Auto-extracted reference; verify whether dependency requires update.]",
                metadata_note="auto_extracted_reference; review_required",
                review_status="unreviewed_auto_reference",
            )

        # 4. Outdated findings edges: OutdatedDoc --[outdated_against]--> AuthoritativeDoc
        # Strictly filter stored outdated findings to reference_date so stale findings are never reused.
        stale_skipped = 0
        for item in self.repository.list_outdated_findings():
            if item.get("reference_date") != ref_str:
                stale_skipped += 1
                continue
            r_status = item.get("review_status") or "pending_review"
            _add_edge_once(
                item["outdated_doc_id"],
                item["authoritative_doc_id"],
                "outdated_against",
                _classify_finding_provenance(r_status),
                item["detection_reason"],
                similarity=float(item["similarity_score"]),
                metadata_note=f"finding_type={item['finding_type']}, review_status={r_status}",
                review_status=r_status,
            )
        if stale_skipped > 0:
            consistency_notes.append(
                f"Skipped {stale_skipped} stored outdated finding(s) generated for a different reference_date than {ref_str}."
            )

        # 5. Contradiction findings edges (machine-detected NLI; NOT human-confirmed facts)
        for item in self.repository.list_contradiction_findings():
            doc_a, doc_b = sorted((item["doc_id_a"], item["doc_id_b"]))
            r_status = item.get("review_status") or "pending_review"
            _add_edge_once(
                doc_a,
                doc_b,
                "contradicts",
                _classify_finding_provenance(r_status),
                item["review_reason"],
                similarity=float(item["similarity_score"]),
                metadata_note=(
                    f"category={item['conflict_category']}, P(contradiction)={item['contradiction_prob']:.3f}, "
                    f"review_status={r_status}"
                ),
                review_status=r_status,
            )

        # 6. Duplicate findings edges (cross-document only; non-causal similarity/duplicate match)
        for item in self.repository.list_duplicate_findings():
            if item["doc_id_a"] == item["doc_id_b"]:
                continue
            doc_a, doc_b = sorted((item["doc_id_a"], item["doc_id_b"]))
            r_status = item.get("review_status") or "pending_review"
            _add_edge_once(
                doc_a,
                doc_b,
                "duplicates",
                _classify_finding_provenance(r_status),
                f"{item['detection_reason']} [Duplicate match does not establish causal dependency.]",
                similarity=float(item["similarity_score"]),
                metadata_note=f"finding_type={item['finding_type']}, non_causal_duplicate, review_status={r_status}",
                review_status=r_status,
            )

        # 7. Bounded FAISS semantic 'related_to' edges (inferred similarity only; never a confirmed dependency)
        if include_similarity_edges:
            related_pairs, sim_notes = self._compute_faiss_related_pairs(rel_thresh, max_rel)
            consistency_notes.extend(sim_notes)
            for doc_a, doc_b, sim in related_pairs:
                # Skip adding inferred 'related_to' if a structural metadata or finding edge already links the pair.
                has_stronger = any(
                    graph.has_edge(u, v, key=k)
                    for (u, v) in ((doc_a, doc_b), (doc_b, doc_a))
                    for k in ("references", "supersedes", "outdated_against", "duplicates")
                )
                if has_stronger:
                    continue
                _add_edge_once(
                    doc_a,
                    doc_b,
                    "related_to",
                    "inferred_similarity",
                    f"Inferred semantic similarity via FAISS (max chunk cosine={sim:.3f} >= {rel_thresh:.2f}); NOT a causal dependency.",
                    similarity=sim,
                    metadata_note="semantic_similarity_only",
                    review_status="unreviewed_similarity",
                )

        counts_by_type: dict[str, int] = {t: 0 for t in ALL_RELATIONSHIP_TYPES}
        explicit_edges = 0
        machine_edges = 0
        inferred_edges = 0
        human_edges = 0
        for _, _, _, data in graph.edges(keys=True, data=True):
            rtype = data["relationship_type"]
            counts_by_type[rtype] = counts_by_type.get(rtype, 0) + 1
            prov = data.get("provenance")
            if prov == "explicit_metadata":
                explicit_edges += 1
            elif prov == "human_confirmed":
                human_edges += 1
            elif prov == "inferred_similarity":
                inferred_edges += 1
            else:
                machine_edges += 1

        elapsed = time.perf_counter() - t0
        return KnowledgeGraphBuildResult(
            status="success",
            message=(
                f"Built knowledge graph for {ref_str}: {graph.number_of_nodes()} document(s), "
                f"{graph.number_of_edges()} edge(s) ({explicit_edges} explicit metadata, "
                f"{machine_edges} machine-detected, {inferred_edges} inferred similarity, "
                f"{human_edges} human-confirmed)."
            ),
            graph=graph,
            reference_date=ref_str,
            node_count=graph.number_of_nodes(),
            edge_count=graph.number_of_edges(),
            explicit_metadata_edge_count=explicit_edges,
            machine_detected_edge_count=machine_edges,
            inferred_similarity_edge_count=inferred_edges,
            human_confirmed_edge_count=human_edges,
            edge_counts_by_type=counts_by_type,
            stale_outdated_findings_skipped=stale_skipped,
            consistency_notes=consistency_notes,
            build_seconds=elapsed,
        )

    def _traversal_neighbors(
        self,
        graph: nx.MultiDiGraph,
        curr_id: str,
    ) -> list[tuple[str, str, str, str, str]]:
        """Yield directed (neighbor_id, edge_type, reason, provenance, review_status) tuples."""
        neighbors: list[tuple[str, str, str, str, str]] = []
        curr_lifecycle = graph.nodes[curr_id].get("lifecycle_status")

        # 1. Incoming edges into curr_id:
        # - U --[references]--> curr: U mentions curr -> changing curr may impact U.
        # - U --[outdated_against]--> curr: U has outdated finding against curr -> impacts U.
        # - U --[supersedes]--> curr: U explicitly replaced curr -> check replacement alignment.
        # - U --[contradicts/duplicates]--> curr: symmetric review relationship.
        for pred, _, key, data in graph.in_edges(curr_id, keys=True, data=True):
            rtype = data["relationship_type"]
            if rtype == "related_to":
                continue
            if rtype == "contradicts" and (
                "historical_or_non_current" in data.get("metadata_note", "")
                or "scope_difference" in data.get("metadata_note", "")
            ):
                continue
            neighbors.append(
                (
                    pred,
                    rtype,
                    data["reason"],
                    data.get("provenance", "machine_detected"),
                    data.get("review_status", "unreviewed"),
                )
            )

        # 2. Outgoing edges from curr_id:
        # - Do NOT follow outgoing 'references' (curr -> target means curr mentions target, not vice versa).
        # - Follow 'contradicts' and 'duplicates' symmetrically.
        # - Follow outgoing 'supersedes' ONLY if the older target document is still active ('active_but_superseded').
        for _, succ, key, data in graph.out_edges(curr_id, keys=True, data=True):
            rtype = data["relationship_type"]
            prov = data.get("provenance", "machine_detected")
            r_status = data.get("review_status", "unreviewed")
            if rtype in ("contradicts", "duplicates"):
                if rtype == "contradicts" and (
                    "historical_or_non_current" in data.get("metadata_note", "")
                    or "scope_difference" in data.get("metadata_note", "")
                ):
                    continue
                neighbors.append((succ, rtype, data["reason"], prov, r_status))
            elif rtype == "supersedes":
                succ_lc = graph.nodes[succ].get("lifecycle_status")
                if succ_lc == "active_but_superseded":
                    neighbors.append(
                        (
                            succ,
                            rtype,
                            f"{data['reason']} (Superseded document remains marked Approved and requires archival check.)",
                            prov,
                            r_status,
                        )
                    )
            elif rtype == "outdated_against" and curr_lifecycle != "historical_preserved":
                neighbors.append((succ, rtype, data["reason"], prov, r_status))

        neighbors.sort(key=lambda item: (_TRAVERSAL_EDGE_PRIORITY.get(item[1], 99), item[0]))
        return neighbors

    def analyze_impact(
        self,
        graph: nx.MultiDiGraph,
        target_doc_id: str,
        reference_date: date | str | None = None,
        max_depth: int | None = None,
    ) -> ImpactAnalysisResult:
        """Run bounded BFS over confirmed dependency edges, plus depth-1 inferred similarity review."""
        t0 = time.perf_counter()
        ref_str = parse_reference_date(reference_date).isoformat()
        depth_limit = self.settings.graph_default_max_depth if max_depth is None else max_depth

        if graph.number_of_nodes() == 0:
            return ImpactAnalysisResult(
                status="empty",
                message="Knowledge graph is empty. Upload documents and build the graph first.",
                target_doc_id=target_doc_id,
                target_title="",
                reference_date=ref_str,
                max_depth=depth_limit,
                traversal_seconds=time.perf_counter() - t0,
            )

        if target_doc_id not in graph:
            return ImpactAnalysisResult(
                status="not_found",
                message=f"Document '{target_doc_id}' was not found in the knowledge graph.",
                target_doc_id=target_doc_id,
                target_title="",
                reference_date=ref_str,
                max_depth=depth_limit,
                traversal_seconds=time.perf_counter() - t0,
            )

        if depth_limit < 1:
            return ImpactAnalysisResult(
                status="error",
                message="Maximum traversal depth must be at least 1.",
                target_doc_id=target_doc_id,
                target_title=graph.nodes[target_doc_id]["title"],
                reference_date=ref_str,
                max_depth=depth_limit,
                traversal_seconds=time.perf_counter() - t0,
            )

        source_node = graph.nodes[target_doc_id]
        source_lc = source_node.get("lifecycle_status", "active_dated")
        source_scope = (source_node.get("applicable_scope") or "").strip().lower()
        is_non_authoritative_source = source_lc in ("unapproved_draft", "future_effective")

        source_warning: str | None = None
        if source_lc == "unapproved_draft":
            source_warning = (
                f"'{source_node['title']}' is an unapproved {source_node['approval_status']}. "
                "Downstream impacts are advisory preview only and must not trigger confirmed policy changes."
            )
        elif source_lc == "future_effective":
            source_warning = (
                f"'{source_node['title']}' is future-effective ({source_node.get('effective_start_date')}) "
                f"relative to {ref_str}. Impacts are advisory preview only until its effective date."
            )
        elif source_lc == "historical_preserved":
            source_warning = (
                f"'{source_node['title']}' is a historical record as of {ref_str}; preserved without marking historical rules as errors."
            )
        elif (
            source_lc == "active_undated"
            or not source_scope
            or source_node.get("authority_tier", 0) == 0
        ):
            source_warning = (
                f"'{source_node['title']}' has missing or ambiguous metadata (effective date, scope, or authority); "
                "all reported impacts require human verification."
            )

        direct_items: list[ImpactedDocumentItem] = []
        indirect_items: list[ImpactedDocumentItem] = []
        inferred_items: list[ImpactedDocumentItem] = []
        preserved_historical: list[str] = []
        preserved_scopes: list[str] = []

        # Collect preserved context notices from historical/scope-separated edges attached to target.
        for u, v, _, data in list(graph.in_edges(target_doc_id, keys=True, data=True)) + list(
            graph.out_edges(target_doc_id, keys=True, data=True)
        ):
            other_id = u if v == target_doc_id else v
            other_node = graph.nodes[other_id]
            other_lc = other_node.get("lifecycle_status")
            meta_note = data.get("metadata_note", "")
            if other_lc == "historical_preserved" or (
                "historical_or_non_current" in meta_note
                and other_lc not in ("unapproved_draft", "future_effective")
            ):
                msg = f"Historical document preserved without error flag: '{other_node['title']}' ({other_id}, {other_node['effective_period']})."
                if msg not in preserved_historical:
                    preserved_historical.append(msg)
            elif "scope_difference" in meta_note:
                msg = f"Scope exception preserved: '{other_node['title']}' ({other_id}, Scope: {other_node['applicable_scope']})."
                if msg not in preserved_scopes:
                    preserved_scopes.append(msg)

        # Stage 1 BFS (strictly level-order so shortest depth always wins; edge priority only breaks ties within equal depth).
        visited: set[str] = {target_doc_id}
        frontier: list[tuple[str, int, list[str], list[str]]] = [
            (target_doc_id, 0, [target_doc_id], [])
        ]

        while frontier:
            curr_depth = frontier[0][1]
            if curr_depth >= depth_limit:
                break

            # Collect outgoing transitions across the current depth level and prioritize by edge type at equal depth.
            level_candidates: list[tuple[int, str, str, str, str, str, list[str], list[str]]] = []
            for curr_id, _, path_nodes, path_edges in frontier:
                for neighbor_id, edge_type, reason, edge_prov, r_status in self._traversal_neighbors(graph, curr_id):
                    if neighbor_id in visited:
                        continue
                    prio = _TRAVERSAL_EDGE_PRIORITY.get(edge_type, 99)
                    level_candidates.append(
                        (prio, neighbor_id, edge_type, reason, edge_prov, r_status, path_nodes, path_edges)
                    )

            level_candidates.sort(key=lambda item: (item[0], item[1]))
            next_frontier: list[tuple[str, int, list[str], list[str]]] = []

            for _, neighbor_id, edge_type, reason, edge_prov, r_status, path_nodes, path_edges in level_candidates:
                if neighbor_id in visited:
                    continue

                n_node = graph.nodes[neighbor_id]
                n_lc = n_node.get("lifecycle_status", "active_dated")
                n_scope = (n_node.get("applicable_scope") or "").strip().lower()

                # Never flag preserved historical policies as erroneous targets of change.
                if n_lc == "historical_preserved":
                    visited.add(neighbor_id)
                    msg = f"Historical document preserved: '{n_node['title']}' ({neighbor_id}, {n_node['effective_period']}) connected via '{edge_type}'."
                    if msg not in preserved_historical:
                        preserved_historical.append(msg)
                    continue

                # Valid scope exceptions remain preserved unless an explicit text reference/duplicate links them.
                if (
                    source_scope
                    and n_scope
                    and source_scope != n_scope
                    and edge_type == "contradicts"
                ):
                    visited.add(neighbor_id)
                    msg = f"Scope exception preserved: '{n_node['title']}' ({neighbor_id}, Scope: {n_node['applicable_scope']})."
                    if msg not in preserved_scopes:
                        preserved_scopes.append(msg)
                    continue

                visited.add(neighbor_id)
                next_depth = curr_depth + 1
                next_nodes = [*path_nodes, neighbor_id]
                next_edges = [*path_edges, edge_type]

                has_uncertain_meta = (
                    n_lc == "active_undated"
                    or not n_scope
                    or n_node.get("authority_tier", 0) == 0
                )
                advisory = (
                    is_non_authoritative_source
                    or n_lc in ("unapproved_draft", "future_effective")
                    or next_depth >= 2
                )
                extra_notes: list[str] = []
                if n_lc in ("unapproved_draft", "future_effective"):
                    extra_notes.append(
                        f"[Advisory target '{n_node['approval_status']}' ({n_node['effective_period']}); review before approval/launch.]"
                    )
                elif is_non_authoritative_source:
                    extra_notes.append("[Advisory preview: source document is draft/future-effective/uncertain.]")
                if has_uncertain_meta:
                    extra_notes.append("[Uncertain metadata: missing date, scope, or authority requires human review.]")
                if next_depth >= 2:
                    extra_notes.append("[Potential indirect impact via multi-hop path; not confirmed outdated information.]")

                combined_reason = reason if not extra_notes else f"{reason} {' '.join(extra_notes)}"
                item = ImpactedDocumentItem(
                    doc_id=neighbor_id,
                    title=n_node["title"],
                    category=n_node["category"],
                    version=n_node["version"],
                    applicable_scope=n_node["applicable_scope"],
                    approval_status=n_node["approval_status"],
                    effective_period=n_node["effective_period"],
                    source_authority=n_node["source_authority"],
                    lifecycle_status=n_lc,
                    impact_depth=next_depth,
                    impact_level="direct" if next_depth == 1 else "indirect",
                    impact_tier=edge_prov,
                    edge_provenance=edge_prov,
                    review_status=r_status,
                    path_nodes=next_nodes,
                    path_edge_types=next_edges,
                    review_reason=combined_reason,
                    advisory_only=advisory,
                )
                if next_depth == 1:
                    direct_items.append(item)
                else:
                    indirect_items.append(item)

                next_frontier.append((neighbor_id, next_depth, next_nodes, next_edges))

            frontier = next_frontier

        # Stage 2: Depth-1 inferred 'related_to' neighbors not already reached in Stage 1.
        inferred_edges = list(graph.in_edges(target_doc_id, keys=True, data=True)) + list(
            graph.out_edges(target_doc_id, keys=True, data=True)
        )
        seen_inferred: set[str] = set()
        for u, v, _, data in inferred_edges:
            if data["relationship_type"] != "related_to":
                continue
            other_id = u if v == target_doc_id else v
            if other_id in visited or other_id in seen_inferred:
                continue
            seen_inferred.add(other_id)
            n_node = graph.nodes[other_id]
            n_lc = n_node.get("lifecycle_status", "active_dated")
            n_scope = (n_node.get("applicable_scope") or "").strip().lower()

            if n_lc == "historical_preserved":
                msg = f"Historical document preserved (similarity link ignored for errors): '{n_node['title']}' ({other_id})."
                if msg not in preserved_historical:
                    preserved_historical.append(msg)
                continue
            if source_scope and n_scope and source_scope != n_scope:
                msg = f"Scope exception preserved (semantic similarity only): '{n_node['title']}' ({other_id}, Scope: {n_node['applicable_scope']})."
                if msg not in preserved_scopes:
                    preserved_scopes.append(msg)
                continue

            inferred_items.append(
                ImpactedDocumentItem(
                    doc_id=other_id,
                    title=n_node["title"],
                    category=n_node["category"],
                    version=n_node["version"],
                    applicable_scope=n_node["applicable_scope"],
                    approval_status=n_node["approval_status"],
                    effective_period=n_node["effective_period"],
                    source_authority=n_node["source_authority"],
                    lifecycle_status=n_lc,
                    impact_depth=1,
                    impact_level="direct",
                    impact_tier="potential_inferred",
                    edge_provenance="inferred_similarity",
                    review_status=data.get("review_status", "unreviewed_similarity"),
                    path_nodes=[target_doc_id, other_id],
                    path_edge_types=["related_to"],
                    review_reason=data["reason"],
                    advisory_only=True,
                )
            )

        elapsed = time.perf_counter() - t0
        return ImpactAnalysisResult(
            status="success",
            message=(
                f"Impact analysis for '{source_node['title']}' (max depth {depth_limit}): "
                f"{len(direct_items)} direct candidate(s), {len(indirect_items)} indirect candidate(s), "
                f"{len(inferred_items)} potential similarity review(s)."
            ),
            target_doc_id=target_doc_id,
            target_title=source_node["title"],
            reference_date=ref_str,
            max_depth=depth_limit,
            directly_affected=direct_items,
            indirectly_affected=indirect_items,
            potential_inferred=inferred_items,
            preserved_historical_notes=preserved_historical,
            preserved_scope_exceptions=preserved_scopes,
            source_lifecycle_warning=source_warning,
            traversal_seconds=elapsed,
        )
