"""Phase 12 Knowledge Health Dashboard analytics, scoring, priority queue, and exports.

All metrics come directly from SQLite metadata, analysis findings, correction review history,
and lightweight SQLite-only knowledge graph edges without loading BGE, DeBERTa NLI, or Llama.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

import psutil

from config.settings import Settings
from src.analysis.outdated_detector import (
    _select_active_superseding_map,
    compute_authority_rank,
    evaluate_document_lifecycle,
    parse_reference_date,
)
from src.db.repository import ALLOWED_CORRECTION_STATUSES, DocumentRepository
from src.graph.knowledge_graph import KnowledgeGraphService

KNOWLEDGE_HEALTH_FORMULA = (
    "100 * (eligible assessed active documents without unresolved detected issues "
    "/ total eligible assessed active documents)"
)
HEALTH_LIMITATIONS_NOTE = (
    "Heuristic based on machine-detected findings for scanned active documents; "
    "does not represent verified factual accuracy. Approved corrections do not modify "
    "original documents or automatically improve this score."
)


@dataclass(frozen=True)
class DashboardFilters:
    """User-selected dashboard scope, category, status, finding, and reference-date filters."""

    category: str = "All"
    applicable_scope: str = "All"
    approval_status: str = "All"
    finding_type: str = "All"  # "All", "contradiction", "outdated", "duplicate"
    correction_status: str = "All"
    reference_date: date | str | None = None


@dataclass(frozen=True)
class ReviewPriorityItem:
    """One prioritized document surfaced from explainable rules (not a risk probability)."""

    doc_id: str
    title: str
    category: str
    applicable_scope: str
    approval_status: str
    lifecycle_status: str
    source_authority: str
    authority_tier: int
    priority_level: str  # "High", "Medium", "Low"
    outdated_count: int
    contradiction_count: int
    duplicate_count: int
    graph_impact_count: int
    signal_provenance: str
    correction_status: str
    reason: str
    recommended_page: str


@dataclass(frozen=True)
class KnowledgeHealthReport:
    """Complete verified Knowledge Health Dashboard snapshot derived strictly from SQLite."""

    generated_at: str
    reference_date: str
    filters_active: bool
    # Unfiltered KB-wide metrics (always clearly labeled separately when filters are active)
    kb_total_documents: int
    kb_indexed_documents: int
    kb_total_chunks: int
    kb_last_analysis_at: str | None
    kb_incompatible_outdated_count: int
    # Filtered document & chunk metrics
    total_documents: int
    indexed_documents: int
    total_chunks: int
    active_approved_documents: int
    historical_documents: int
    draft_and_future_documents: int
    # Filtered findings counts (machine-detected unless human-reviewed)
    contradiction_findings_count: int
    contradiction_unresolved_count: int
    outdated_findings_count: int
    duplicate_findings_count: int
    total_findings_count: int
    # Correction suggestion review counts
    corr_total: int
    corr_pending: int
    corr_needs_manual_review: int
    corr_approved: int
    corr_edited_and_approved: int
    corr_rejected: int
    corr_stale: int
    # Health Score & Scan Coverage
    eligible_documents_count: int
    eligible_assessed_documents_count: int
    issue_free_assessed_count: int
    unresolved_issue_documents_count: int
    scan_coverage_pct: float
    partial_coverage_pct: float
    health_score: float | None
    health_status_label: str
    health_explanation: str
    review_progress_pct: float | None
    other_ref_snapshots_count: int = 0
    # Distributions & details
    lifecycle_distribution: dict[str, int] = field(default_factory=dict)
    issue_distribution: dict[str, int] = field(default_factory=dict)
    findings_by_category: dict[str, int] = field(default_factory=dict)
    findings_by_scope: dict[str, int] = field(default_factory=dict)
    correction_status_distribution: dict[str, int] = field(default_factory=dict)
    scan_coverage_by_detector: dict[str, dict[str, Any]] = field(default_factory=dict)
    priority_queue: list[ReviewPriorityItem] = field(default_factory=list)
    recent_review_activity: list[dict[str, Any]] = field(default_factory=list)
    health_trend_snapshots: list[dict[str, Any]] = field(default_factory=list)
    compute_seconds: float = 0.0
    process_rss_mb: float = 0.0


def _parse_assessed_doc_ids(raw_json: str | None) -> set[str]:
    if not raw_json:
        return set()
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return set()
    if isinstance(parsed, list):
        return {str(x) for x in parsed}
    if isinstance(parsed, dict):
        return {str(x) for x in parsed.get("doc_ids", [])}
    return set()


def _latest_timestamp(scan_states: dict[str, dict[str, str]]) -> str | None:
    timestamps = [
        info["updated_at"]
        for key, info in scan_states.items()
        if key in (
            "contradiction_scan_config",
            "duplicate_scan_config",
            "outdated_scan_config",
            "contradiction_assessed_docs",
            "duplicate_assessed_docs",
            "outdated_assessed_docs",
        )
        and info.get("updated_at")
    ]
    return max(timestamps) if timestamps else None


def compute_knowledge_health(
    repository: DocumentRepository,
    settings: Settings | None = None,
    filters: DashboardFilters | None = None,
    min_coverage_pct: float = 50.0,
) -> KnowledgeHealthReport:
    """Compute filtered + KB-wide health metrics purely from SQLite without loading AI models."""
    t0 = time.perf_counter()
    cfg = settings or Settings(sqlite_db_path=repository.db_path)
    flt = filters or DashboardFilters()
    ref_date = parse_reference_date(flt.reference_date)
    ref_str = ref_date.isoformat()

    all_docs = repository.list_documents()
    docs_by_id = {d["doc_id"]: d for d in all_docs}
    kb_stats = repository.get_indexing_stats()
    all_chunks = repository.get_all_chunks_with_hash_and_docs()
    scan_states = repository.list_all_scan_states()

    # Track per-document chunk and indexed counts from SQLite without double counting.
    total_chunks_by_doc: dict[str, int] = {}
    indexed_chunks_by_doc: dict[str, int] = {}
    for ch in all_chunks:
        did = str(ch["doc_id"])
        total_chunks_by_doc[did] = total_chunks_by_doc.get(did, 0) + 1
        if ch.get("indexed_at"):
            indexed_chunks_by_doc[did] = indexed_chunks_by_doc.get(did, 0) + 1

    active_superseding = _select_active_superseding_map(docs_by_id, ref_date)
    lifecycles = {
        did: evaluate_document_lifecycle(doc, ref_date, active_superseding)
        for did, doc in docs_by_id.items()
    }

    # Apply metadata filters cleanly.
    filtered_docs: list[dict[str, Any]] = []
    for doc in all_docs:
        if flt.category != "All" and doc["category"] != flt.category:
            continue
        if flt.applicable_scope != "All" and doc["applicable_scope"] != flt.applicable_scope:
            continue
        if flt.approval_status != "All" and doc["approval_status"] != flt.approval_status:
            continue
        filtered_docs.append(doc)

    filtered_doc_ids = {d["doc_id"] for d in filtered_docs}
    filters_active = any(
        val != "All"
        for val in (flt.category, flt.applicable_scope, flt.approval_status, flt.finding_type, flt.correction_status)
    )

    active_approved_docs = 0
    historical_docs = 0
    draft_future_docs = 0
    indexed_filtered_docs = 0
    filtered_chunks_count = 0
    lifecycle_dist = {
        "Active Approved": 0,
        "Active But Superseded": 0,
        "Historical / Archived": 0,
        "Unapproved Draft": 0,
        "Future Effective": 0,
    }
    eligible_doc_ids: set[str] = set()

    for doc in filtered_docs:
        did = doc["doc_id"]
        lc = lifecycles[did]
        filtered_chunks_count += total_chunks_by_doc.get(did, 0)
        if indexed_chunks_by_doc.get(did, 0) > 0:
            indexed_filtered_docs += 1

        if lc == "historical_preserved":
            historical_docs += 1
            lifecycle_dist["Historical / Archived"] += 1
        elif lc == "unapproved_draft":
            draft_future_docs += 1
            lifecycle_dist["Unapproved Draft"] += 1
        elif lc == "future_effective":
            draft_future_docs += 1
            lifecycle_dist["Future Effective"] += 1
        elif lc == "active_but_superseded":
            active_approved_docs += 1
            eligible_doc_ids.add(did)
            lifecycle_dist["Active But Superseded"] += 1
        else:
            active_approved_docs += 1
            eligible_doc_ids.add(did)
            lifecycle_dist["Active Approved"] += 1

    # Retrieve all findings and enforce strict filter & reference_date rules.
    all_contras = repository.list_contradiction_findings()
    all_dups = repository.list_duplicate_findings()
    all_outdated = repository.list_outdated_findings()

    compatible_outdated_all = [f for f in all_outdated if f.get("reference_date") == ref_str]
    incompatible_outdated_count = len(all_outdated) - len(compatible_outdated_all)

    contras = [
        f for f in all_contras
        if (f["doc_id_a"] in filtered_doc_ids or f["doc_id_b"] in filtered_doc_ids)
        and flt.finding_type in ("All", "contradiction")
    ]
    dups = [
        f for f in all_dups
        if (f["doc_id_a"] in filtered_doc_ids or f["doc_id_b"] in filtered_doc_ids)
        and flt.finding_type in ("All", "duplicate")
    ]
    outdated = [
        f for f in compatible_outdated_all
        if (f["outdated_doc_id"] in filtered_doc_ids or f["authoritative_doc_id"] in filtered_doc_ids)
        and flt.finding_type in ("All", "outdated")
    ]

    unresolved_contras = [
        f for f in contras
        if f.get("conflict_category") not in ("historical_or_non_current", "scope_difference")
        and f.get("review_status") not in ("resolved", "dismissed")
    ]

    # Findings by document category & scope (count unique findings per category/scope cleanly).
    findings_by_category: dict[str, int] = {}
    findings_by_scope: dict[str, int] = {}

    def _bump_cat_scope(doc_ids: tuple[str, ...]) -> None:
        seen_cats: set[str] = set()
        seen_scopes: set[str] = set()
        for did in doc_ids:
            if did not in filtered_doc_ids or did not in docs_by_id:
                continue
            seen_cats.add(docs_by_id[did]["category"])
            seen_scopes.add(docs_by_id[did]["applicable_scope"])
        for cat in seen_cats:
            findings_by_category[cat] = findings_by_category.get(cat, 0) + 1
        for scp in seen_scopes:
            findings_by_scope[scp] = findings_by_scope.get(scp, 0) + 1

    for f in contras:
        _bump_cat_scope((f["doc_id_a"], f["doc_id_b"]))
    for f in outdated:
        _bump_cat_scope((f["outdated_doc_id"], f["authoritative_doc_id"]))
    for f in dups:
        _bump_cat_scope((f["doc_id_a"], f["doc_id_b"]))

    # Assessed document coverage across saved scan_state records (intersected with existing eligible docs).
    contra_assessed = _parse_assessed_doc_ids(
        scan_states.get("contradiction_assessed_docs", {}).get("state_value")
    ) & set(docs_by_id.keys())
    dup_assessed = _parse_assessed_doc_ids(
        scan_states.get("duplicate_assessed_docs", {}).get("state_value")
    ) & set(docs_by_id.keys())

    outdated_state_raw = scan_states.get("outdated_assessed_docs", {}).get("state_value")
    outdated_assessed: set[str] = set()
    outdated_scan_ref: str | None = None
    if outdated_state_raw:
        try:
            parsed_out = json.loads(outdated_state_raw)
            outdated_scan_ref = parsed_out.get("reference_date")
            if outdated_scan_ref == ref_str:
                outdated_assessed = {str(x) for x in parsed_out.get("doc_ids", [])} & set(docs_by_id.keys())
        except json.JSONDecodeError:
            pass

    # Comprehensive assessment requires contradiction + duplicate + date-compatible outdated scans.
    # Single-document KBs cannot run cross-doc contradictions, so require duplicate + outdated scans there.
    partial_assessed = (contra_assessed | dup_assessed | outdated_assessed) & eligible_doc_ids
    partial_coverage_pct = (
        round(100.0 * len(partial_assessed) / len(eligible_doc_ids), 1)
        if eligible_doc_ids
        else 0.0
    )
    if len(docs_by_id) >= 2:
        eligible_assessed = (contra_assessed & dup_assessed & outdated_assessed) & eligible_doc_ids
    else:
        eligible_assessed = (dup_assessed & outdated_assessed) & eligible_doc_ids

    scan_coverage_pct = (
        round(100.0 * len(eligible_assessed) / len(eligible_doc_ids), 1)
        if eligible_doc_ids
        else 0.0
    )

    scan_coverage_by_detector = {
        "Contradiction Scan": {
            "assessed_eligible": len(contra_assessed & eligible_doc_ids),
            "total_eligible": len(eligible_doc_ids),
            "last_run": scan_states.get("contradiction_scan_config", {}).get("updated_at"),
            "reference_date_compatible": True,
        },
        "Duplicate Scan": {
            "assessed_eligible": len(dup_assessed & eligible_doc_ids),
            "total_eligible": len(eligible_doc_ids),
            "last_run": scan_states.get("duplicate_scan_config", {}).get("updated_at"),
            "reference_date_compatible": True,
        },
        "Outdated Scan": {
            "assessed_eligible": len(outdated_assessed & eligible_doc_ids),
            "total_eligible": len(eligible_doc_ids),
            "last_run": scan_states.get("outdated_scan_config", {}).get("updated_at"),
            "reference_date_compatible": outdated_scan_ref == ref_str if outdated_scan_ref else None,
            "scan_reference_date": outdated_scan_ref,
        },
    }

    # Determine unique eligible assessed documents with unresolved detected issues.
    # Approving a correction suggestion does NOT automatically remove original document issues here.
    issue_doc_ids: set[str] = set()
    outdated_by_doc: dict[str, int] = {}
    contra_by_doc: dict[str, int] = {}
    dup_by_doc: dict[str, int] = {}

    for did in eligible_assessed:
        if lifecycles.get(did) == "active_but_superseded":
            issue_doc_ids.add(did)

    for f in compatible_outdated_all:
        if f.get("review_status") in ("resolved", "dismissed"):
            continue
        od = f["outdated_doc_id"]
        if od in eligible_assessed:
            issue_doc_ids.add(od)
        if od in filtered_doc_ids:
            outdated_by_doc[od] = outdated_by_doc.get(od, 0) + 1
        if f["finding_type"] == "unresolved_equal_authority":
            ad = f["authoritative_doc_id"]
            if ad in eligible_assessed:
                issue_doc_ids.add(ad)
            if ad in filtered_doc_ids:
                outdated_by_doc[ad] = outdated_by_doc.get(ad, 0) + 1

    for f in all_contras:
        if f.get("conflict_category") in ("historical_or_non_current", "scope_difference"):
            continue
        if f.get("review_status") in ("resolved", "dismissed"):
            continue
        for did in (f["doc_id_a"], f["doc_id_b"]):
            if did in eligible_assessed:
                issue_doc_ids.add(did)
            if did in filtered_doc_ids:
                contra_by_doc[did] = contra_by_doc.get(did, 0) + 1

    for f in all_dups:
        if f.get("review_status") in ("resolved", "dismissed"):
            continue
        for did in {f["doc_id_a"], f["doc_id_b"]}:
            if did in eligible_assessed:
                issue_doc_ids.add(did)
            if did in filtered_doc_ids:
                dup_by_doc[did] = dup_by_doc.get(did, 0) + 1

    issue_free_assessed = len(eligible_assessed - issue_doc_ids)
    unresolved_issue_docs_count = len(issue_doc_ids)

    if not eligible_doc_ids:
        health_score = None
        health_label = "Not assessed"
        health_explanation = "No active Approved documents match the current filters."
    elif not eligible_assessed or scan_coverage_pct < min_coverage_pct:
        health_score = None
        health_label = "Not assessed"
        partial_note = (
            f" Partial single/two-scanner coverage is {partial_coverage_pct:.1f}%."
            if partial_coverage_pct > scan_coverage_pct
            else ""
        )
        health_explanation = (
            f"Insufficient comprehensive assessment coverage ({len(eligible_assessed)}/{len(eligible_doc_ids)} "
            f"eligible active docs scanned across Contradiction, Duplicate, and Date-Compatible Outdated checks = "
            f"{scan_coverage_pct:.1f}%; minimum {min_coverage_pct:.0f}% required).{partial_note}"
        )
    else:
        health_score = round(100.0 * issue_free_assessed / len(eligible_assessed), 1)
        if health_score >= 85.0:
            health_label = "Healthy"
        elif health_score >= 60.0:
            health_label = "Needs Review"
        else:
            health_label = "At Risk"
        health_explanation = (
            f"{issue_free_assessed} of {len(eligible_assessed)} eligible assessed active doc(s) have "
            f"no unresolved detected issues ({scan_coverage_pct:.1f}% scan coverage). {HEALTH_LIMITATIONS_NOTE}"
        )

    # Filter correction suggestions cleanly without distorting KB audit counts.
    all_corrs = repository.list_correction_suggestions()
    filtered_corrs: list[dict[str, Any]] = []
    for c in all_corrs:
        try:
            ev_ids = set(json.loads(c.get("evidence_doc_ids_json") or "[]"))
        except json.JSONDecodeError:
            ev_ids = set()
        if filtered_doc_ids and c["original_doc_id"] not in filtered_doc_ids and not (ev_ids & filtered_doc_ids):
            continue
        if not filtered_doc_ids and filters_active:
            continue
        if flt.correction_status != "All" and c["review_status"] != flt.correction_status:
            continue
        filtered_corrs.append(c)

    corr_counts = {st: 0 for st in ALLOWED_CORRECTION_STATUSES}
    corr_status_by_doc: dict[str, set[str]] = {}
    for c in filtered_corrs:
        st_val = str(c["review_status"])
        corr_counts[st_val] = corr_counts.get(st_val, 0) + 1
        corr_status_by_doc.setdefault(c["original_doc_id"], set()).add(st_val)

    corr_total = len(filtered_corrs)
    reviewed_done = corr_counts["approved"] + corr_counts["edited_and_approved"] + corr_counts["rejected"]
    review_progress_pct = round(100.0 * reviewed_done / corr_total, 1) if corr_total > 0 else None

    # Lightweight SQLite-only knowledge graph edges (vector_store=None -> zero FAISS/BGE loading!).
    kg_build = KnowledgeGraphService(cfg, repository, vector_store=None).build_graph(
        reference_date=ref_date,
        include_similarity_edges=False,
    )
    graph_degree_by_doc: dict[str, tuple[int, set[str]]] = {}
    if kg_build.status == "success":
        for u, v, _, data in kg_build.graph.edges(keys=True, data=True):
            prov = str(data.get("provenance") or "machine_detected")
            for nid in (u, v):
                cnt, provs = graph_degree_by_doc.get(nid, (0, set()))
                graph_degree_by_doc[nid] = (cnt + 1, provs | {prov})

    # Build explainable Review Priority queue over filtered active/affected documents.
    priority_items: list[ReviewPriorityItem] = []
    tier_order = {"High": 0, "Medium": 1, "Low": 2}
    for doc in filtered_docs:
        did = doc["doc_id"]
        lc = lifecycles[did]
        if lc in ("historical_preserved", "unapproved_draft", "future_effective"):
            continue
        o_cnt = outdated_by_doc.get(did, 0)
        c_cnt = contra_by_doc.get(did, 0)
        d_cnt = dup_by_doc.get(did, 0)
        g_cnt, g_provs = graph_degree_by_doc.get(did, (0, set()))
        total_issues = o_cnt + c_cnt + d_cnt
        if total_issues == 0 and lc != "active_but_superseded" and g_cnt == 0:
            continue
        if total_issues == 0 and lc != "active_but_superseded":
            # Only structural graph links without unresolved findings -> skip noisy priority clutter unless superseded
            continue

        auth_tier, _ = compute_authority_rank(doc)
        if o_cnt >= 1 or lc == "active_but_superseded" or total_issues >= 2 or (auth_tier >= 3 and c_cnt >= 1):
            prio = "High"
        elif c_cnt >= 1 or d_cnt >= 1:
            prio = "Medium"
        else:
            prio = "Low"

        provs = set(g_provs)
        if total_issues > 0:
            provs.add("machine_detected")
        if lc == "active_but_superseded":
            provs.add("explicit_metadata")

        c_statuses = sorted(corr_status_by_doc.get(did, set()))
        corr_summary = ", ".join(c_statuses) if c_statuses else "no_suggestion_yet"

        reasons: list[str] = []
        if lc == "active_but_superseded":
            reasons.append("explicitly superseded while still marked Approved")
        if o_cnt:
            reasons.append(f"{o_cnt} compatible outdated finding(s)")
        if c_cnt:
            reasons.append(f"{c_cnt} potential contradiction(s)")
        if d_cnt:
            reasons.append(f"{d_cnt} duplicate finding(s)")
        if g_cnt:
            reasons.append(f"{g_cnt} graph relationship link(s)")

        if o_cnt or "pending_review" in c_statuses or "needs_manual_review" in c_statuses:
            rec_page = "AI Corrections & Human Review"
        elif c_cnt:
            rec_page = "Contradiction Detection"
        elif d_cnt:
            rec_page = "Duplicate & Outdated Detection"
        else:
            rec_page = "Knowledge Graph & Change Impact"

        priority_items.append(
            ReviewPriorityItem(
                doc_id=did,
                title=doc["title"],
                category=doc["category"],
                applicable_scope=doc["applicable_scope"],
                approval_status=doc["approval_status"],
                lifecycle_status=lc,
                source_authority=doc["source_authority"],
                authority_tier=auth_tier,
                priority_level=prio,
                outdated_count=o_cnt,
                contradiction_count=c_cnt,
                duplicate_count=d_cnt,
                graph_impact_count=g_cnt,
                signal_provenance=", ".join(sorted(provs)) or "machine_detected",
                correction_status=corr_summary,
                reason="; ".join(reasons),
                recommended_page=rec_page,
            )
        )

    priority_items.sort(
        key=lambda item: (
            tier_order.get(item.priority_level, 9),
            -(item.outdated_count + item.contradiction_count + item.duplicate_count),
            -item.authority_tier,
            item.doc_id,
        )
    )

    all_snaps_recent = repository.list_health_snapshots(reference_date=None, limit=100)
    matching_snaps = [s for s in all_snaps_recent if s.get("reference_date") == ref_str][-25:]
    other_ref_snaps_count = sum(1 for s in all_snaps_recent if s.get("reference_date") != ref_str)

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    return KnowledgeHealthReport(
        generated_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        reference_date=ref_str,
        filters_active=filters_active,
        kb_total_documents=kb_stats["total_documents"],
        kb_indexed_documents=kb_stats["indexed_documents"],
        kb_total_chunks=kb_stats["total_chunks"],
        kb_last_analysis_at=_latest_timestamp(scan_states),
        kb_incompatible_outdated_count=incompatible_outdated_count,
        total_documents=len(filtered_docs),
        indexed_documents=indexed_filtered_docs,
        total_chunks=filtered_chunks_count,
        active_approved_documents=active_approved_docs,
        historical_documents=historical_docs,
        draft_and_future_documents=draft_future_docs,
        contradiction_findings_count=len(contras),
        contradiction_unresolved_count=len(unresolved_contras),
        outdated_findings_count=len(outdated),
        duplicate_findings_count=len(dups),
        total_findings_count=len(contras) + len(outdated) + len(dups),
        corr_total=corr_total,
        corr_pending=corr_counts["pending_review"],
        corr_needs_manual_review=corr_counts["needs_manual_review"],
        corr_approved=corr_counts["approved"],
        corr_edited_and_approved=corr_counts["edited_and_approved"],
        corr_rejected=corr_counts["rejected"],
        corr_stale=corr_counts["stale"],
        eligible_documents_count=len(eligible_doc_ids),
        eligible_assessed_documents_count=len(eligible_assessed),
        issue_free_assessed_count=issue_free_assessed,
        unresolved_issue_documents_count=unresolved_issue_docs_count,
        scan_coverage_pct=scan_coverage_pct,
        partial_coverage_pct=partial_coverage_pct,
        health_score=health_score,
        health_status_label=health_label,
        health_explanation=health_explanation,
        review_progress_pct=review_progress_pct,
        other_ref_snapshots_count=other_ref_snaps_count,
        lifecycle_distribution=lifecycle_dist,
        issue_distribution={
            "Potential Contradictions": len(contras),
            "Outdated Findings (Ref Date)": len(outdated),
            "Duplicate Findings": len(dups),
        },
        findings_by_category=findings_by_category,
        findings_by_scope=findings_by_scope,
        correction_status_distribution={
            "Pending Review": corr_counts["pending_review"],
            "Needs Manual Review": corr_counts["needs_manual_review"],
            "Approved": corr_counts["approved"],
            "Edited & Approved": corr_counts["edited_and_approved"],
            "Rejected": corr_counts["rejected"],
            "Stale": corr_counts["stale"],
        },
        scan_coverage_by_detector=scan_coverage_by_detector,
        priority_queue=priority_items,
        recent_review_activity=repository.list_recent_review_history(limit=12),
        health_trend_snapshots=matching_snaps,
        compute_seconds=time.perf_counter() - t0,
        process_rss_mb=rss_mb,
    )


def record_analysis_health_snapshot(
    repository: DocumentRepository,
    trigger_scan_type: str,
    reference_date: date | str | None = None,
) -> str:
    """Compute unfiltered KB health metrics after an actual scan and store a snapshot."""
    ref_str = parse_reference_date(reference_date).isoformat()
    report = compute_knowledge_health(
        repository=repository,
        filters=DashboardFilters(reference_date=ref_str),
    )
    return repository.save_health_snapshot(
        trigger_scan_type=trigger_scan_type,
        reference_date=ref_str,
        total_documents=report.kb_total_documents,
        eligible_assessed_documents=report.eligible_assessed_documents_count,
        issue_free_documents=report.issue_free_assessed_count,
        health_score=report.health_score,
        scan_coverage_pct=report.scan_coverage_pct,
        unresolved_findings_count=report.total_findings_count,
    )


def build_health_report_markdown(
    report: KnowledgeHealthReport,
    filters: DashboardFilters | None = None,
) -> str:
    """Export a clean summary report in Markdown without raw sensitive document text."""
    flt = filters or DashboardFilters(reference_date=report.reference_date)
    score_str = f"{report.health_score:.1f}%" if report.health_score is not None else "Not assessed"
    lines = [
        "# KnowledgeDecay AI — Knowledge Health Summary Report",
        "",
        f"- **Generated At:** {report.generated_at}",
        f"- **Reference Date:** {report.reference_date}",
        (
            f"- **Filters:** Category=`{flt.category}`, Scope=`{flt.applicable_scope}`, "
            f"Approval=`{flt.approval_status}`, Finding=`{flt.finding_type}`, Correction=`{flt.correction_status}`"
        ),
        "",
        "## 1. Knowledge Health Score & Coverage",
        f"- **Knowledge Health Score:** {score_str} ({report.health_status_label})",
        f"- **Formula:** `{KNOWLEDGE_HEALTH_FORMULA}`",
        f"- **Scan Coverage:** {report.eligible_assessed_documents_count}/{report.eligible_documents_count} eligible active docs ({report.scan_coverage_pct:.1f}%)",
        f"- **Issue-Free Assessed Documents:** {report.issue_free_assessed_count} / {report.eligible_assessed_documents_count}",
        f"- **Limitations:** {HEALTH_LIMITATIONS_NOTE}",
        "",
        "## 2. Document & Findings Summary",
        f"- **Filtered Documents:** {report.total_documents} (KB-Wide: {report.kb_total_documents}, Indexed: {report.indexed_documents}, Chunks: {report.total_chunks})",
        f"- **Lifecycle:** Active Approved={report.active_approved_documents}, Historical={report.historical_documents}, Draft/Future={report.draft_and_future_documents}",
        f"- **Findings (Machine-Detected):** Contradictions={report.contradiction_findings_count} (Unresolved active={report.contradiction_unresolved_count}), Outdated={report.outdated_findings_count}, Duplicates={report.duplicate_findings_count}",
        f"- **Correction Suggestions:** Total={report.corr_total}, Pending={report.corr_pending}, Needs Manual Review={report.corr_needs_manual_review}, Approved={report.corr_approved}, Edited & Approved={report.corr_edited_and_approved}, Rejected={report.corr_rejected}, Stale={report.corr_stale}",
        "",
        "## 3. Prioritized Documents Requiring Attention",
    ]
    if not report.priority_queue:
        lines.append("No active documents currently flagged in the priority queue.")
    else:
        lines.append("| Priority | Doc ID | Title | Scope | Outdated | Contradictions | Duplicates | Correction Status | Reason |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
        for item in report.priority_queue:
            lines.append(
                f"| {item.priority_level} | `{item.doc_id}` | {item.title} | {item.applicable_scope} | "
                f"{item.outdated_count} | {item.contradiction_count} | {item.duplicate_count} | "
                f"{item.correction_status} | {item.reason} |"
            )
    return "\n".join(lines) + "\n"


def build_health_report_csv(report: KnowledgeHealthReport) -> str:
    """Export summary metrics and prioritized review queue to CSV without raw passages."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "key", "value"])
    writer.writerow(["summary", "generated_at", report.generated_at])
    writer.writerow(["summary", "reference_date", report.reference_date])
    writer.writerow(["summary", "kb_total_documents", report.kb_total_documents])
    writer.writerow(["summary", "filtered_total_documents", report.total_documents])
    writer.writerow(["summary", "eligible_assessed_documents", report.eligible_assessed_documents_count])
    writer.writerow(["summary", "scan_coverage_pct", report.scan_coverage_pct])
    writer.writerow([
        "summary",
        "health_score",
        "Not assessed" if report.health_score is None else report.health_score,
    ])
    writer.writerow(["summary", "contradiction_findings", report.contradiction_findings_count])
    writer.writerow(["summary", "outdated_findings", report.outdated_findings_count])
    writer.writerow(["summary", "duplicate_findings", report.duplicate_findings_count])
    writer.writerow(["summary", "correction_pending", report.corr_pending])
    writer.writerow(["summary", "correction_approved", report.corr_approved + report.corr_edited_and_approved])
    writer.writerow([])
    writer.writerow([
        "priority_level", "doc_id", "title", "category", "scope",
        "outdated_count", "contradiction_count", "duplicate_count",
        "signal_provenance", "correction_status", "reason",
    ])
    for item in report.priority_queue:
        writer.writerow([
            item.priority_level,
            item.doc_id,
            item.title,
            item.category,
            item.applicable_scope,
            item.outdated_count,
            item.contradiction_count,
            item.duplicate_count,
            item.signal_provenance,
            item.correction_status,
            item.reason,
        ])
    return buf.getvalue()
