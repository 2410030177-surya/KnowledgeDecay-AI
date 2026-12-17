"""Phase 12 Knowledge Health Dashboard UI (SQLite metrics, Plotly charts, priority queue, exports)."""

from __future__ import annotations

import html
from datetime import date
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from config.settings import Settings
from src.analysis.health_dashboard import (
    KNOWLEDGE_HEALTH_FORMULA,
    DashboardFilters,
    KnowledgeHealthReport,
    build_health_report_csv,
    build_health_report_markdown,
    compute_knowledge_health,
)
from src.db.repository import ALLOWED_CORRECTION_STATUSES, DocumentRepository
from src.ingestion.validators import ALLOWED_APPROVAL_STATUSES, ALLOWED_CATEGORIES
from ui.theme import navigate_to_page, status_pill_html


def _make_bar_figure(labels: list[str], values: list[int], title: str, color: str = "#3B82F6"):
    import plotly.graph_objects as go

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=color,
                text=values,
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=320,
        margin={"l": 16, "r": 16, "t": 44, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E5ECF6"},
        xaxis={"showgrid": False},
        yaxis={"gridcolor": "#1E3050"},
    )
    return fig


def _make_donut_figure(labels: list[str], values: list[int], title: str, colors: list[str]):
    import plotly.graph_objects as go

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker={"colors": colors},
                textinfo="label+value",
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=320,
        margin={"l": 12, "r": 12, "t": 44, "b": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E5ECF6"},
        showlegend=True,
    )
    return fig


def _probe_local_ollama_lightweight(settings: Settings) -> tuple[bool, list[str], str]:
    """Check localhost Ollama availability quickly without loading any model weights."""
    try:
        resp = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=0.35)
        if resp.status_code == 200:
            models = [str(m.get("name", "")) for m in resp.json().get("models", []) if m.get("name")]
            return True, models, f"Reachable at {settings.ollama_base_url}"
        return False, [], f"HTTP {resp.status_code} from {settings.ollama_base_url}"
    except Exception:
        return False, [], f"Offline / not running at {settings.ollama_base_url}"


def _render_system_status_panel(settings: Settings, repository: DocumentRepository, report: KnowledgeHealthReport) -> None:
    """Render lightweight local system status without loading BGE, NLI, or Llama."""
    st.markdown("### Local System & Privacy Status")
    c_db = settings.sqlite_db_path.exists()
    c_faiss = settings.faiss_index_path.exists()

    if "kd_ollama_probe_cache" not in st.session_state or st.button("Refresh Local Ollama Check", key="dash_refresh_ollama"):
        st.session_state["kd_ollama_probe_cache"] = _probe_local_ollama_lightweight(settings)
    ollama_ok, installed_models, ollama_msg = st.session_state["kd_ollama_probe_cache"]
    target_present = settings.ollama_model in installed_models

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("SQLite Database", "Ready" if c_db else "Initialized Empty")
    s2.metric(
        "FAISS Vector Index",
        f"Present ({report.kb_indexed_documents} docs)" if c_faiss else "Not Built Yet",
    )
    s3.metric("Local Ollama Service", "Running" if ollama_ok else "Not Running")
    s4.metric(
        f"Model ({settings.ollama_model})",
        "Available" if target_present else ("Unknown (Ollama Off)" if not ollama_ok else "Missing"),
    )

    last_run = report.kb_last_analysis_at or "No analysis scans completed yet"
    st.caption(
        f"Last Completed Analysis: `{last_run}` | Embeddings/NLI Device: `CPU` | "
        f"LLM Endpoint: `{settings.ollama_base_url}` ({ollama_msg}) | Dashboard Compute: `{report.compute_seconds * 1000:.1f} ms` | "
        f"Process RSS: `{report.process_rss_mb:.1f} MB`"
    )
    st.caption(
        "Privacy Note: Local C-drive processing with zero external AI API calls. "
        "Full OS-level offline network-disconnection verification remains pending (Phase 13/14), "
        "and local reviewer labels do not represent authenticated enterprise RBAC."
    )


def render_dashboard_page(settings: Settings, repository: DocumentRepository) -> None:
    """Render the default landing Knowledge Health Dashboard."""
    st.subheader("Knowledge Health Dashboard")

    all_docs = repository.list_documents()
    distinct_scopes = sorted({str(d["applicable_scope"]).strip() for d in all_docs if d.get("applicable_scope")})

    # Section 8: Dashboard Filters
    with st.container():
        f1, f2, f3 = st.columns(3)
        with f1:
            ref_date = st.date_input("Reference Date", value=date.today(), key="dash_ref_date")
        with f2:
            cat_filter = st.selectbox("Document Category", ["All", *ALLOWED_CATEGORIES], key="dash_cat")
        with f3:
            scope_filter = st.selectbox("Applicable Scope", ["All", *distinct_scopes], key="dash_scope")

        f4, f5, f6 = st.columns(3)
        with f4:
            status_filter = st.selectbox("Approval Status", ["All", *ALLOWED_APPROVAL_STATUSES], key="dash_status")
        with f5:
            finding_filter = st.selectbox("Finding Type", ["All", "contradiction", "outdated", "duplicate"], key="dash_finding_type")
        with f6:
            corr_filter = st.selectbox("Correction Review Status", ["All", *ALLOWED_CORRECTION_STATUSES], key="dash_corr_status")

    filters = DashboardFilters(
        category=cat_filter,
        applicable_scope=scope_filter,
        approval_status=status_filter,
        finding_type=finding_filter,
        correction_status=corr_filter,
        reference_date=ref_date,
    )
    report: KnowledgeHealthReport = compute_knowledge_health(
        repository=repository,
        settings=settings,
        filters=filters,
    )

    # Clear indicator when filtered view is showing a subset vs. KB totals.
    if report.filters_active:
        st.info(
            f"**Filtered View Active** — Showing `{report.total_documents}` matching document(s) out of "
            f"`{report.kb_total_documents}` KB-wide uploaded document(s) (`{report.kb_total_chunks}` KB-wide chunks)."
        )
    if report.kb_incompatible_outdated_count > 0:
        st.warning(
            f"Excluded `{report.kb_incompatible_outdated_count}` stored outdated finding(s) generated for a different "
            f"reference date than `{report.reference_date}`. Run a fresh Outdated Scan for `{report.reference_date}` if needed."
        )

    # Empty KB State
    if report.kb_total_documents == 0:
        st.markdown(
            """
            <div class="kd-hero-card">
                <h4 style="margin:0 0 6px 0; color:#F8FAFC;">No Documents Uploaded Yet</h4>
                <p style="margin:0; color:#CBD5E1;">
                    Upload synthetic or public PDF/TXT company documents, build the FAISS index, and run analysis scans
                    to compute Knowledge Health metrics. Knowledge Health Score stays <strong>Not assessed</strong> until analysis completes.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Go to Document Management",
            type="primary",
            on_click=navigate_to_page,
            args=("Document Management",),
            key="dash_empty_goto_docs",
        )
        _render_system_status_panel(settings, repository, report)
        return

    # Hero Health Score + Scan Coverage + Review Progress Banner (Sections 5 & 12)
    score_display = f"{report.health_score:.1f}%" if report.health_score is not None else "Not assessed"
    tone = (
        "green"
        if report.health_score is not None and report.health_score >= 85.0
        else ("amber" if report.health_score is not None and report.health_score >= 60.0 else ("red" if report.health_score is not None else "slate"))
    )
    pill_html = status_pill_html(report.health_status_label, tone=tone)
    rev_str = f"{report.review_progress_pct:.1f}% reviewed" if report.review_progress_pct is not None else "No suggestions yet"

    h1, h2, h3 = st.columns([2, 1, 1])
    with h1:
        safe_score = html.escape(score_display)
        safe_expl = html.escape(report.health_explanation)
        st.markdown(
            f"""
            <div class="kd-hero-card">
                <div style="font-size:0.85rem; color:#9FB3D1;">Knowledge Health Score (Active Assessed Documents)</div>
                <div style="font-size:2.0rem; font-weight:700; color:#F8FAFC; margin:4px 0;">
                    {safe_score} &nbsp; {pill_html}
                </div>
                <div style="font-size:0.82rem; color:#CBD5E1;">{safe_expl}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.metric(
            "Comprehensive Scan Coverage",
            f"{report.scan_coverage_pct:.1f}%",
            delta=f"{report.eligible_assessed_documents_count}/{report.eligible_documents_count} full | Partial: {report.partial_coverage_pct:.1f}%",
        )
    with h3:
        st.metric(
            "Correction Review Progress",
            rev_str,
            delta="Separate from Doc Health",
        )
    st.caption(f"Score Formula: `{KNOWLEDGE_HEALTH_FORMULA}`")

    # Section 4 KPI Metrics (Documents + Findings + Corrections)
    st.markdown("### Document & Indexing Overview")
    d1, d2, d3, d4, d5, d6 = st.columns(6)
    d1.metric("Uploaded Docs", report.total_documents, delta=f"KB Total: {report.kb_total_documents}" if report.filters_active else None)
    d2.metric("Indexed Docs", report.indexed_documents)
    d3.metric("Total Chunks", report.total_chunks)
    d4.metric("Active Approved", report.active_approved_documents)
    d5.metric("Historical Docs", report.historical_documents)
    d6.metric("Draft & Future", report.draft_and_future_documents)

    st.markdown("### Machine-Detected Findings & Human Review Queue")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Contradictions (Machine)", report.contradiction_findings_count, delta=f"Active unresolved: {report.contradiction_unresolved_count}")
    m2.metric("Outdated Findings", report.outdated_findings_count)
    m3.metric("Duplicates (Exact/Sem)", report.duplicate_findings_count)
    m4.metric("Pending / Manual Review", report.corr_pending + report.corr_needs_manual_review, delta=f"Manual: {report.corr_needs_manual_review}")
    m5.metric("Approved / Edited", report.corr_approved + report.corr_edited_and_approved)
    m6.metric("Rejected / Stale", report.corr_rejected + report.corr_stale, delta=f"Stale: {report.corr_stale}")

    # Section 6: Plotly Visualizations
    st.markdown("### Knowledge Analytics Visualizations")
    c_left, c_right = st.columns(2)
    with c_left:
        lc_items = [(k, v) for k, v in report.lifecycle_distribution.items() if v > 0]
        if lc_items:
            st.plotly_chart(
                _make_donut_figure(
                    [k for k, _ in lc_items],
                    [v for _, v in lc_items],
                    "Document Lifecycle Distribution",
                    ["#3B82F6", "#F59E0B", "#64748B", "#A855F7", "#06B6D4"][: len(lc_items)],
                ),
                use_container_width=True,
            )
        else:
            st.info("No documents match the selected filters for lifecycle breakdown.")
    with c_right:
        if report.total_findings_count > 0:
            st.plotly_chart(
                _make_bar_figure(
                    list(report.issue_distribution.keys()),
                    list(report.issue_distribution.values()),
                    "Machine-Detected Issue Distribution",
                    color="#60A5FA",
                ),
                use_container_width=True,
            )
        else:
            st.info("No machine-detected findings recorded yet for the active filters.")

    c_l2, c_r2 = st.columns(2)
    with c_l2:
        if report.findings_by_category:
            st.plotly_chart(
                _make_bar_figure(
                    list(report.findings_by_category.keys()),
                    list(report.findings_by_category.values()),
                    "Findings by Document Category",
                    color="#38BDF8",
                ),
                use_container_width=True,
            )
        else:
            st.info("No findings by category available yet.")
    with c_r2:
        if report.corr_total > 0:
            c_items = [(k, v) for k, v in report.correction_status_distribution.items() if v > 0]
            st.plotly_chart(
                _make_donut_figure(
                    [k for k, _ in c_items],
                    [v for _, v in c_items],
                    "Correction Review Status Distribution",
                    ["#F59E0B", "#EF4444", "#10B981", "#3B82F6", "#64748B", "#94A3B8"][: len(c_items)],
                ),
                use_container_width=True,
            )
        else:
            st.info("No AI correction suggestions generated yet.")

    # Scan Coverage & Genuine Historical Health Trend
    cov_rows = [
        {
            "Analyzer": name,
            "Eligible Assessed": f"{info['assessed_eligible']}/{info['total_eligible']}",
            "Last Completed Run": info.get("last_run") or "Not run yet",
            "Ref Date Match": (
                "Yes"
                if info.get("reference_date_compatible") is True
                else ("Different Date" if info.get("reference_date_compatible") is False else "N/A")
            ),
        }
        for name, info in report.scan_coverage_by_detector.items()
    ]
    c_cov, c_trend = st.columns(2)
    with c_cov:
        st.markdown("#### Scan Coverage by Analyzer")
        st.dataframe(pd.DataFrame(cov_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Candidate Limit Note: Contradiction and Outdated analyzers inspect top-K bounded FAISS neighbors per chunk "
            f"(nli_max_candidates_per_chunk={settings.nli_max_candidates_per_chunk}) before lifecycle filtering; "
            "100% scan coverage reflects completed runs, not exhaustive all-pairs evaluation."
        )
    with c_trend:
        st.markdown("#### Knowledge Health Trend (Timestamped Real Runs)")
        valid_snaps = [s for s in report.health_trend_snapshots if s.get("health_score") is not None]
        if len(valid_snaps) >= 2:
            import plotly.graph_objects as go

            hover_texts = [
                f"{s['captured_at']}<br>Score: {s['health_score']:.1f}%<br>"
                f"Coverage: {s['scan_coverage_pct']:.1f}%<br>Scan: {s['trigger_scan_type']}"
                for s in valid_snaps
            ]
            fig_t = go.Figure(
                data=[
                    go.Scatter(
                        x=[s["captured_at"] for s in valid_snaps],
                        y=[s["health_score"] for s in valid_snaps],
                        mode="lines+markers",
                        name="Health Score %",
                        text=hover_texts,
                        hovertemplate="%{text}<extra></extra>",
                        line={"color": "#3B82F6", "width": 2.5},
                    )
                ]
            )
            fig_t.update_layout(
                height=260,
                margin={"l": 16, "r": 16, "t": 20, "b": 24},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#E5ECF6"},
                yaxis={"range": [0, 105], "gridcolor": "#1E3050"},
            )
            st.plotly_chart(fig_t, use_container_width=True)
            cov_vals = {round(float(s["scan_coverage_pct"]), 1) for s in valid_snaps}
            if len(cov_vals) > 1:
                st.caption(
                    f"Coverage changed across runs ({sorted(cov_vals)}%); hover points to inspect exact snapshot coverage."
                )
        else:
            st.info(
                f"Insufficient historical trend snapshots for `{report.reference_date}` "
                f"({len(valid_snaps)} recorded). At least 2 completed scans are required; no synthetic values are plotted."
            )
        if report.other_ref_snapshots_count > 0:
            st.caption(
                f"Excluded {report.other_ref_snapshots_count} snapshot(s) from other reference dates to avoid incompatible comparison."
            )

    # Section 7: Prioritized Documents Requiring Review
    st.markdown("### Review Priority Queue (Explainable Heuristic Rules)")
    st.caption(
        "Priority tiers (`High`, `Medium`, `Low`) reflect explainable rule counts and source authority—"
        "they are NOT statistical probabilities of business risk."
    )
    if not report.priority_queue:
        st.info("No active documents currently flagged in the priority queue for these filters.")
    else:
        prio_df = pd.DataFrame(
            [
                {
                    "Priority": item.priority_level,
                    "Doc ID": item.doc_id,
                    "Title": item.title,
                    "Scope": item.applicable_scope,
                    "Outdated": item.outdated_count,
                    "Contradictions": item.contradiction_count,
                    "Duplicates": item.duplicate_count,
                    "Signal Provenance": item.signal_provenance,
                    "Correction Status": item.correction_status,
                    "Reason": item.reason,
                }
                for item in report.priority_queue
            ]
        )
        st.dataframe(prio_df, use_container_width=True, hide_index=True)

        for item in report.priority_queue[:5]:
            with st.expander(f"[{item.priority_level}] {item.title} (`{item.doc_id}`) — {item.correction_status}"):
                st.write(f"**Explanation:** {item.reason}")
                st.caption(
                    f"Authority: {item.source_authority} (Tier {item.authority_tier}) | "
                    f"Provenance: `{item.signal_provenance}` | Lifecycle: `{item.lifecycle_status}`"
                )
                st.button(
                    f"Open {item.recommended_page}",
                    key=f"dash_nav_{item.doc_id}",
                    on_click=navigate_to_page,
                    args=(item.recommended_page,),
                )

    # Recent Review Activity + Section 11 Report Exports
    col_act, col_exp = st.columns([3, 2])
    with col_act:
        st.markdown("### Recent Human Review Activity")
        if not report.recent_review_activity:
            st.caption("No correction review actions recorded yet.")
        else:
            act_df = pd.DataFrame(
                [
                    {
                        "Timestamp": h["acted_at"],
                        "Action": h["action"],
                        "Correction": h["correction_id"],
                        "Doc ID": h["original_doc_id"],
                        "Status": f"{h['previous_status'] or 'none'} -> {h['new_status']}",
                        "Reviewer Label": h["reviewer_label"],
                    }
                    for h in report.recent_review_activity
                ]
            )
            st.dataframe(act_df, use_container_width=True, hide_index=True)

    with col_exp:
        st.markdown("### Export Knowledge Health Summary")
        st.caption("Exports contain summary metrics and metadata only (never full document contents or external uploads).")
        md_bytes = build_health_report_markdown(report, filters).encode("utf-8")
        csv_bytes = build_health_report_csv(report).encode("utf-8")
        st.download_button(
            "Download Markdown Summary (.md)",
            data=md_bytes,
            file_name=f"knowledge_health_{report.reference_date}.md",
            mime="text/markdown",
            key="dash_dl_md",
        )
        st.download_button(
            "Download CSV Summary (.csv)",
            data=csv_bytes,
            file_name=f"knowledge_health_{report.reference_date}.csv",
            mime="text/csv",
            key="dash_dl_csv",
        )

    st.markdown("---")
    _render_system_status_panel(settings, repository, report)
