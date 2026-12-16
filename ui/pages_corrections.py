"""Streamlit tab for Phase 11 AI-Generated Corrections & Human-in-the-Loop Approval Workflow."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import streamlit as st

from config.settings import Settings
from src.db.repository import (
    ALLOWED_CORRECTION_STATUSES,
    DocumentNotFoundError,
    DocumentRepository,
    StaleCorrectionError,
)
from src.embeddings.vector_store import FaissVectorStore
from src.rag.correction_engine import CorrectionEngine
from src.rag.llm_client import LocalLLMClient
from ui.pages_contradictions import _get_lazy_nli
from ui.pages_search import _get_lazy_embedder


def _build_finding_options(
    finding_source: str,
    repository: DocumentRepository,
) -> dict[str, tuple[str, dict[str, Any] | None]]:
    """Map human-readable finding labels to (finding_id, optional_graph_context)."""
    options: dict[str, tuple[str, dict[str, Any] | None]] = {}
    if finding_source == "outdated":
        for item in repository.list_outdated_findings():
            label = (
                f"[{item['finding_type']}] {item['outdated_doc_title']} "
                f"({item['outdated_doc_id']}) vs {item['authoritative_doc_id']} "
                f"[{item['finding_id']}]"
            )
            options[label] = (item["finding_id"], None)
    elif finding_source == "contradiction":
        for item in repository.list_contradiction_findings():
            label = (
                f"[{item['conflict_category']}] {item['doc_title_a']} ({item['doc_id_a']}) "
                f"vs {item['doc_title_b']} ({item['doc_id_b']}) [{item['finding_id']}]"
            )
            options[label] = (item["finding_id"], None)
    elif finding_source == "duplicate":
        for item in repository.list_duplicate_findings():
            label = (
                f"[{item['finding_type']}] {item['doc_title_a']} ({item['doc_id_a']}) "
                f"vs {item['doc_title_b']} ({item['doc_id_b']}) [{item['finding_id']}]"
            )
            options[label] = (item["finding_id"], None)
    elif finding_source == "graph_impact":
        impact = st.session_state.get("last_kg_impact")
        if impact is not None and impact.status == "success":
            items = impact.directly_affected + impact.indirectly_affected + impact.potential_inferred
            for item in items:
                fid = f"{impact.target_doc_id}->{item.doc_id}"
                label = (
                    f"[Depth {item.impact_depth} | {item.edge_provenance}] {item.title} "
                    f"({item.doc_id}) via {item.path_edge_types}"
                )
                ctx = {
                    "doc_id": item.doc_id,
                    "source_doc_id": impact.target_doc_id,
                    "edge_provenance": item.edge_provenance,
                    "impact_depth": item.impact_depth,
                    "path_edge_types": item.path_edge_types,
                    "advisory_only": item.advisory_only,
                    "review_reason": item.review_reason,
                }
                options[label] = (fid, ctx)
    return options


def _render_suggestion_card(
    item: dict[str, Any],
    repository: DocumentRepository,
    reviewer_label: str,
) -> None:
    """Render side-by-side comparison, citations, HITL review buttons, and immutable history."""
    cid = str(item["correction_id"])
    status = str(item["review_status"])
    orig_doc = repository.get_document(item["original_doc_id"])
    orig_title = orig_doc["title"] if orig_doc else f"{item['original_doc_id']} (Deleted/Missing)"

    header = (
        f"[{status.upper()}] {cid} | {item['finding_type']} `{item['finding_id']}` "
        f"| Doc: {orig_title} (`{item['original_doc_id']}`)"
    )
    with st.expander(header, expanded=status in ("pending_review", "needs_manual_review")):
        st.caption(
            f"Reference Date: `{item['reference_date']}` | Scope: `{item['applicable_scope']}` | "
            f"Model: `{item['model_id']}` | Created: `{item['created_at']}`"
        )
        if status == "stale":
            st.error(
                f"STALE SUGGESTION: {item.get('stale_reason') or 'Underlying document or evidence changed.'} "
                "Cannot approve stale corrections — regenerate against current evidence."
            )

        col_orig, col_ai = st.columns(2)
        with col_orig:
            st.markdown("**Original Problematic Passage (Read-Only Snapshot)**")
            st.caption(
                f"Page {item.get('original_page_number') or '?'} | "
                f"Section: {item.get('original_section') or 'N/A'} | Chunk: `{item.get('original_chunk_id') or 'N/A'}`"
            )
            st.info(item["original_passage"])
        with col_ai:
            st.markdown("**AI-Generated Suggestion (Preserved)**")
            st.success(item["suggested_correction"])

        if item.get("edited_correction"):
            st.markdown("**Human-Edited Correction (Distinct from Original AI Suggestion)**")
            st.warning(item["edited_correction"])

        st.markdown(f"**Detected Issue Explanation:** {item['explanation']}")
        st.markdown(f"**Correction Reason:** {item['correction_reason']}")

        try:
            warnings_list = json.loads(item["validation_warnings_json"] or "[]")
        except json.JSONDecodeError:
            warnings_list = []
        if warnings_list:
            with st.expander(f"Validation Warnings ({len(warnings_list)})", expanded=status == "needs_manual_review"):
                for w in warnings_list:
                    st.markdown(f"- {w}")

        try:
            citations = json.loads(item["supporting_citations_json"] or "[]")
        except json.JSONDecodeError:
            citations = []
        with st.expander(f"Supporting Source Citations ({len(citations)})", expanded=False):
            if not citations:
                st.caption("No supporting citations attached.")
            for cit in citations:
                st.markdown(
                    f"**[{cit.get('label', 'S?')}] {cit.get('doc_title', '')}** (`{cit.get('doc_id', '')}`, "
                    f"Page {cit.get('page_number', '?')}, Section: {cit.get('section_heading') or 'N/A'}, "
                    f"Chunk `{cit.get('chunk_id', '')}`)"
                )
                st.caption(
                    f"Status: `{cit.get('approval_status', '?')}` | Scope: `{cit.get('applicable_scope', '?')}` | "
                    f"Effective: `{cit.get('effective_period', '?')}` | Authority: {cit.get('source_authority', '?')}"
                )
                st.code(cit.get("supporting_text", ""), language=None)

        st.markdown("---")
        initial_edit_value = item.get("edited_correction") or item["suggested_correction"]
        edited_text = st.text_area(
            "Editable Correction Text (Human-in-the-Loop)",
            value=initial_edit_value,
            height=110,
            key=f"corr_edit_{cid}",
            disabled=status in ("stale", "rejected"),
        )
        notes_input = st.text_input(
            "Review Notes",
            value=item.get("review_notes") or "",
            placeholder="Explain approval, edit rationale, or rejection reason...",
            key=f"corr_notes_{cid}",
            disabled=status == "stale",
        )

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            if st.button("Save Edited Draft", key=f"corr_save_edit_{cid}", disabled=status in ("stale", "rejected")):
                try:
                    repository.save_edited_correction(
                        cid,
                        edited_text=edited_text,
                        reviewer_label=reviewer_label,
                        notes=notes_input,
                    )
                    st.info("Saved human draft edit without approving (explicit approval is still required).")
                    st.rerun()
                except (ValueError, StaleCorrectionError, DocumentNotFoundError) as exc:
                    st.error(str(exc))
        with b2:
            if st.button(
                "Approve Original/Current",
                key=f"corr_approve_{cid}",
                disabled=status in ("stale", "rejected", "needs_manual_review"),
            ):
                try:
                    repository.approve_correction(
                        cid,
                        reviewer_label=reviewer_label,
                        notes=notes_input,
                    )
                    st.success(f"Approved '{cid}'. Original uploaded documents remain untouched.")
                    st.rerun()
                except (ValueError, StaleCorrectionError, DocumentNotFoundError) as exc:
                    st.error(str(exc))
        with b3:
            if st.button("Edit & Approve", key=f"corr_edit_approve_{cid}", disabled=status in ("stale", "rejected")):
                try:
                    repository.approve_correction(
                        cid,
                        reviewer_label=reviewer_label,
                        notes=notes_input,
                        edited_text=edited_text,
                    )
                    st.success(f"Saved edited text and approved '{cid}'. Original uploaded documents remain untouched.")
                    st.rerun()
                except (ValueError, StaleCorrectionError, DocumentNotFoundError) as exc:
                    st.error(str(exc))
        with b4:
            if st.button(
                "Reject",
                key=f"corr_reject_{cid}",
                disabled=status in ("stale", "rejected", "approved", "edited_and_approved"),
            ):
                try:
                    repository.reject_correction(
                        cid,
                        reviewer_label=reviewer_label,
                        notes=notes_input,
                    )
                    st.warning(f"Rejected suggestion '{cid}'. Audit history preserved.")
                    st.rerun()
                except (ValueError, StaleCorrectionError, DocumentNotFoundError) as exc:
                    st.error(str(exc))

        history = repository.get_correction_review_history(cid)
        with st.expander(f"Immutable Review Audit History ({len(history)})", expanded=False):
            for h in history:
                st.markdown(
                    f"- `{h['acted_at']}` | **{h['action']}** (`{h['previous_status'] or 'none'}` -> "
                    f"`{h['new_status']}`) by `{h['reviewer_label']}`"
                )
                if h.get("notes"):
                    st.caption(f"Notes: {h['notes']}")
                if h.get("edited_text_snapshot"):
                    st.caption(f"Edited Snapshot: {h['edited_text_snapshot']}")


def render_corrections_tab(settings: Settings, repository: DocumentRepository) -> None:
    """Render Phase 11 AI Correction Suggestions & Human-in-the-Loop Approval Workflow tab."""
    st.subheader("AI Corrections & Human-in-the-Loop Review")
    st.info(
        "AI suggestions are generated offline from Temporal RAG evidence and NEVER approved automatically. "
        "Original uploaded PDF/TXT files and extracted text remain strictly unmodified even after human approval. "
        "The local reviewer label records audit attribution locally and is not authenticated RBAC."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        ref_date = st.date_input("Reference Date", value=date.today(), key="corr_ref_date")
    with c2:
        reviewer_label = st.text_input(
            "Local Reviewer Label",
            value=settings.default_reviewer_label,
            key="corr_reviewer_label",
        )
    with c3:
        finding_source = st.selectbox(
            "Finding Source Type",
            ["outdated", "contradiction", "duplicate", "graph_impact"],
            key="corr_finding_source",
        )

    finding_options = _build_finding_options(finding_source, repository)
    if not finding_options:
        st.caption(
            f"No `{finding_source}` findings available yet. Run the corresponding detection or graph impact scan first."
        )
    else:
        chosen_label = st.selectbox(
            "Select Finding for Correction Suggestion",
            list(finding_options.keys()),
            key="corr_selected_finding",
        )
        finding_id, graph_ctx = finding_options[chosen_label]

        if st.button("Generate Correction", type="primary", key="corr_generate_btn"):
            embedder = _get_lazy_embedder(
                model_id=settings.embedding_model_id,
                device=settings.embedding_device,
                batch_size=settings.embedding_batch_size,
                query_instruction=settings.embedding_query_instruction,
            )
            nli = _get_lazy_nli(model_id=settings.nli_model_id, device=settings.nli_device, batch_size=settings.nli_batch_size)
            vector_store = FaissVectorStore(settings=settings, repository=repository, embedder=embedder)
            llm_client = LocalLLMClient(settings=settings)
            engine = CorrectionEngine(
                settings=settings,
                repository=repository,
                embedder=embedder,
                vector_store=vector_store,
                llm_client=llm_client,
                nli_classifier=nli,
            )
            with st.spinner("Retrieving temporal evidence, generating grounded suggestion, and validating..."):
                res = engine.generate_correction(
                    finding_type=finding_source,
                    finding_id=finding_id,
                    reference_date=ref_date,
                    graph_impact_context=graph_ctx,
                    actor_label=reviewer_label.strip() or settings.default_reviewer_label,
                )
            st.caption(
                f"Timing — Retrieval: {res.retrieval_seconds * 1000:.1f} ms | "
                f"Generation: {res.generation_seconds:.2f} s | "
                f"Validation: {res.validation_seconds * 1000:.1f} ms"
            )
            if res.status == "error":
                st.error(res.message)
            elif res.status == "duplicate_active":
                st.info(res.message)
            elif res.status == "needs_manual_review":
                st.warning(res.message)
            else:
                st.success(res.message)

    st.markdown("---")
    summary = repository.get_correction_summary_counts()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Suggestions", summary.get("total", 0))
    m2.metric("Pending Review", summary.get("pending_review", 0) + summary.get("needs_manual_review", 0))
    m3.metric("Approved / Edited", summary.get("approved", 0) + summary.get("edited_and_approved", 0))
    m4.metric("Rejected", summary.get("rejected", 0))
    m5.metric("Stale", summary.get("stale", 0))

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        status_filter = st.selectbox(
            "Filter Suggestions by Status",
            ["all", *ALLOWED_CORRECTION_STATUSES],
            key="corr_status_filter",
        )
    with col_f2:
        if st.button("Revalidate Against Reference Date", key="corr_revalidate_btn"):
            embedder = _get_lazy_embedder(
                model_id=settings.embedding_model_id,
                device=settings.embedding_device,
                batch_size=settings.embedding_batch_size,
                query_instruction=settings.embedding_query_instruction,
            )
            vector_store = FaissVectorStore(settings=settings, repository=repository, embedder=embedder)
            llm_client = LocalLLMClient(settings=settings)
            engine = CorrectionEngine(
                settings=settings,
                repository=repository,
                embedder=embedder,
                vector_store=vector_store,
                llm_client=llm_client,
                nli_classifier=None,
            )
            stale_count = engine.revalidate_active_suggestions(reference_date=ref_date)
            if stale_count:
                st.warning(f"Marked {stale_count} suggestion(s) as stale after evidence/date revalidation.")
            else:
                st.info("All active suggestions remain consistent with current SQLite documents and reference date.")

    suggestions = repository.list_correction_suggestions(
        review_status=None if status_filter == "all" else status_filter
    )
    if not suggestions:
        st.caption("No correction suggestions recorded for the selected status filter.")
        return

    for item in suggestions:
        _render_suggestion_card(
            item=item,
            repository=repository,
            reviewer_label=reviewer_label.strip() or settings.default_reviewer_label,
        )
