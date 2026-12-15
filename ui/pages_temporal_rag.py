"""Simple Streamlit tab for Phase 9 Advanced Temporal RAG and Basic vs Temporal comparison."""

from datetime import date

import streamlit as st

from config.settings import Settings
from src.db.repository import DocumentRepository
from src.embeddings.vector_store import FaissVectorStore
from src.rag.basic_rag import BasicRAGPipeline
from src.rag.llm_client import LocalLLMClient
from src.rag.temporal_rag import TemporalRAGPipeline
from ui.pages_contradictions import _get_lazy_nli
from ui.pages_search import _get_lazy_embedder


def render_temporal_rag_tab(settings: Settings, repository: DocumentRepository) -> None:
    """Render the Advanced Temporal RAG interface with optional Basic RAG comparison."""
    st.subheader("Advanced Temporal RAG (Date-, Scope-, and Authority-Aware Q&A)")
    st.info(
        "Temporal RAG filters retrieved evidence by reference date, effective period, approval "
        "status, document authority, scope, and supersession chains. Syntactic [S#] citation "
        "validation confirms label existence, not guaranteed semantic entailment."
    )

    docs = repository.list_documents()
    distinct_scopes = sorted(
        {str(d["applicable_scope"]).strip() for d in docs if d.get("applicable_scope")}
    )
    scope_options = ["All / Auto"] + distinct_scopes

    with st.form("temporal_rag_form"):
        question = st.text_area(
            "Ask a current or historical policy question",
            placeholder="e.g., What is the refund period for standard retail purchases in December 2025?",
            height=90,
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            use_custom_ref = st.checkbox(
                "Override Reference Date",
                value=False,
                help="Unchecked uses any explicit date mentioned in the question, or today's date.",
            )
            selected_ref_date = st.date_input(
                "Reference Date",
                value=date.today(),
                disabled=not use_custom_ref,
            )
            conflict_mode = st.selectbox(
                "If Question Date Conflicts with Reference Date",
                ["prefer_question", "clarify", "prefer_selected"],
            )
        with col2:
            selected_scope = st.selectbox("Document Scope", scope_options)
            top_k = st.slider(
                "Top K applicable sources",
                min_value=1,
                max_value=8,
                value=settings.temporal_top_k,
            )
        with col3:
            min_similarity = st.slider(
                "Minimum cosine similarity",
                min_value=0.0,
                max_value=0.95,
                value=settings.temporal_min_similarity,
                step=0.05,
            )
            compare_basic = st.checkbox(
                "Compare with Basic RAG baseline",
                value=False,
                help="Run Basic RAG alongside Temporal RAG on the same question.",
            )

        submitted = st.form_submit_button("Ask Question", type="primary")

    if not submitted:
        return

    embedder = _get_lazy_embedder(
        model_id=settings.embedding_model_id,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        query_instruction=settings.embedding_query_instruction,
    )
    vector_store = FaissVectorStore(settings=settings, repository=repository, embedder=embedder)
    nli_classifier = _get_lazy_nli(
        model_id=settings.nli_model_id,
        device=settings.nli_device,
        batch_size=settings.nli_batch_size,
    )
    llm_client = LocalLLMClient(settings)

    temporal_pipeline = TemporalRAGPipeline(
        settings=settings,
        repository=repository,
        vector_store=vector_store,
        llm_client=llm_client,
        embedder=embedder,
        nli_classifier=nli_classifier,
    )

    ref_arg = selected_ref_date if use_custom_ref else None
    scope_arg = None if selected_scope == "All / Auto" else selected_scope

    with st.spinner("Running temporal retrieval, authority checks, and local Llama 3.2 inference..."):
        result = temporal_pipeline.answer_question(
            question=question,
            reference_date=ref_arg,
            scope_filter=scope_arg,
            top_k=top_k,
            min_similarity=min_similarity,
            date_conflict_mode=conflict_mode,
        )
        basic_res = None
        if compare_basic and result.status not in ("error", "empty_index"):
            basic_pipeline = BasicRAGPipeline(
                settings=settings,
                vector_store=vector_store,
                llm_client=llm_client,
                embedder=embedder,
            )
            basic_res = basic_pipeline.answer_question(
                question=question,
                top_k=top_k,
                min_similarity=min_similarity,
            )

    if result.status == "error":
        st.error(result.message)
        return
    if result.status == "empty_index":
        st.warning(result.message)
        return
    if result.status == "clarification_needed":
        st.warning(result.message)
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reference Date", result.reference_date)
    m2.metric("Selected Scope", result.selected_scope)
    m3.metric("Retrieval Time", f"{result.retrieval_seconds * 1000:.1f} ms")
    m4.metric("LLM Generation Time", f"{result.generation_seconds:.2f} s")

    st.caption(
        f"{result.date_resolution_note} | Candidates scanned: {result.retrieved_candidates_count} | "
        f"Context tokens (est.): {result.estimated_context_tokens} / {settings.rag_max_context_tokens}"
    )

    if result.has_unresolved_conflict or result.conflict_notes:
        for note in result.conflict_notes:
            st.warning(f"Unresolved Policy Conflict: {note}")
    if result.missing_metadata_warnings:
        for warn in result.missing_metadata_warnings:
            st.warning(f"Missing Metadata Uncertainty: {warn}")
    if result.supersession_warnings:
        for warn in result.supersession_warnings:
            st.warning(f"Supersession Notice: {warn}")
    if result.suspicious_sources_flagged:
        st.warning(
            f"Suspicious instruction-like lines sanitized in source(s): "
            f"{', '.join(result.suspicious_sources_flagged)}"
        )

    if result.status == "insufficient_evidence":
        st.warning(result.answer)
        if result.message:
            st.caption(result.message)
    elif result.status == "citation_warning":
        st.warning(result.message)
        st.markdown("#### Temporal RAG Answer")
        st.write(result.answer)
    else:
        st.success(f"{result.message} Cited: {', '.join(result.cited_labels)}")
        st.markdown("#### Temporal RAG Answer")
        st.write(result.answer)

    if basic_res is not None:
        with st.expander("Basic RAG vs. Temporal RAG Comparison", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Basic RAG (Baseline — Similarity Only)**")
                st.caption(
                    f"Status: `{basic_res.status}` | Cited: {basic_res.cited_labels} | "
                    f"Retrieval: {basic_res.retrieval_seconds * 1000:.1f} ms | "
                    f"Gen: {basic_res.generation_seconds:.2f} s"
                )
                st.write(basic_res.answer or basic_res.message)
            with c2:
                st.markdown(f"**Temporal RAG (Ref: `{result.reference_date}`, Scope: `{result.selected_scope}`)**")
                st.caption(
                    f"Status: `{result.status}` | Cited: {result.cited_labels} | "
                    f"Retrieval: {result.retrieval_seconds * 1000:.1f} ms | "
                    f"Gen: {result.generation_seconds:.2f} s"
                )
                st.write(result.answer)

    if result.citations:
        st.markdown("#### Applicable Source Citations")
        for item in result.citations:
            sec = f" | Section: {item.section_heading}" if item.section_heading else ""
            eff = f"{item.effective_start_date or 'unspecified'}..{item.effective_end_date or 'open'}"
            header = (
                f"[{item.label}] {item.doc_title} (v{item.version}, {item.approval_status}, "
                f"Effective: {eff}) — Cosine: {item.score:.4f}"
            )
            with st.expander(header, expanded=item.label in result.cited_labels):
                st.caption(
                    f"Doc ID: `{item.doc_id}` | Page {item.page_number}{sec} | "
                    f"Chunk: `{item.chunk_id}` | Scope: {item.applicable_scope} | "
                    f"Authority: {item.source_authority} (Tier {item.authority_tier}: {item.authority_label})"
                )
                if item.historically_retired_note:
                    st.info(item.historically_retired_note)
                st.write(item.supporting_text)

    if result.excluded_candidates:
        with st.expander(
            f"Excluded Candidate Sources ({len(result.excluded_candidates)})",
            expanded=result.status == "insufficient_evidence",
        ):
            for ex in result.excluded_candidates:
                st.markdown(
                    f"- **{ex.doc_title}** (`{ex.doc_id}`, Page {ex.page_number}, "
                    f"Cosine `{ex.score:.4f}`, Status: `{ex.approval_status}`, "
                    f"Effective: `{ex.effective_period}`, Scope: `{ex.applicable_scope}`) — "
                    f"**Excluded:** {ex.exclusion_reason}"
                )
