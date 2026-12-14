"""Simple Streamlit tab for Phase 6 Basic RAG document question answering."""

import streamlit as st

from config.settings import Settings
from src.db.repository import DocumentRepository
from src.embeddings.vector_store import FaissVectorStore
from src.rag.basic_rag import BasicRAGPipeline
from src.rag.llm_client import LocalLLMClient
from ui.pages_search import _get_lazy_embedder


def render_rag_tab(settings: Settings, repository: DocumentRepository) -> None:
    """Render the Basic RAG 'Ask Your Documents' interface (not Temporal RAG)."""
    st.subheader("Ask Your Documents (Basic RAG)")
    st.info(
        "Basic RAG Only (Not Temporal RAG) — Answers are grounded in top vector-similar "
        "passages with source citations. Basic RAG does not rank documents by latest effective "
        "date or policy authority; conflicting policies are reported side-by-side."
    )

    with st.form("basic_rag_form"):
        question = st.text_area(
            "Ask a question about your uploaded documents",
            placeholder="e.g., How many annual paid leave days are full-time employees entitled to?",
            height=90,
        )
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider(
                "Top K retrieved passages",
                min_value=1,
                max_value=10,
                value=settings.rag_top_k,
            )
        with col2:
            min_similarity = st.slider(
                "Minimum cosine similarity threshold",
                min_value=0.0,
                max_value=0.95,
                value=settings.rag_min_similarity,
                step=0.05,
                help=(
                    "Passages below this cosine score are excluded. Note that BGE v1.5 scores "
                    "typically cluster above 0.5; thresholds are a coarse filter and do not "
                    "measure factual accuracy."
                ),
            )

        submitted = st.form_submit_button("Generate Answer", type="primary")

    if submitted:
        embedder = _get_lazy_embedder(
            model_id=settings.embedding_model_id,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            query_instruction=settings.embedding_query_instruction,
        )
        vector_store = FaissVectorStore(
            settings=settings,
            repository=repository,
            embedder=embedder,
        )
        llm_client = LocalLLMClient(settings)
        pipeline = BasicRAGPipeline(
            settings=settings,
            vector_store=vector_store,
            llm_client=llm_client,
            embedder=embedder,
        )

        with st.spinner("Retrieving relevant passages and generating grounded answer..."):
            result = pipeline.answer_question(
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

        m1, m2, m3 = st.columns(3)
        m1.metric("Retrieval Time", f"{result.retrieval_seconds * 1000:.1f} ms")
        m2.metric("LLM Generation Time", f"{result.generation_seconds:.2f} s")
        m3.metric(
            "Context Tokens (est.)",
            f"{result.estimated_context_tokens} / {settings.rag_max_context_tokens}",
        )

        if result.context_budget_reached:
            st.warning(
                "Context token budget reached; some lower-ranked passages were omitted to fit "
                f"within the {settings.ollama_num_ctx}-token LLM window."
            )

        if result.suspicious_sources_flagged:
            st.warning(
                "Suspicious instruction-like lines were filtered from source(s) "
                f"{', '.join(result.suspicious_sources_flagged)} before prompting the LLM. "
                "Original passages remain preserved below."
            )

        if result.status == "insufficient_evidence":
            st.warning(result.answer)
            if result.message:
                st.caption(result.message)
        elif result.status == "citation_warning":
            st.warning(result.message)
            st.markdown("#### Answer")
            st.write(result.answer)
        else:
            st.success(
                f"{result.message} Cited labels: {', '.join(result.cited_labels)}"
            )
            st.markdown("#### Grounded Answer")
            st.write(result.answer)

        if result.citations:
            st.markdown("#### Source Citations & Supporting Passages")
            st.caption(
                "Note: Programmatic validation confirms cited [S#] labels exist in the retrieved "
                "passages; NLI entailment verification will be added in a later phase."
            )
            for item in result.citations:
                section_text = f" | Section: {item.section_heading}" if item.section_heading else ""
                title_line = (
                    f"[{item.label}] {item.doc_title} (Page {item.page_number}"
                    f"{section_text}) — Cosine: {item.score:.4f}"
                )
                with st.expander(title_line, expanded=item.label in result.cited_labels):
                    st.caption(
                        f"Doc ID: `{item.doc_id}` | Chunk ID: `{item.chunk_id}` | "
                        f"Page: {item.page_number}"
                    )
                    st.write(item.supporting_text)
