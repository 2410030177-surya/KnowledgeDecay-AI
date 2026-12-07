"""Simple Streamlit interface for Phase 4 chunking, FAISS indexing, and semantic search."""

import streamlit as st

from config.settings import Settings
from src.db.repository import DocumentRepository
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore


@st.cache_resource
def _get_lazy_embedder(
    model_id: str,
    device: str,
    batch_size: int,
    query_instruction: str,
) -> LocalEmbedder:
    """Create one shared lazy-loaded LocalEmbedder instance across Streamlit reruns.

    The underlying SentenceTransformer weights stay unloaded until indexing or
    search is explicitly triggered.
    """
    return LocalEmbedder(
        model_id=model_id,
        device=device,
        batch_size=batch_size,
        query_instruction=query_instruction,
    )


def render_search_tab(settings: Settings, repository: DocumentRepository) -> None:
    """Render indexing controls, status summary, and semantic search."""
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

    st.subheader("Chunking & FAISS Vector Indexing")
    st.caption(
        f"Chunk size: {settings.chunk_size} chars | Overlap: {settings.chunk_overlap} chars | "
        f"Embedding model: {settings.embedding_model_id} ({settings.embedding_device.upper()}, offline)"
    )

    stats = repository.get_indexing_stats()
    consistency = vector_store.verify_consistency()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents", stats["total_documents"])
    col2.metric("Indexed Docs", stats["indexed_documents"])
    col3.metric("SQLite Chunks", stats["total_chunks"])
    col4.metric("FAISS Vectors", int(consistency["faiss_count"]))

    if not consistency["is_consistent"] and (
        stats["total_chunks"] > 0 or consistency["index_exists"]
    ):
        st.warning(
            "FAISS index and SQLite chunk records are out of sync. "
            "Use 'Rebuild FAISS Index' to synchronize them."
        )

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("Index Pending Documents", type="primary"):
            with st.spinner("Chunking and generating CPU embeddings..."):
                report = vector_store.index_pending_documents()
            if report.status == "success":
                st.success(report.message)
                st.rerun()
            elif report.status == "up_to_date":
                st.info(report.message)
            else:
                st.error(report.message)

    with btn_col2:
        if st.button("Rebuild FAISS Index"):
            with st.spinner("Rebuilding chunks and FAISS index from SQLite..."):
                report = vector_store.rebuild_index()
            if report.status == "success":
                st.success(report.message)
                st.rerun()
            elif report.status == "up_to_date":
                st.info(report.message)
            else:
                st.error(report.message)

    with btn_col3:
        if st.button("Unload Embedding Model", disabled=not embedder.is_loaded):
            embedder.unload()
            st.info("Embedding model released from RAM.")

    st.divider()
    st.subheader("Semantic Search (Vector Similarity)")
    st.caption(
        "Retrieves top matching chunks using cosine similarity. Similarity scores measure "
        "relative vector closeness (not accuracy or confidence percentages)."
    )

    with st.form("semantic_search_form"):
        query_text = st.text_input(
            "Enter a natural-language search query",
            placeholder="e.g., How many annual paid leave days do full-time staff receive?",
        )
        top_k = st.slider(
            "Number of search results (Top K)",
            min_value=1,
            max_value=20,
            value=settings.default_top_k,
        )
        submitted = st.form_submit_button("Search Documents", type="primary")

    if submitted:
        with st.spinner("Searching FAISS index..."):
            response = vector_store.search(query=query_text, top_k=top_k)

        if response.status == "error":
            st.error(response.message)
        elif response.status == "empty_index":
            st.warning(response.message)
        elif not response.results:
            st.info(response.message)
        else:
            st.success(response.message)
            for match in response.results:
                heading_part = f" | Section: {match.section_heading}" if match.section_heading else ""
                header = (
                    f"#{match.rank} — {match.doc_title} "
                    f"(Page {match.page_number}{heading_part}) | "
                    f"Cosine Similarity: {match.score:.4f}"
                )
                with st.expander(header, expanded=match.rank <= 3):
                    st.caption(
                        f"Doc ID: `{match.doc_id}` | Chunk ID: `{match.chunk_id}` | "
                        f"Version: {match.version} | Status: {match.approval_status} | "
                        f"Scope: {match.applicable_scope}"
                    )
                    st.write(match.chunk_text)
