"""Simple Streamlit tab for Phase 5 local Ollama LLM testing."""

import streamlit as st

from config.settings import Settings
from src.rag.llm_client import LocalLLMClient
from ui.pages_search import _get_lazy_embedder


def render_llm_test_tab(settings: Settings) -> None:
    """Render the Phase 5 Local AI Testing interface (not document-grounded RAG)."""
    st.subheader("Local AI Testing (Llama 3.2 3B via Ollama)")
    st.info(
        "Local LLM Testing Interface Only — This tab sends direct prompts to your local "
        "Llama 3.2 3B model for connectivity and latency testing. It is not document-grounded "
        "RAG and does not retrieve or cite uploaded documents."
    )

    llm_client = LocalLLMClient(settings)
    status = llm_client.get_status()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ollama Service", "Running" if status.is_running else "Unavailable")
    col2.metric(
        f"Model ({settings.ollama_model})",
        "Available" if status.model_available else "Missing",
    )
    col3.metric("Context / Max Tokens", f"{settings.ollama_num_ctx} / {settings.ollama_max_tokens}")
    col4.metric("Embeddings / NLI", f"{settings.embedding_device.upper()} / {settings.nli_device.upper()}")

    st.caption(
        f"SQLite Path: `data/processed/knowledgedecay.db` (Exists: {settings.sqlite_db_path.exists()}) | "
        f"FAISS Index Exists: {settings.faiss_index_path.exists()} | Localhost Endpoint: `{settings.ollama_base_url}` | "
        "OS-level offline verification pending Phase 13."
    )

    if status.is_running and status.model_available:
        st.caption(status.message)
    else:
        st.warning(status.message)

    with st.form("local_llm_test_form"):
        prompt_text = st.text_area(
            "Enter a synthetic test prompt",
            placeholder="e.g., Summarize what semantic similarity means in two short sentences.",
            height=120,
        )
        submitted = st.form_submit_button("Generate Response", type="primary")

    if submitted:
        # Unload CPU embedding model before invoking local LLM to keep RAM bounded.
        embedder = _get_lazy_embedder(
            model_id=settings.embedding_model_id,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
            query_instruction=settings.embedding_query_instruction,
        )
        with st.spinner(f"Generating local response with {settings.ollama_model}..."):
            result = llm_client.generate(prompt=prompt_text, embedder=embedder)

        if result.status == "success":
            st.success(
                f"Generated in {result.latency_seconds:.2f}s "
                f"(prompt tokens: {result.prompt_tokens}, output tokens: {result.completion_tokens})"
            )
            st.markdown("#### Generated Response")
            st.write(result.text)
        else:
            st.error(result.message)

    if st.button("Unload Model from Memory"):
        ok, msg = llm_client.unload_model()
        if ok:
            st.info(msg)
        else:
            st.warning(msg)
