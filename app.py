"""KnowledgeDecay AI — Streamlit Entry Point (Phase 2 Foundation)."""

import streamlit as st
from config.settings import get_settings


def main() -> None:
    """Render the initial Phase 2 status page."""
    settings = get_settings()
    st.set_page_config(
        page_title="KnowledgeDecay AI",
        page_icon="🧠",
        layout="wide",
    )
    st.title("KnowledgeDecay AI")
    st.caption(
        "Privacy-focused local AI for detecting outdated, contradictory, and duplicate knowledge."
    )
    st.info(
        "Phase 2 Foundation Ready. Full document ingestion, Temporal RAG, NLI contradiction "
        "detection, graph impact analysis, and dashboard modules will be built in Phases 3–15."
    )

    with st.expander("Verified Local Configuration", expanded=True):
        st.json(
            {
                "ollama_base_url": settings.ollama_base_url,
                "ollama_model": settings.ollama_model,
                "ollama_num_ctx": settings.ollama_num_ctx,
                "embedding_model_id": settings.embedding_model_id,
                "embedding_device": settings.embedding_device,
                "nli_model_id": settings.nli_model_id,
                "nli_device": settings.nli_device,
                "sqlite_db_path": str(settings.sqlite_db_path),
            }
        )


if __name__ == "__main__":
    main()
