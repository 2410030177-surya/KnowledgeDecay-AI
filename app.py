"""KnowledgeDecay AI — Streamlit Entry Point (Phase 4: Chunking, Embeddings & FAISS Search)."""

import streamlit as st

from config.settings import get_settings
from ui.pages_ingestion import render_ingestion_page


def main() -> None:
    """Render the KnowledgeDecay AI application."""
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

    render_ingestion_page(settings)


if __name__ == "__main__":
    main()
