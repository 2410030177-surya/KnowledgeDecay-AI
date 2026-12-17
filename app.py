"""KnowledgeDecay AI — Streamlit Entry Point (Phase 12: Knowledge Health Dashboard)."""

import streamlit as st

from config.settings import get_settings
from ui.pages_ingestion import render_ingestion_page


def main() -> None:
    """Render the KnowledgeDecay AI enterprise governance application."""
    settings = get_settings()
    st.set_page_config(
        page_title="KnowledgeDecay AI",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    render_ingestion_page(settings)


if __name__ == "__main__":
    main()
