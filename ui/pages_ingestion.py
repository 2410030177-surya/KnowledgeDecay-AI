"""Basic Streamlit interface for Phase 3 document upload and SQLite viewer."""

from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import Settings
from src.db.repository import DocumentRepository
from src.ingestion.service import IngestionService
from src.ingestion.validators import (
    ALLOWED_APPROVAL_STATUSES,
    ALLOWED_CATEGORIES,
    DocumentMetadataInput,
)
from ui.pages_contradictions import render_contradictions_tab
from ui.pages_corrections import render_corrections_tab
from ui.pages_dashboard import render_dashboard_page
from ui.pages_duplicates_outdated import render_duplicates_outdated_tab
from ui.pages_knowledge_graph import render_knowledge_graph_tab
from ui.pages_llm import render_llm_test_tab
from ui.pages_rag import render_rag_tab
from ui.pages_search import render_search_tab
from ui.pages_temporal_rag import render_temporal_rag_tab
from ui.theme import NAV_PAGES, inject_enterprise_styles, render_app_header


def _render_upload_tab(
    settings: Settings, service: IngestionService, repository: DocumentRepository
) -> None:
    """Render the multi-file upload and metadata entry form."""
    st.subheader("Upload PDF or TXT Documents")
    st.caption(
        f"Files are validated locally (max {settings.max_upload_size_mb} MB per file), "
        "stored safely on the C drive without overwriting, checked for SHA-256 duplicates, "
        "and persisted in SQLite."
    )

    uploaded_files = st.file_uploader(
        "Select one or more PDF or TXT documents",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    existing_docs = repository.list_documents()
    supersede_options = ["None"] + [
        f"{doc['doc_id']} — {doc['title']} (v{doc['version']})" for doc in existing_docs
    ]

    with st.form("document_upload_form", clear_on_submit=False):
        col1, col2 = st.columns(2)

        with col1:
            custom_title = st.text_input(
                "Document Title (optional for batch uploads)",
                placeholder="Leave blank to use each file's name as title",
                help="For multiple files, leaving this blank uses each filename stem as its title.",
            )
            category = st.selectbox("Document Category", ALLOWED_CATEGORIES)
            version = st.text_input("Version", value="1.0")
            approval_status = st.selectbox("Approval Status", ALLOWED_APPROVAL_STATUSES)

        with col2:
            source_authority = st.text_input(
                "Source Authority",
                value="HR Department",
                placeholder="e.g., Executive Board, HR Department, IT Security",
            )
            applicable_scope = st.text_input(
                "Applicable Scope",
                value="Global",
                placeholder="e.g., Global, India Office, Engineering",
            )
            superseded_choice = st.selectbox("Superseded Document (optional)", supersede_options)

            # Use explicit opt-in checkboxes so missing dates remain None instead of today's date.
            has_start = st.checkbox("Specify Effective Start Date")
            effective_start = st.date_input("Effective Start Date", disabled=not has_start)
            has_end = st.checkbox("Specify Effective End Date")
            effective_end = st.date_input("Effective End Date", disabled=not has_end)

        submitted = st.form_submit_button("Ingest Uploaded Documents", type="primary")

    if submitted:
        if not uploaded_files:
            st.warning("Please select at least one PDF or TXT file before submitting.")
            return

        superseded_doc_id = (
            superseded_choice.split(" — ", 1)[0] if superseded_choice != "None" else None
        )
        start_str = effective_start.isoformat() if has_start else None
        end_str = effective_end.isoformat() if has_end else None

        for idx, uploaded in enumerate(uploaded_files):
            file_bytes = uploaded.getvalue()
            if custom_title.strip():
                title = (
                    custom_title.strip()
                    if len(uploaded_files) == 1
                    else f"{custom_title.strip()} ({Path(uploaded.name).stem})"
                )
            else:
                title = Path(uploaded.name).stem or uploaded.name

            metadata = DocumentMetadataInput(
                title=title,
                category=category,
                version=version,
                approval_status=approval_status,
                source_authority=source_authority,
                applicable_scope=applicable_scope,
                effective_start_date=start_str,
                effective_end_date=end_str,
                superseded_doc_id=superseded_doc_id if idx == 0 or len(uploaded_files) == 1 else None,
            )

            result = service.ingest_bytes(
                original_filename=uploaded.name,
                file_bytes=file_bytes,
                metadata=metadata,
            )

            if result.status == "success":
                st.success(result.message)
            elif result.status == "duplicate":
                st.warning(result.message)
            else:
                st.error(f"{uploaded.name}: {result.message}")


def _render_library_tab(repository: DocumentRepository) -> None:
    """Render the uploaded documents list and page-by-page extracted text preview."""
    st.subheader("Stored Documents & Extracted Text Preview")

    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        cat_filter = st.selectbox("Filter by Category", ["All"] + list(ALLOWED_CATEGORIES))
    with filter_col2:
        status_filter = st.selectbox(
            "Filter by Approval Status", ["All"] + list(ALLOWED_APPROVAL_STATUSES)
        )

    docs = repository.list_documents(
        category=None if cat_filter == "All" else cat_filter,
        approval_status=None if status_filter == "All" else status_filter,
    )

    if not docs:
        st.info("No documents match the current selection. Upload a PDF or TXT file to begin.")
        return

    summary_rows = [
        {
            "Doc ID": d["doc_id"],
            "Title": d["title"],
            "File": d["original_filename"],
            "Category": d["category"],
            "Version": d["version"],
            "Status": d["approval_status"],
            "Start Date": d["effective_start_date"] or "—",
            "End Date": d["effective_end_date"] or "—",
            "Authority": d["source_authority"],
            "Scope": d["applicable_scope"],
            "Supersedes": d["superseded_doc_id"] or "—",
            "Pages": d["page_count"],
            "SHA-256 (prefix)": d["sha256_hash"][:12],
        }
        for d in docs
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    doc_labels = {f"{d['doc_id']} — {d['title']} (v{d['version']})": d["doc_id"] for d in docs}
    selected_label = st.selectbox("Select a document to preview", list(doc_labels.keys()))
    selected_id = doc_labels[selected_label]

    doc_detail = repository.get_document(selected_id)
    pages = repository.get_document_pages(selected_id)

    if doc_detail is None:
        st.error("Selected document could not be loaded from SQLite.")
        return

    with st.expander("Document Metadata", expanded=True):
        st.json(
            {
                "doc_id": doc_detail["doc_id"],
                "title": doc_detail["title"],
                "original_filename": doc_detail["original_filename"],
                "stored_path": doc_detail["stored_path"],
                "file_type": doc_detail["file_type"],
                "file_size_bytes": doc_detail["file_size_bytes"],
                "category": doc_detail["category"],
                "version": doc_detail["version"],
                "effective_start_date": doc_detail["effective_start_date"],
                "effective_end_date": doc_detail["effective_end_date"],
                "approval_status": doc_detail["approval_status"],
                "source_authority": doc_detail["source_authority"],
                "applicable_scope": doc_detail["applicable_scope"],
                "superseded_doc_id": doc_detail["superseded_doc_id"],
                "upload_timestamp": doc_detail["upload_timestamp"],
                "sha256_hash": doc_detail["sha256_hash"],
                "page_count": doc_detail["page_count"],
            }
        )

    st.markdown("#### Extracted Text by Page")
    if not pages:
        st.warning("No extracted pages found for this document.")
        return

    page_numbers = [p["page_number"] for p in pages]
    chosen_page_num = (
        st.selectbox("Page Number", page_numbers) if len(page_numbers) > 1 else page_numbers[0]
    )
    chosen_page = next(p for p in pages if p["page_number"] == chosen_page_num)

    if chosen_page["section_heading"]:
        st.caption(f"Detected Section Heading: **{chosen_page['section_heading']}**")
    st.text_area(
        f"Page {chosen_page['page_number']} Text ({chosen_page['char_count']} characters)",
        value=chosen_page["page_text"],
        height=300,
        disabled=True,
    )


def render_ingestion_page(settings: Settings) -> None:
    """Initialize SQLite repository and render sidebar navigation across all KnowledgeDecay AI pages."""
    repository = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings=settings, repository=repository)

    inject_enterprise_styles()
    st.sidebar.markdown("### KnowledgeDecay AI")
    st.sidebar.caption("Local C-Drive Workspace | Privacy-First Mode")

    if "kd_nav_page" not in st.session_state or st.session_state["kd_nav_page"] not in NAV_PAGES:
        st.session_state["kd_nav_page"] = NAV_PAGES[0]

    selected_page = st.sidebar.radio(
        "Workspace Sections",
        NAV_PAGES,
        key="kd_nav_page",
    )
    render_app_header(selected_page)

    if selected_page == "Knowledge Health Dashboard":
        render_dashboard_page(settings=settings, repository=repository)
    elif selected_page == "Document Management":
        tab_upload, tab_library = st.tabs(["Upload Documents", "Document Library & Preview"])
        with tab_upload:
            _render_upload_tab(settings=settings, service=service, repository=repository)
        with tab_library:
            _render_library_tab(repository=repository)
    elif selected_page == "Semantic Search":
        render_search_tab(settings=settings, repository=repository)
    elif selected_page == "Basic RAG":
        render_rag_tab(settings=settings, repository=repository)
    elif selected_page == "Advanced Temporal RAG":
        render_temporal_rag_tab(settings=settings, repository=repository)
    elif selected_page == "Contradiction Detection":
        render_contradictions_tab(settings=settings, repository=repository)
    elif selected_page == "Duplicate & Outdated Detection":
        render_duplicates_outdated_tab(settings=settings, repository=repository)
    elif selected_page == "Knowledge Graph & Change Impact":
        render_knowledge_graph_tab(settings=settings, repository=repository)
    elif selected_page == "AI Corrections & Human Review":
        render_corrections_tab(settings=settings, repository=repository)
    elif selected_page == "Local AI & System Status":
        render_llm_test_tab(settings=settings)
