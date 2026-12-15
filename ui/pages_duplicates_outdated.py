"""Simple Streamlit tab for Phase 8 duplicate and outdated information detection."""

from datetime import date

import streamlit as st

from config.settings import Settings
from src.analysis.duplicate_detector import DuplicateDetector
from src.analysis.outdated_detector import OutdatedDetector
from src.db.repository import DocumentRepository
from src.embeddings.vector_store import FaissVectorStore
from src.rag.llm_client import LocalLLMClient
from ui.pages_contradictions import _get_lazy_nli
from ui.pages_search import _get_lazy_embedder


def render_duplicates_outdated_tab(
    settings: Settings,
    repository: DocumentRepository,
) -> None:
    """Render duplicate and outdated information detection controls and findings."""
    st.subheader("Duplicate & Outdated Information Detection")
    st.info(
        "Uncertain findings, equal-authority conflicts, and potential outdated claims require "
        "human review. Identical raw files are already rejected at upload via SHA-256 hashing, "
        "and DocumentChunker deduplicates identical chunks within a document (within-document "
        "repeats are checked from preserved document_pages)."
    )

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    with col_cfg1:
        dup_sem_thresh = st.slider(
            "Duplicate Semantic Threshold",
            min_value=0.65,
            max_value=0.98,
            value=settings.duplicate_semantic_threshold,
            step=0.05,
        )
    with col_cfg2:
        out_sim_thresh = st.slider(
            "Outdated Candidate Similarity",
            min_value=0.45,
            max_value=0.90,
            value=settings.outdated_candidate_min_similarity,
            step=0.05,
        )
    with col_cfg3:
        out_contra_thresh = st.slider(
            "Outdated NLI Contradiction Threshold",
            min_value=0.45,
            max_value=0.95,
            value=settings.outdated_nli_contradiction_threshold,
            step=0.05,
        )
    with col_cfg4:
        reference_date = st.date_input("Reference Date", value=date.today())
        rescan_all = st.checkbox("Force full rescan", value=False, key="phase8_force_rescan")

    if st.button("Scan Documents", type="primary", key="phase8_scan_btn"):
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

        dup_detector = DuplicateDetector(
            settings=settings,
            repository=repository,
            vector_store=vector_store,
            nli_classifier=nli_classifier,
            llm_client=llm_client,
        )
        out_detector = OutdatedDetector(
            settings=settings,
            repository=repository,
            vector_store=vector_store,
            nli_classifier=nli_classifier,
            llm_client=llm_client,
        )

        with st.spinner("Scanning for exact/semantic duplicates and outdated claims on CPU..."):
            dup_res = dup_detector.scan_documents(
                semantic_threshold=dup_sem_thresh,
                rescan_all=rescan_all,
                unload_after_scan=False,
            )
            out_res = out_detector.scan_documents(
                reference_date=reference_date,
                min_similarity=out_sim_thresh,
                contradiction_threshold=out_contra_thresh,
                rescan_all=rescan_all,
                unload_after_scan=True,
            )

        st.session_state["last_duplicate_scan"] = dup_res
        st.session_state["last_outdated_scan"] = out_res

        if dup_res.status == "error":
            st.error(f"Duplicate scan error: {dup_res.message}")
        elif out_res.status == "error":
            st.error(f"Outdated scan error: {out_res.message}")
        elif out_res.status == "empty_index":
            st.warning(f"{dup_res.message} | {out_res.message}")
        else:
            st.success(f"{dup_res.message} | {out_res.message}")

    last_dup = st.session_state.get("last_duplicate_scan")
    last_out = st.session_state.get("last_outdated_scan")
    stored_dups = repository.list_duplicate_findings()
    stored_outdated = repository.list_outdated_findings()
    total_docs = len(repository.list_documents())

    total_time = (
        (last_dup.elapsed_seconds if last_dup else 0.0)
        + (last_out.elapsed_seconds if last_out else 0.0)
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents Scanned", last_dup.documents_scanned if last_dup else total_docs)
    m2.metric("Duplicate Findings", len(stored_dups))
    m3.metric("Outdated / Review Findings", len(stored_outdated))
    m4.metric("Processing Time", f"{total_time:.2f} s" if (last_dup or last_out) else "—")

    if last_out is not None:
        st.caption(
            f"Reference Date: {last_out.reference_date} | Preserved/Filtered before flagging — "
            f"Historical: {last_out.skipped_historical}, Drafts: {last_out.skipped_unapproved_drafts}, "
            f"Future-Effective: {last_out.skipped_future_effective}, "
            f"Different Scopes: {last_out.skipped_scope_exceptions}"
        )

    st.markdown("#### Duplicate Information Findings")
    if not stored_dups:
        st.caption("No exact or semantic duplicate findings stored yet.")
    else:
        for item in stored_dups:
            label = (
                f"[{item['finding_type'].upper()}] {item['doc_title_a']} vs {item['doc_title_b']} "
                f"| Similarity: {item['similarity_score']:.3f} | Status: {item['review_status']}"
            )
            with st.expander(label, expanded=item["finding_type"] != "uncertain_semantic_duplicate"):
                st.caption(
                    f"Finding ID: `{item['finding_id']}` | Metadata: {item['metadata_summary']}"
                )
                st.info(item["detection_reason"])
                left_col, right_col = st.columns(2)
                with left_col:
                    sec_a = f" | Section: {item['section_a']}" if item["section_a"] else ""
                    chunk_a = f" | Chunk: `{item['chunk_id_a']}`" if item["chunk_id_a"] else ""
                    st.markdown(f"**Source A: {item['doc_title_a']}** (`{item['doc_id_a']}`)")
                    st.caption(f"Page {item['page_number_a']}{sec_a}{chunk_a}")
                    st.write(item["passage_a"])
                with right_col:
                    sec_b = f" | Section: {item['section_b']}" if item["section_b"] else ""
                    chunk_b = f" | Chunk: `{item['chunk_id_b']}`" if item["chunk_id_b"] else ""
                    st.markdown(f"**Source B: {item['doc_title_b']}** (`{item['doc_id_b']}`)")
                    st.caption(f"Page {item['page_number_b']}{sec_b}{chunk_b}")
                    st.write(item["passage_b"])

    st.markdown("#### Outdated Information & Authority Review Findings")
    if not stored_outdated:
        st.caption("No outdated information or unresolved policy findings stored yet.")
    else:
        for item in stored_outdated:
            contra_str = (
                f"{item['contradiction_prob']:.3f}"
                if item["contradiction_prob"] is not None
                else "n/a"
            )
            label = (
                f"[{item['finding_type'].upper()}] {item['outdated_doc_title']} -> "
                f"{item['authoritative_doc_title']} | P(contradiction)={contra_str} | "
                f"Status: {item['review_status']}"
            )
            with st.expander(label, expanded=item["finding_type"] == "outdated_information"):
                st.caption(
                    f"Finding ID: `{item['finding_id']}` | Ref Date: `{item['reference_date']}` | "
                    f"Similarity: {item['similarity_score']:.3f} | {item['metadata_summary']}"
                )
                st.info(item["detection_reason"])
                left_col, right_col = st.columns(2)
                with left_col:
                    sec_o = (
                        f" | Section: {item['outdated_section']}"
                        if item["outdated_section"]
                        else ""
                    )
                    chunk_o = (
                        f" | Chunk: `{item['outdated_chunk_id']}`"
                        if item["outdated_chunk_id"]
                        else ""
                    )
                    st.markdown(
                        f"**Flagged Passage: {item['outdated_doc_title']}** (`{item['outdated_doc_id']}`)"
                    )
                    st.caption(f"Page {item['outdated_page_number']}{sec_o}{chunk_o}")
                    st.write(item["outdated_passage"])
                with right_col:
                    sec_a = (
                        f" | Section: {item['authoritative_section']}"
                        if item["authoritative_section"]
                        else ""
                    )
                    chunk_a = (
                        f" | Chunk: `{item['authoritative_chunk_id']}`"
                        if item["authoritative_chunk_id"]
                        else ""
                    )
                    st.markdown(
                        f"**Compared / Authoritative Source: {item['authoritative_doc_title']}** "
                        f"(`{item['authoritative_doc_id']}`)"
                    )
                    st.caption(f"Page {item['authoritative_page_number']}{sec_a}{chunk_a}")
                    st.write(item["authoritative_passage"])
