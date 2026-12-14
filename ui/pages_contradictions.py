"""Simple Streamlit tab for Phase 7 NLI-based contradiction detection."""

import streamlit as st

from config.settings import Settings
from src.analysis.contradiction_detector import ContradictionDetector
from src.analysis.nli_classifier import LocalNLIClassifier
from src.db.repository import DocumentRepository
from src.embeddings.vector_store import FaissVectorStore
from src.rag.llm_client import LocalLLMClient
from ui.pages_search import _get_lazy_embedder


@st.cache_resource
def _get_lazy_nli(model_id: str, device: str, batch_size: int) -> LocalNLIClassifier:
    """Create one shared lazy-loaded LocalNLIClassifier instance."""
    return LocalNLIClassifier(model_id=model_id, device=device, batch_size=batch_size)


def render_contradictions_tab(settings: Settings, repository: DocumentRepository) -> None:
    """Render the NLI contradiction scan controls and side-by-side findings."""
    st.subheader("Contradiction Detection (NLI — Potential Conflicts)")
    st.info(
        "Potential Contradictions Requiring Human Review — Uses FAISS semantic candidates and "
        "CPU DeBERTa NLI to surface possible textual conflicts. Model probabilities do not "
        "guarantee factual correctness, and scope/date differences are flagged separately."
    )

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        min_sim = st.slider(
            "Candidate Similarity Threshold",
            min_value=0.40,
            max_value=0.95,
            value=settings.nli_candidate_min_similarity,
            step=0.05,
        )
    with col_cfg2:
        contra_thresh = st.slider(
            "Contradiction Probability Threshold",
            min_value=0.45,
            max_value=0.99,
            value=settings.nli_contradiction_threshold,
            step=0.05,
        )
    with col_cfg3:
        rescan_all = st.checkbox(
            "Force full rescan",
            value=False,
            help="Re-evaluate all document pairs with the selected thresholds.",
        )

    if st.button("Scan Documents", type="primary"):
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
        detector = ContradictionDetector(
            settings=settings,
            repository=repository,
            vector_store=vector_store,
            nli_classifier=nli_classifier,
            llm_client=llm_client,
        )

        with st.spinner("Selecting cross-document candidates and running CPU NLI..."):
            scan_res = detector.scan_documents(
                min_similarity=min_sim,
                contradiction_threshold=contra_thresh,
                rescan_all=rescan_all,
                unload_after_scan=True,
            )

        st.session_state["last_contradiction_scan"] = scan_res

        if scan_res.status == "error":
            st.error(scan_res.message)
        elif scan_res.status == "empty_index":
            st.warning(scan_res.message)
        elif scan_res.status == "up_to_date":
            st.info(scan_res.message)
        else:
            st.success(scan_res.message)

    last_scan = st.session_state.get("last_contradiction_scan")
    stored_findings = repository.list_contradiction_findings()
    stats = repository.get_indexing_stats()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Documents Scanned",
        last_scan.documents_scanned if last_scan else stats["indexed_documents"],
    )
    m2.metric(
        "Candidate Pairs Analyzed",
        last_scan.candidate_pairs_analyzed if last_scan else 0,
    )
    m3.metric("Potential Findings Stored", len(stored_findings))
    m4.metric(
        "Processing Time",
        f"{last_scan.elapsed_seconds:.2f} s" if last_scan else "—",
    )

    if not stored_findings:
        st.caption("No potential contradiction findings stored yet.")
        return

    st.markdown("#### Potential Contradiction Findings (Requires Human Review)")
    for item in stored_findings:
        header = (
            f"[{item['conflict_category'].upper()}] {item['doc_title_a']} vs {item['doc_title_b']} "
            f"| NLI: {item['nli_label']} (P(contradiction)={item['contradiction_prob']:.3f}, "
            f"Cosine={item['similarity_score']:.3f})"
        )
        with st.expander(header, expanded=item["conflict_category"] == "potential_contradiction"):
            st.caption(
                f"Finding ID: `{item['finding_id']}` | Status: `{item['review_status']}` | "
                f"Probabilities — Contradiction: {item['contradiction_prob']:.3f}, "
                f"Entailment: {item['entailment_prob']:.3f}, Neutral: {item['neutral_prob']:.3f}"
            )
            st.info(item["review_reason"])

            left_col, right_col = st.columns(2)
            with left_col:
                sec_a = f" | Section: {item['section_a']}" if item["section_a"] else ""
                st.markdown(f"**Source A: {item['doc_title_a']}** (`{item['doc_id_a']}`)")
                st.caption(
                    f"Page {item['page_number_a']}{sec_a} | Chunk: `{item['chunk_id_a']}` | "
                    f"v{item['version_a']} | {item['status_a']} | Scope: {item['scope_a']}"
                )
                st.write(item["passage_a"])

            with right_col:
                sec_b = f" | Section: {item['section_b']}" if item["section_b"] else ""
                st.markdown(f"**Source B: {item['doc_title_b']}** (`{item['doc_id_b']}`)")
                st.caption(
                    f"Page {item['page_number_b']}{sec_b} | Chunk: `{item['chunk_id_b']}` | "
                    f"v{item['version_b']} | {item['status_b']} | Scope: {item['scope_b']}"
                )
                st.write(item["passage_b"])
