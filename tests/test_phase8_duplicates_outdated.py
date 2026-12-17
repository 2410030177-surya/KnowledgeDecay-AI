"""Phase 8 tests for exact/semantic duplicate detection, outdated detection, and UI."""

import sqlite3
from pathlib import Path

import pytest

from config.settings import Settings
from src.analysis.duplicate_detector import (
    DuplicateDetector,
    extract_numeric_tokens,
    has_negation_mismatch,
)
from src.analysis.nli_classifier import LocalNLIClassifier, NLIModelError, NLIPrediction
from src.analysis.outdated_detector import (
    OutdatedDetector,
    compute_authority_rank,
)
from src.db.repository import DocumentRepository
from src.db.schema import get_connection
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
from src.ingestion.service import IngestionService
from src.ingestion.validators import DocumentMetadataInput


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        project_root=tmp_path,
        raw_data_dir=tmp_path / "raw",
        processed_data_dir=tmp_path / "processed",
        synthetic_corpus_dir=tmp_path / "synthetic_corpus",
        sqlite_db_path=tmp_path / "processed" / "test_phase8.db",
        faiss_index_path=tmp_path / "processed" / "test_phase8.faiss",
        **overrides,
    )


def _meta(
    doc_id: str,
    title: str,
    category: str = "Policy",
    version: str = "1.0",
    approval_status: str = "Approved",
    source_authority: str = "Corporate Policy Office",
    scope: str = "Global",
    start_date: str | None = None,
    end_date: str | None = None,
    superseded_doc_id: str | None = None,
) -> DocumentMetadataInput:
    return DocumentMetadataInput(
        doc_id=doc_id,
        title=title,
        category=category,
        version=version,
        approval_status=approval_status,
        source_authority=source_authority,
        applicable_scope=scope,
        effective_start_date=start_date,
        effective_end_date=end_date,
        superseded_doc_id=superseded_doc_id,
    )


@pytest.fixture(scope="module")
def shared_embedder() -> LocalEmbedder:
    embedder = LocalEmbedder(model_id="BAAI/bge-small-en-v1.5", device="cpu", batch_size=16)
    yield embedder
    embedder.unload()


@pytest.fixture(scope="module")
def shared_nli() -> LocalNLIClassifier:
    nli = LocalNLIClassifier(
        model_id="cross-encoder/nli-deberta-v3-small",
        device="cpu",
        batch_size=8,
    )
    yield nli
    nli.unload()


def test_helper_guards_and_authority_rules() -> None:
    """Verify numeric, negation, and non-version-based authority helpers."""
    assert extract_numeric_tokens("Refunds allowed within 30 days.") == {"30"}
    assert extract_numeric_tokens("Refunds allowed within thirty days.") == {"30"}
    assert extract_numeric_tokens("Refunds allowed within 7 days.") == {"7"}

    assert has_negation_mismatch(
        "Employees must encrypt USB drives before travel.",
        "Employees are not required to encrypt USB drives before travel.",
    ) is True

    # Version numbers alone must not make an equal-authority doc higher rank.
    t1, _ = compute_authority_rank(
        {"source_authority": "HR Department", "category": "Policy", "title": "Leave v1", "version": "1.0"}
    )
    t2, _ = compute_authority_rank(
        {"source_authority": "HR Department", "category": "Policy", "title": "Leave v2", "version": "9.0"}
    )
    assert t1 == t2

    # Official policy outranks a Support FAQ.
    t_pol, _ = compute_authority_rank(
        {"source_authority": "Corporate Policy Office", "category": "Policy", "title": "Refund Policy"}
    )
    t_faq, _ = compute_authority_rank(
        {"source_authority": "Customer Support", "category": "Other", "title": "Customer Refund FAQ"}
    )
    assert t_pol > t_faq


def test_mocked_empty_error_and_memory_unload(
    tmp_path: Path, shared_embedder: LocalEmbedder
) -> None:
    """Handle empty DB/index, NLI load errors, and model unload ordering safely."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    store = FaissVectorStore(settings, repo, shared_embedder)

    class _MockLLM:
        def __init__(self) -> None:
            self.unloaded = False

        def unload_model(self):
            self.unloaded = True
            return True, "ok"

    class _FailingNLI:
        def __init__(self) -> None:
            self.unloaded = False

        def predict_pairs(self, pairs):
            raise NLIModelError("simulated offline cache failure")

        def unload(self) -> None:
            self.unloaded = True

    llm = _MockLLM()
    nli_fail = _FailingNLI()
    dup = DuplicateDetector(settings, repo, store, nli_fail, llm_client=llm)
    out = OutdatedDetector(settings, repo, store, nli_fail, llm_client=llm)

    assert dup.scan_documents().status == "empty"
    assert out.scan_documents(reference_date="2025-06-01").status == "empty_index"
    assert llm.unloaded is True

    # Ingest two active conflicting docs and verify NLI failure returns status='error' cleanly.
    svc = IngestionService(settings, repo)
    svc.ingest_bytes(
        "p1.txt",
        b"1. Leave\nEmployees receive 15 days of paid annual leave per year.",
        _meta("D1", "Policy One", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "p2.txt",
        b"1. Leave\nEmployees receive 22 days of paid annual leave per year.",
        _meta("D2", "Policy Two", start_date="2025-01-01"),
    )
    store.index_pending_documents()

    err_out = out.scan_documents(reference_date="2025-06-01", min_similarity=0.50, unload_after_scan=True)
    assert err_out.status == "error"
    assert "simulated offline cache failure" in err_out.message
    assert nli_fail.unloaded is True
    assert shared_embedder.is_loaded is False

    # Bad reference date returns graceful error.
    bad_date = out.scan_documents(reference_date="not-a-date")
    assert bad_date.status == "error"


def test_live_exact_and_semantic_duplicate_detection(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Verify exact SHA-256 upload protection, exact repeats, paraphrases, and false-positive guards."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    # 1. Exact raw-byte upload protection must stay active.
    raw_payload = b"1. Security\nAll laptops must enable full-disk encryption at all times."
    r1 = svc.ingest_bytes("sec1.txt", raw_payload, _meta("DUP-RAW1", "Security Policy Orig"))
    r2 = svc.ingest_bytes("sec1_copy.txt", raw_payload, _meta("DUP-RAW2", "Security Policy Copy"))
    assert r1.status == "success"
    assert r2.status == "duplicate"
    assert r2.doc_id == "DUP-RAW1"

    # 2. Differently formatted identical normalized text (extra spaces/newlines -> passes raw SHA-256 check).
    svc.ingest_bytes(
        "sec1_spaced.txt",
        b"1. Security\n\nAll   laptops must enable   full-disk encryption at all times.  ",
        _meta("DUP-NORM", "Security Policy Reformatted"),
    )

    # 3. Cross-document identical passage + within-document repeated passage across pages.
    shared_para = (
        "Managers must review remote access privileges every quarter and revoke unused accounts."
    )
    multi_page_doc = (
        f"1. Access Governance\n{shared_para}\n\n"
        "Page one operational note regarding quarterly audits.\f"
        f"2. Access Audits\n{shared_para}\n\n"
        "Page two operational reminder for team leads."
    ).encode("utf-8")
    svc.ingest_bytes("access_within.txt", multi_page_doc, _meta("DUP-WITHIN", "Access Governance"))
    svc.ingest_bytes(
        "access_cross.txt",
        f"1. Audit Control\n{shared_para}\n\nDepartment heads sign off monthly.".encode("utf-8"),
        _meta("DUP-CROSS", "Audit Control Guide"),
    )

    # Verify honestly whether DocumentChunker collapsed the identical within-document chunk.
    within_chunks = repo.get_document_chunks("DUP-WITHIN")
    assert within_chunks == []  # Not chunked yet; check after indexing below.

    # 4. Semantic paraphrase with equivalent meaning (same scope).
    svc.ingest_bytes(
        "privacy_a.txt",
        b"1. Privacy\nAll employees must complete annual data privacy training every year.",
        _meta("DUP-PARA-A", "Privacy Guide A", scope="Global"),
    )
    svc.ingest_bytes(
        "privacy_b.txt",
        b"1. Training\nAll staff members must finish data privacy training annually.",
        _meta("DUP-PARA-B", "Privacy Guide B", scope="Global"),
    )

    # 5. Similar wording with different numbers (must NOT be classified as duplicate).
    svc.ingest_bytes(
        "leave_15.txt",
        b"1. Leave\nFull-time employees receive 15 days of paid annual leave per calendar year.",
        _meta("DUP-NUM-15", "Leave Policy 15", scope="Global"),
    )
    svc.ingest_bytes(
        "leave_22.txt",
        b"1. Leave\nFull-time employees receive 22 days of paid annual leave per calendar year.",
        _meta("DUP-NUM-22", "Leave Policy 22", scope="Global"),
    )

    # 6. Similar wording with opposite meanings (must NOT be classified as duplicate).
    svc.ingest_bytes(
        "usb_req.txt",
        b"1. USB\nAll engineers must encrypt USB drives when transferring project backups.",
        _meta("DUP-NEG-A", "USB Mandatory", scope="Engineering"),
    )
    svc.ingest_bytes(
        "usb_not.txt",
        b"1. USB\nEngineers are not required to encrypt USB drives when transferring project backups.",
        _meta("DUP-NEG-B", "USB Optional", scope="Engineering"),
    )

    # 7. Equivalent statements across DIFFERENT valid scopes (must be flagged for scope review, not confirmed duplicate).
    svc.ingest_bytes(
        "scope_in.txt",
        b"1. Backup\nDatabase snapshots must be encrypted and retained for 90 days.",
        _meta("DUP-SCOPE-IN", "India Backup Standard", scope="India"),
    )
    svc.ingest_bytes(
        "scope_us.txt",
        b"1. Backup\nDatabase snapshots must be encrypted and kept for 90 days.",
        _meta("DUP-SCOPE-US", "US Backup Standard", scope="US"),
    )

    # 8. Unrelated document.
    svc.ingest_bytes(
        "cafeteria.txt",
        b"1. Facilities\nThe office cafeteria serves hot lunch between noon and two in the afternoon.",
        _meta("DUP-UNREL", "Cafeteria Menu Schedule"),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"

    detector = DuplicateDetector(settings, repo, store, shared_nli)
    scan1 = detector.scan_documents(unload_after_scan=True)

    assert scan1.status == "success"
    assert scan1.upload_protection_active is True
    assert shared_nli.is_loaded is False

    # Exact normalized full-text duplicate detected cleanly.
    exact_docs = [f for f in scan1.findings if f["finding_type"] == "exact_document_duplicate"]
    assert any({f["doc_id_a"], f["doc_id_b"]} == {"DUP-RAW1", "DUP-NORM"} for f in exact_docs)

    # Cross-document exact passage duplicate detected cleanly.
    exact_passages = [f for f in scan1.findings if f["finding_type"] == "exact_passage_duplicate"]
    assert any({f["doc_id_a"], f["doc_id_b"]} == {"DUP-CROSS", "DUP-WITHIN"} for f in exact_passages)

    # Within-document repeat detected from preserved document_pages (with both page numbers).
    within_repeats = [f for f in scan1.findings if f["finding_type"] == "within_document_repeat"]
    assert any(
        f["doc_id_a"] == "DUP-WITHIN" and f["page_number_a"] == 1 and f["page_number_b"] == 2
        for f in within_repeats
    )

    # Semantic paraphrase detected cleanly.
    sem_dups = [f for f in scan1.findings if f["finding_type"] == "semantic_duplicate"]
    assert any({f["doc_id_a"], f["doc_id_b"]} == {"DUP-PARA-A", "DUP-PARA-B"} for f in sem_dups)

    # Similar wording with different numbers or opposite meanings must NOT become duplicate findings.
    all_dup_doc_pairs = [tuple(sorted((f["doc_id_a"], f["doc_id_b"]))) for f in scan1.findings]
    assert ("DUP-NUM-15", "DUP-NUM-22") not in all_dup_doc_pairs
    assert ("DUP-NEG-A", "DUP-NEG-B") not in all_dup_doc_pairs
    assert scan1.filtered_numeric_mismatch >= 1
    assert scan1.filtered_contradiction_or_negation >= 1

    # Different valid scopes must NOT be labeled confirmed semantic_duplicate.
    assert not any({f["doc_id_a"], f["doc_id_b"]} == {"DUP-SCOPE-IN", "DUP-SCOPE-US"} for f in sem_dups)
    uncertain_dups = [f for f in scan1.findings if f["finding_type"] == "uncertain_semantic_duplicate"]
    assert any(
        {f["doc_id_a"], f["doc_id_b"]} == {"DUP-SCOPE-IN", "DUP-SCOPE-US"}
        and f["review_status"] == "needs_review_scope"
        for f in uncertain_dups
    )

    # Unrelated doc produces zero findings.
    assert all("DUP-UNREL" not in pair for pair in all_dup_doc_pairs)

    # Repeated scan creates zero duplicate rows in SQLite.
    scan2 = detector.scan_documents(unload_after_scan=True)
    assert scan2.new_findings_stored == 0
    assert scan2.total_findings == scan1.total_findings

    # Changing duplicate semantic threshold clears stale semantic duplicates.
    strict_dup_scan = detector.scan_documents(semantic_threshold=0.99, unload_after_scan=True)
    assert all(f["finding_type"] != "semantic_duplicate" for f in strict_dup_scan.findings)

    # Deleting a document removes its duplicate findings via cascade cleanup.
    assert store.remove_document("DUP-CROSS") is True
    assert all(
        "DUP-CROSS" not in (f["doc_id_a"], f["doc_id_b"])
        for f in repo.list_duplicate_findings()
    )


def test_chunker_dedup_behavior_and_preserved_pages(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Confirm chunk dedup collapses identical doc chunks while document_pages preserves repeats."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    repeated_body = (
        "All contractors must complete security onboarding before accessing staging servers."
    )
    svc.ingest_bytes(
        "repeat_exact_pages.txt",
        f"{repeated_body}\f{repeated_body}".encode("utf-8"),
        _meta("DOC-CHUNKDEDUP", "Repeated Page Policy"),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"

    # DocumentChunker deduplicates identical chunks within a single document.
    chunks = repo.get_document_chunks("DOC-CHUNKDEDUP")
    assert len(chunks) == 1

    # DuplicateDetector uses preserved document_pages so both pages remain detectable.
    detector = DuplicateDetector(settings, repo, store, shared_nli)
    res = detector.scan_documents(unload_after_scan=True)
    assert any(
        f["finding_type"] == "within_document_repeat"
        and f["doc_id_a"] == "DOC-CHUNKDEDUP"
        and f["page_number_a"] == 1
        and f["page_number_b"] == 2
        for f in res.findings
    )


def test_live_outdated_detection_workflow_and_consistency(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Verify refund policy vs outdated FAQ, drafts, exceptions, dates, equal authority, and cleanup."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    # 1. Approved historical policy (30-day refunds, ended 2023-12-31) -> must remain preserved.
    svc.ingest_bytes(
        "refund_2022.txt",
        b"1. Refunds\nCustomers may return unopened retail items for a full refund within 30 days of purchase.",
        _meta(
            "DOC-HIST-30",
            "Retail Refund Policy 2022",
            category="Finance",
            version="1.0",
            approval_status="Approved",
            source_authority="Finance Department",
            scope="Standard Retail",
            start_date="2022-01-01",
            end_date="2023-12-31",
        ),
    )

    # 2. Approved replacement policy (7-day refunds, active 2025-01-01 onward, supersedes DOC-HIST-30).
    svc.ingest_bytes(
        "refund_2025.txt",
        b"1. Refunds\nCustomers may return unopened retail items for a full refund within 7 days of purchase.",
        _meta(
            "DOC-REPL-7",
            "Retail Refund Policy 2025",
            category="Policy",
            version="2.0",
            approval_status="Approved",
            source_authority="Corporate Policy Office",
            scope="Standard Retail",
            start_date="2025-01-01",
            superseded_doc_id="DOC-HIST-30",
        ),
    )

    # 3. Active FAQ still containing the outdated 30-day rule (lower authority, dated 2023-03-01).
    svc.ingest_bytes(
        "refund_faq.txt",
        b"1. Return FAQ\nCustomers are eligible for a full refund on retail purchases within 30 days of delivery.",
        _meta(
            "DOC-FAQ-OLD",
            "Customer Refund FAQ",
            category="Other",
            version="1.2",
            approval_status="Approved",
            source_authority="Customer Support FAQ",
            scope="Standard Retail",
            start_date="2023-03-01",
        ),
    )

    # 4. Unapproved Draft allowing 14-day refunds -> must NOT override Approved policies.
    svc.ingest_bytes(
        "refund_draft_14.txt",
        b"1. Refunds Draft\nCustomers may return unopened retail items for a full refund within 14 days of purchase.",
        _meta(
            "DOC-DRAFT-14",
            "Draft Refund Proposal",
            category="Policy",
            version="3.0-draft",
            approval_status="Draft",
            source_authority="Corporate Policy Office",
            scope="Standard Retail",
            start_date="2025-05-01",
        ),
    )

    # 5. Valid 30-day exception for a different product category -> must NOT be marked outdated.
    svc.ingest_bytes(
        "refund_enterprise.txt",
        b"1. Enterprise Refunds\nEnterprise hardware orders may be returned for a full refund within 30 days of purchase.",
        _meta(
            "DOC-EXCEP-ENT",
            "Enterprise Hardware Refund Policy",
            category="Policy",
            version="1.0",
            approval_status="Approved",
            source_authority="Corporate Policy Office",
            scope="Enterprise Hardware",
            start_date="2025-01-01",
        ),
    )

    # 6. Future-effective policy (effective 2026-01-01) -> must NOT override prematurely on 2025-06-01.
    svc.ingest_bytes(
        "refund_2026.txt",
        b"1. Refunds 2026\nCustomers may return unopened retail items for a full refund within 3 days of purchase.",
        _meta(
            "DOC-FUTURE-3",
            "Retail Refund Policy 2026",
            category="Policy",
            version="3.0",
            approval_status="Approved",
            source_authority="Executive Board",
            scope="Standard Retail",
            start_date="2026-01-01",
        ),
    )

    # 7. Active document with missing effective dates conflicting with active policy -> uncertain review.
    svc.ingest_bytes(
        "refund_nodate.txt",
        b"1. Checkout Notice\nRetail customers have 45 days from purchase to return unopened products for a refund.",
        _meta(
            "DOC-NODATE",
            "Undated Checkout Return Guide",
            category="Other",
            version="1.0",
            approval_status="Approved",
            source_authority="Store Operations",
            scope="Standard Retail",
            start_date=None,
        ),
    )

    # 8 & 9. Equal-authority conflicting policies (version 2.0 must NOT auto-win over 1.0).
    svc.ingest_bytes(
        "remote_v1.txt",
        b"1. Remote Stipend\nRemote employees receive 500 USD per year for home office equipment.",
        _meta(
            "DOC-EQ-1",
            "HR Remote Stipend Standard A",
            category="Policy",
            version="1.0",
            approval_status="Approved",
            source_authority="HR Department",
            scope="Global Remote",
            start_date="2024-01-01",
        ),
    )
    svc.ingest_bytes(
        "remote_v2.txt",
        b"1. Remote Stipend\nRemote employees receive 900 USD per year for home office equipment.",
        _meta(
            "DOC-EQ-2",
            "HR Remote Stipend Standard B",
            category="Policy",
            version="2.0",
            approval_status="Approved",
            source_authority="HR Department",
            scope="Global Remote",
            start_date="2025-01-01",
        ),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"

    detector = OutdatedDetector(settings, repo, store, shared_nli)
    scan_2025 = detector.scan_documents(reference_date="2025-06-01", unload_after_scan=True)

    assert scan_2025.status == "success"
    assert scan_2025.reference_date == "2025-06-01"
    assert shared_nli.is_loaded is False

    # Historical, draft, future, and different-scope policies must be skipped/preserved, not marked outdated.
    assert scan_2025.skipped_historical >= 1
    assert scan_2025.skipped_unapproved_drafts >= 1
    assert scan_2025.skipped_future_effective >= 1
    assert scan_2025.skipped_scope_exceptions >= 1

    outdated_docs_flagged = {
        f["outdated_doc_id"]
        for f in scan_2025.findings
        if f["finding_type"] == "outdated_information"
    }
    assert "DOC-FAQ-OLD" in outdated_docs_flagged
    assert "DOC-HIST-30" not in outdated_docs_flagged
    assert "DOC-EXCEP-ENT" not in outdated_docs_flagged
    assert "DOC-REPL-7" not in outdated_docs_flagged  # Draft 14-day & Future 3-day must NOT override!
    assert all(
        f["authoritative_doc_id"] != "DOC-DRAFT-14" and f["authoritative_doc_id"] != "DOC-FUTURE-3"
        for f in scan_2025.findings
    )

    # Missing effective date case flagged as uncertain review.
    assert any(
        {f["outdated_doc_id"], f["authoritative_doc_id"]} & {"DOC-NODATE"} == {"DOC-NODATE"}
        and f["finding_type"] == "uncertain_missing_metadata"
        and f["review_status"] == "needs_review_uncertain"
        for f in scan_2025.findings
    )

    # Equal-authority conflicting policies remain unresolved rather than letting v2.0 auto-win.
    assert any(
        {f["outdated_doc_id"], f["authoritative_doc_id"]} == {"DOC-EQ-1", "DOC-EQ-2"}
        and f["finding_type"] == "unresolved_equal_authority"
        and f["review_status"] == "needs_review_equal_authority"
        for f in scan_2025.findings
    )

    # Repeated scan with same reference date produces zero duplicate findings.
    scan_repeat = detector.scan_documents(reference_date="2025-06-01", unload_after_scan=True)
    assert scan_repeat.new_findings_stored == 0
    assert scan_repeat.total_findings == scan_2025.total_findings

    # Advancing reference_date to 2026-02-01 makes DOC-FUTURE-3 (Executive Board) active!
    scan_2026 = detector.scan_documents(reference_date="2026-02-01", unload_after_scan=True)
    assert scan_2026.reference_date == "2026-02-01"
    assert any(
        f["outdated_doc_id"] == "DOC-REPL-7"
        and f["authoritative_doc_id"] == "DOC-FUTURE-3"
        and f["finding_type"] == "outdated_information"
        for f in scan_2026.findings
    )

    # Original uploaded text remains untouched.
    assert "30 days" in repo.get_document("DOC-HIST-30")["full_text"]
    assert "30 days" in repo.get_document("DOC-FAQ-OLD")["full_text"]

    # Updating metadata clears stale findings referencing that document.
    repo.update_document_metadata("DOC-FAQ-OLD", applicable_scope="Archive Only")
    assert all(
        "DOC-FAQ-OLD" not in (f["outdated_doc_id"], f["authoritative_doc_id"])
        for f in repo.list_outdated_findings()
    )

    # Reindexing a changed document clears stale findings referencing old chunks.
    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            "UPDATE document_pages SET page_text = ? WHERE doc_id = ? AND page_number = 1",
            ("1. Remote Stipend\nRemote employees receive 900 USD per year for home office equipment.", "DOC-EQ-1"),
        )
    assert store.reindex_document("DOC-EQ-1").status == "success"
    assert all(
        "DOC-EQ-1" not in (f["outdated_doc_id"], f["authoritative_doc_id"])
        for f in repo.list_outdated_findings()
    )

    # Deleting a document cascades cleanly and leaves no stale findings.
    assert store.remove_document("DOC-FUTURE-3") is True
    assert all(
        "DOC-FUTURE-3" not in (f["outdated_doc_id"], f["authoritative_doc_id"])
        for f in repo.list_outdated_findings()
    )


def test_streamlit_duplicate_outdated_tab_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the 7-tab Streamlit UI renders Duplicate & Outdated Information cleanly."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "processed" / "ui_phase8.db"
    raw_dir = tmp_path / "raw"
    faiss_path = tmp_path / "processed" / "ui_phase8.faiss"
    DocumentRepository(db_path)

    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(raw_dir))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path)).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Duplicate & Outdated Detection").run()
    assert not app.exception
    assert any("Duplicate & Outdated Information Detection" in h.value for h in app.subheader)


def test_sqlite_connection_transaction_rollback_and_cleanup(tmp_path: Path) -> None:
    """Verify @contextmanager get_connection commits, rolls back errors, and closes handles."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)

    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            "INSERT INTO scan_state (state_key, state_value, updated_at) VALUES (?, ?, ?)",
            ("k_commit", "committed", "2026-12-14T00:00:00Z"),
        )
    # Connection must be closed after exiting context manager.
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")

    with pytest.raises(RuntimeError, match="force rollback"):
        with get_connection(settings.sqlite_db_path) as err_conn:
            err_conn.execute(
                "INSERT INTO scan_state (state_key, state_value, updated_at) VALUES (?, ?, ?)",
                ("k_rollback", "should_not_persist", "2026-12-14T00:00:00Z"),
            )
            raise RuntimeError("force rollback")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        err_conn.execute("SELECT 1")

    assert repo.get_scan_state("k_commit") == "committed"
    assert repo.get_scan_state("k_rollback") is None


def test_preserved_phase8_limitation_evaluation_cases(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Preserve real BGE false-negative (0.85) and NLI borderline false-positive cases for Phase 14."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    # Case 1: Heavy paraphrase false negative below 0.85 cosine similarity threshold.
    svc.ingest_bytes(
        "eval_fn_a.txt",
        b"1. Reporting\nWorkers need to send security incident notifications right away.",
        _meta("EVAL-FN-A", "Incident Reporting A", scope="Global", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "eval_fn_b.txt",
        b"1. Escalation\nEmployees must report suspected cyber breaches immediately to IT.",
        _meta("EVAL-FN-B", "Incident Reporting B", scope="Global", start_date="2025-01-01"),
    )

    # Case 2: Unrelated active policy pair at borderline cosine similarity (~0.6218) triggering DeBERTa FP.
    svc.ingest_bytes(
        "eval_fp_privacy.txt",
        b"1. Training\nAll staff members must finish data privacy training annually.",
        _meta("EVAL-FP-PRIV", "Privacy Training Guide", scope="Global", start_date="2025-01-01"),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"

    dup_detector = DuplicateDetector(settings, repo, store, shared_nli)
    dup_res = dup_detector.scan_documents(unload_after_scan=True)
    # Preserved false negative: cosine similarity (~0.8243) stays below default 0.85 threshold.
    assert not any(
        {f["doc_id_a"], f["doc_id_b"]} == {"EVAL-FN-A", "EVAL-FN-B"}
        and f["finding_type"] == "semantic_duplicate"
        for f in dup_res.findings
    )

    out_detector = OutdatedDetector(settings, repo, store, shared_nli)
    out_res = out_detector.scan_documents(reference_date="2025-06-01", unload_after_scan=True)
    # Preserved NLI borderline false positive on unrelated topics (~0.62 cosine -> contradiction).
    assert any(
        {f["outdated_doc_id"], f["authoritative_doc_id"]} == {"EVAL-FN-A", "EVAL-FP-PRIV"}
        for f in out_res.findings
    )
    assert shared_nli.is_loaded is False
    assert shared_embedder.is_loaded is False
