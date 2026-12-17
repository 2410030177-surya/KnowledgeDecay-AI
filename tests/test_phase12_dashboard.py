"""Phase 12 tests for Knowledge Health Dashboard metrics, scoring, filters, exports, and navigation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from config.settings import Settings
from src.analysis.contradiction_detector import ContradictionDetector
from src.analysis.duplicate_detector import DuplicateDetector
from src.analysis.health_dashboard import (
    DashboardFilters,
    build_health_report_csv,
    build_health_report_markdown,
    compute_knowledge_health,
)
from src.analysis.nli_classifier import LocalNLIClassifier
from src.analysis.outdated_detector import OutdatedDetector
from src.db.repository import (
    CorrectionSuggestionRecord,
    DocumentRepository,
)
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
from src.ingestion.service import IngestionService
from src.ingestion.validators import DocumentMetadataInput
from ui.theme import NAV_PAGES


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "project_root": tmp_path,
        "raw_data_dir": tmp_path / "raw",
        "processed_data_dir": tmp_path / "processed",
        "synthetic_corpus_dir": tmp_path / "synthetic_corpus",
        "sqlite_db_path": tmp_path / "processed" / "test_phase12.db",
        "faiss_index_path": tmp_path / "processed" / "test_phase12.faiss",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _meta(
    doc_id: str,
    title: str,
    category: str = "Policy",
    version: str = "1.0",
    approval_status: str = "Approved",
    source_authority: str = "Corporate Policy Office",
    scope: str = "Standard Retail",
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


def test_empty_and_unassessed_dashboard_never_fabricates_perfect_score(tmp_path: Path) -> None:
    """Verify empty DB and unassessed uploaded docs display 'Not assessed', zero fake trend points, and zero model loads."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)

    with patch.object(LocalEmbedder, "_ensure_loaded", side_effect=AssertionError("Must not load embedder!")), patch.object(
        LocalNLIClassifier, "_ensure_loaded", side_effect=AssertionError("Must not load NLI!")
    ):
        empty_report = compute_knowledge_health(
            repo, settings, DashboardFilters(reference_date="2026-02-15")
        )
        assert empty_report.kb_total_documents == 0
        assert empty_report.health_score is None
        assert empty_report.health_status_label == "Not assessed"
        assert empty_report.scan_coverage_pct == 0.0
        assert empty_report.health_trend_snapshots == []
        assert empty_report.priority_queue == []

        # Upload active documents WITHOUT running any analysis scan.
        svc = IngestionService(settings, repo)
        svc.ingest_bytes(
            "active_policy.txt",
            b"1. Policy\nStandard retail refund period is 7 days from purchase.",
            _meta("DOC-ACTIVE", "Active Refund Policy", start_date="2026-01-01"),
        )
        svc.ingest_bytes(
            "draft_policy.txt",
            b"1. Draft\nProposed 14-day refund draft.",
            _meta("DOC-DRAFT", "Draft Policy", approval_status="Draft", start_date="2026-02-01"),
        )

        unassessed = compute_knowledge_health(
            repo, settings, DashboardFilters(reference_date="2026-02-15")
        )
        assert unassessed.total_documents == 2
        assert unassessed.active_approved_documents == 1
        assert unassessed.draft_and_future_documents == 1
        assert unassessed.eligible_documents_count == 1
        assert unassessed.eligible_assessed_documents_count == 0
        assert unassessed.scan_coverage_pct == 0.0
        # Crucial requirement: unassessed documents must NOT get a misleading 100% score!
        assert unassessed.health_score is None
        assert unassessed.health_status_label == "Not assessed"
        assert "insufficient comprehensive assessment coverage" in unassessed.health_explanation.lower()


def test_dashboard_metrics_health_score_filters_coverage_trend_and_exports(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Verify exact counts, deduplicated doc scoring, filters, date checks, approval separation, updates, and exports."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    raw_faq_bytes = b"1. Return FAQ\nRetail purchases qualify for a 30-day refund window. Store receipt required."
    # Corpus: 4 eligible active (DOC-REPL-7, DOC-FAQ-OLD, DOC-EXCEP-ENT, DOC-IT-SEC) + 1 historical + 1 draft + 1 future = 7 docs.
    svc.ingest_bytes(
        "hist_30.txt",
        b"1. Refunds\nRetail purchases qualify for a 30-day refund window.",
        _meta("DOC-HIST-30", "Retail Refund Policy 2025", category="Finance", source_authority="Finance Department", start_date="2025-01-01", end_date="2025-12-31"),
    )
    svc.ingest_bytes(
        "repl_7.txt",
        b"1. Refunds\nRetail purchases qualify for a 7-day refund window.",
        _meta("DOC-REPL-7", "Retail Refund Policy 2026", version="2.0", start_date="2026-01-01", superseded_doc_id="DOC-HIST-30"),
    )
    svc.ingest_bytes(
        "faq_old.txt",
        raw_faq_bytes,
        _meta("DOC-FAQ-OLD", "Customer Refund FAQ", category="Other", source_authority="Customer Support FAQ", start_date="2025-03-01"),
    )
    svc.ingest_bytes(
        "ent_excep.txt",
        b"1. Enterprise Refunds\nEnterprise hardware purchases qualify for a 30-day refund window.",
        _meta("DOC-EXCEP-ENT", "Enterprise Hardware Policy", scope="Enterprise Hardware", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "it_sec.txt",
        b"1. Bastion SSH\nRotate SSH host keys every 90 days cleanly across production clusters.",
        _meta("DOC-IT-SEC", "SSH Key Standard", category="IT Security", source_authority="IT Security", scope="Engineering", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "draft_14.txt",
        b"1. Draft\nProposed 14-day refund draft.",
        _meta("DOC-DRAFT-14", "Draft Refund Proposal", approval_status="Draft", start_date="2026-02-01"),
    )
    svc.ingest_bytes(
        "future_10.txt",
        b"1. Future\nEffective 2027, retail refund window becomes 10 days store credit.",
        _meta("DOC-FUTURE-10", "Retail Refund Policy 2027", source_authority="Executive Board", start_date="2027-01-01"),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"
    shared_embedder.unload()

    # Run real analysis detectors (records scan_state + genuine health snapshots).
    OutdatedDetector(settings, repo, store, shared_nli).scan_documents(reference_date="2026-02-15", unload_after_scan=True)
    ContradictionDetector(settings, repo, store, shared_nli).scan_documents(unload_after_scan=True)
    DuplicateDetector(settings, repo, store, shared_nli).scan_documents(unload_after_scan=True)

    report = compute_knowledge_health(
        repo, settings, DashboardFilters(reference_date="2026-02-15")
    )
    # Exact lifecycle & total counts without double counting
    assert report.total_documents == 7
    assert report.indexed_documents == 7
    assert report.active_approved_documents == 4
    assert report.historical_documents == 1
    assert report.draft_and_future_documents == 2
    assert (
        report.active_approved_documents
        + report.historical_documents
        + report.draft_and_future_documents
    ) == report.total_documents

    # Scan coverage across the 4 eligible active documents = 100%, score = exact document-level ratio!
    assert report.eligible_documents_count == 4
    assert report.eligible_assessed_documents_count == 4
    assert report.scan_coverage_pct == 100.0
    assert report.outdated_findings_count >= 1  # DOC-FAQ-OLD outdated vs DOC-REPL-7
    assert report.unresolved_issue_documents_count <= 4
    expected_score = round(
        100.0 * report.issue_free_assessed_count / report.eligible_assessed_documents_count,
        1,
    )
    assert report.health_score == expected_score
    # 3 real scans recorded -> >= 1 date-compatible snapshot (outdated at 2026-02-15 + today's date snapshots).
    assert len(report.health_trend_snapshots) >= 1

    # Add an Approved correction suggestion -> review progress moves, Health Score DOES NOT artificially rise!
    out_finding = next(f for f in repo.list_outdated_findings() if f["outdated_doc_id"] == "DOC-FAQ-OLD")
    repo.create_correction_suggestion(
        CorrectionSuggestionRecord(
            correction_id="CORR-TEST-1",
            finding_type="outdated",
            finding_id=out_finding["finding_id"],
            evidence_fingerprint="fp-1",
            original_doc_id="DOC-FAQ-OLD",
            original_chunk_id=out_finding.get("outdated_chunk_id"),
            original_page_number=1,
            original_section="1. Return FAQ",
            original_passage=out_finding["outdated_passage"],
            suggested_correction="Retail purchases qualify for a 7-day refund window. Store receipt required. [S1]",
            explanation="FAQ outdated vs 2026 policy.",
            correction_reason="Grounded in DOC-REPL-7.",
            supporting_citations_json=json.dumps([{"label": "S1", "doc_id": "DOC-REPL-7"}]),
            evidence_doc_ids_json=json.dumps(["DOC-FAQ-OLD", "DOC-REPL-7"]),
            reference_date="2026-02-15",
            applicable_scope="Standard Retail",
            validation_warnings_json=json.dumps([]),
            model_id="llama3.2:3b",
            review_status="pending_review",
            created_at="2026-02-15T00:00:00Z",
            updated_at="2026-02-15T00:00:00Z",
        )
    )
    repo.approve_correction("CORR-TEST-1", reviewer_label="qa_lead", notes="Verified wording.")

    after_approve = compute_knowledge_health(
        repo, settings, DashboardFilters(reference_date="2026-02-15")
    )
    assert after_approve.corr_approved == 1
    assert after_approve.review_progress_pct == 100.0
    assert after_approve.health_score == report.health_score  # Unchanged until actual document updated!

    # Original file and SQLite text stay 100% unmodified after approval and dashboard rendering.
    faq_doc = repo.get_document("DOC-FAQ-OLD")
    assert faq_doc is not None
    assert (settings.project_root / faq_doc["stored_path"]).read_bytes() == raw_faq_bytes

    # Priority queue puts DOC-FAQ-OLD High priority with explicit explanation.
    prio_ids = [p.doc_id for p in after_approve.priority_queue]
    assert "DOC-FAQ-OLD" in prio_ids
    faq_prio = next(p for p in after_approve.priority_queue if p.doc_id == "DOC-FAQ-OLD")
    assert faq_prio.priority_level == "High"
    assert "outdated" in faq_prio.reason.lower()

    # Category & Scope filter consistency + KB-wide totals preservation.
    eng_report = compute_knowledge_health(
        repo,
        settings,
        DashboardFilters(category="IT Security", applicable_scope="Engineering", reference_date="2026-02-15"),
    )
    assert eng_report.filters_active is True
    assert eng_report.total_documents == 1
    assert eng_report.kb_total_documents == 7
    assert eng_report.health_score == 100.0  # DOC-IT-SEC is assessed and has 0 unresolved issues

    # Reference-date incompatibility guard: switching to 2026-03-01 excludes 2026-02-15 outdated findings!
    shifted = compute_knowledge_health(
        repo, settings, DashboardFilters(reference_date="2026-03-01")
    )
    assert shifted.outdated_findings_count == 0
    assert shifted.kb_incompatible_outdated_count >= 1

    # Export Markdown & CSV reports cleanly without leaking raw document text passages.
    md = build_health_report_markdown(after_approve)
    csv_out = build_health_report_csv(after_approve)
    assert "Knowledge Health Score" in md
    assert "DOC-FAQ-OLD" in md
    assert "heuristic" in md.lower()
    assert "Store receipt required." not in md  # Never dumps full raw passages!
    assert "Store receipt required." not in csv_out
    assert "DOC-FAQ-OLD" in csv_out

    # Adding 5 new unscanned active docs drops coverage below 50% -> Health Score flips back to 'Not assessed'!
    for idx in range(5):
        svc.ingest_bytes(
            f"extra_{idx}.txt",
            f"1. Extra Rule\nExtra policy clause number {idx} requires manager sign-off.".encode("utf-8"),
            _meta(f"DOC-EXTRA-{idx}", f"Extra Policy {idx}", start_date="2026-01-01"),
        )
    diluted = compute_knowledge_health(
        repo, settings, DashboardFilters(reference_date="2026-02-15")
    )
    assert diluted.eligible_documents_count == 9
    assert diluted.eligible_assessed_documents_count == 4
    assert diluted.scan_coverage_pct < 50.0
    assert diluted.health_score is None
    assert diluted.health_status_label == "Not assessed"


def test_streamlit_dashboard_and_all_ten_navigation_pages_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Knowledge Health Dashboard is default landing page and all 10 sidebar sections navigate cleanly without loading AI models."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "processed" / "ui_phase12.db"
    raw_dir = tmp_path / "raw"
    faiss_path = tmp_path / "processed" / "ui_phase12.faiss"
    repo = DocumentRepository(db_path)

    svc = IngestionService(_make_settings(tmp_path, sqlite_db_path=db_path, raw_data_dir=raw_dir, faiss_index_path=faiss_path), repo)
    svc.ingest_bytes(
        "sample_ui.txt",
        b"1. Leave\nFull-time staff receive 20 days annual paid leave.",
        _meta("DOC-UI-1", "Annual Leave Policy", scope="Global", start_date="2026-01-01"),
    )

    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(raw_dir))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch.object(LocalEmbedder, "_ensure_loaded", side_effect=AssertionError("Dashboard must not load BGE!")), patch.object(
        LocalNLIClassifier, "_ensure_loaded", side_effect=AssertionError("Dashboard must not load NLI!")
    ):
        app = AppTest.from_file(str(app_path)).run(timeout=20)
        assert not app.exception
        # Default landing page must be Knowledge Health Dashboard with 'Not assessed' for unscanned corpus.
        assert any("Knowledge Health Dashboard" in h.value for h in app.subheader)
        assert any("Not assessed" in m.value for m in app.markdown)

        # Navigate across every single section in NAV_PAGES and confirm ONLY the selected page renders.
        for page_name in NAV_PAGES:
            app.sidebar.radio[0].set_value(page_name).run(timeout=20)
            assert not app.exception, f"Navigation failed on '{page_name}': {app.exception}"
            if page_name == "Knowledge Health Dashboard":
                assert not any("Basic RAG" in h.value for h in app.subheader)


def test_partial_single_scan_coverage_invalidation_and_failed_scan_safety(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Verify single-scanner runs stay partial ('Not assessed'), failed scans don't count, and edits/reindexes/deletes invalidate coverage."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    # Empty/incomplete scan must NOT record assessed_docs or fake snapshots!
    empty_store = FaissVectorStore(settings, repo, shared_embedder)
    failed_scan = OutdatedDetector(settings, repo, empty_store, shared_nli).scan_documents("2026-02-15")
    assert failed_scan.status == "empty_index"
    assert repo.list_health_snapshots() == []
    assert "outdated_assessed_docs" not in repo.list_all_scan_states()

    for idx in range(3):
        svc.ingest_bytes(
            f"p{idx}.txt",
            f"1. Rule\nEmployees receive {15 + idx} annual training hours.".encode("utf-8"),
            _meta(f"DOC-PART-{idx}", f"Training Policy {idx}", scope="Global", start_date="2026-01-01"),
        )
    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"
    shared_embedder.unload()

    # Completing ONLY DuplicateDetector must yield partial=100% but comprehensive=0% ('Not assessed')!
    dup_res = DuplicateDetector(settings, repo, store, shared_nli).scan_documents(unload_after_scan=True)
    assert dup_res.status in ("success", "up_to_date")
    partial_rep = compute_knowledge_health(repo, settings, DashboardFilters(reference_date="2026-02-15"))
    assert partial_rep.partial_coverage_pct == 100.0
    assert partial_rep.scan_coverage_pct == 0.0
    assert partial_rep.health_score is None
    assert partial_rep.health_status_label == "Not assessed"

    # Complete remaining scanners -> 100% comprehensive coverage.
    ContradictionDetector(settings, repo, store, shared_nli).scan_documents(unload_after_scan=True)
    OutdatedDetector(settings, repo, store, shared_nli).scan_documents("2026-02-15", unload_after_scan=True)
    full_rep = compute_knowledge_health(repo, settings, DashboardFilters(reference_date="2026-02-15"))
    assert full_rep.scan_coverage_pct == 100.0
    assert full_rep.health_score is not None

    # Metadata update removes DOC-PART-0 from assessed coverage cleanly!
    repo.update_document_metadata("DOC-PART-0", version="2.0")
    after_meta = compute_knowledge_health(repo, settings, DashboardFilters(reference_date="2026-02-15"))
    assert after_meta.eligible_assessed_documents_count == 2
    assert after_meta.scan_coverage_pct < 100.0

    # Chunk replacement removes DOC-PART-1 from assessed coverage cleanly!
    from src.db.repository import DocumentChunkRecord

    repo.save_document_chunks(
        "DOC-PART-1",
        [
            DocumentChunkRecord(
                chunk_id="DOC-PART-1#p1#c0",
                doc_id="DOC-PART-1",
                page_number=1,
                section_heading="1. Rule",
                chunk_index=0,
                chunk_text="1. Rule\nUpdated text.",
                chunk_hash="abc123",
            )
        ],
        replace_existing=True,
    )
    after_reindex = compute_knowledge_health(repo, settings, DashboardFilters(reference_date="2026-02-15"))
    assert after_reindex.eligible_assessed_documents_count == 1
    assert after_reindex.health_score is None  # 1/3 = 33.3% < 50% -> Not assessed!

    # Deleting DOC-PART-2 drops assessed count cleanly to 0!
    assert repo.delete_document("DOC-PART-2") is True
    after_del = compute_knowledge_health(repo, settings, DashboardFilters(reference_date="2026-02-15"))
    assert after_del.eligible_assessed_documents_count == 0


def test_cross_page_dashboard_button_and_safe_html_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify dashboard cross-page navigation button works and malicious HTML titles are escaped."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "processed" / "ui_xss.db"
    raw_dir = tmp_path / "raw"
    faiss_path = tmp_path / "processed" / "ui_xss.faiss"
    repo = DocumentRepository(db_path)

    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(raw_dir))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=20)
    assert not app.exception

    # Click 'Go to Document Management' on empty dashboard -> switches active page!
    goto_btn = next(b for b in app.button if "Go to Document Management" in b.label)
    goto_btn.click().run(timeout=20)
    assert not app.exception
    assert app.sidebar.radio[0].value == "Document Management"
    assert any("Upload PDF or TXT Documents" in h.value for h in app.subheader)

    # Now ingest a document with malicious HTML in title & scope -> must not emit raw <script> in markdown!
    svc = IngestionService(_make_settings(tmp_path, sqlite_db_path=db_path, raw_data_dir=raw_dir, faiss_index_path=faiss_path), repo)
    svc.ingest_bytes(
        "xss.txt",
        b"1. Security\nPasswords must be rotated every 90 days.",
        _meta("DOC-XSS", "<script>alert(1)</script> Policy", scope="<img src=x onerror=alert(1)>", start_date="2026-01-01"),
    )
    app.sidebar.radio[0].set_value("Knowledge Health Dashboard").run(timeout=20)
    assert not app.exception
    rendered_md = "\n".join(m.value for m in app.markdown)
    assert "<script>alert(1)</script>" not in rendered_md
    assert "onerror=alert(1)" not in rendered_md
