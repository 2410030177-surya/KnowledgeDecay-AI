"""Phase 7 tests for NLI classification, candidate selection, contradiction detection, and UI."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from config.settings import Settings
from src.analysis.contradiction_detector import ContradictionDetector
from src.analysis.nli_classifier import LocalNLIClassifier, NLIModelError, NLIPrediction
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
        sqlite_db_path=tmp_path / "processed" / "test_phase7.db",
        faiss_index_path=tmp_path / "processed" / "test_phase7.faiss",
        **overrides,
    )


def _meta(
    doc_id: str,
    title: str,
    version: str = "1.0",
    approval_status: str = "Approved",
    scope: str = "Global",
    start_date: str | None = None,
    end_date: str | None = None,
    superseded_doc_id: str | None = None,
    category: str = "Policy",
) -> DocumentMetadataInput:
    return DocumentMetadataInput(
        doc_id=doc_id,
        title=title,
        category=category,
        version=version,
        approval_status=approval_status,
        source_authority="Corporate Policy Office",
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


def test_nli_empty_input_and_model_load_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify empty NLI inputs raise ValueError and load errors raise NLIModelError."""
    nli = LocalNLIClassifier()
    with pytest.raises(ValueError, match="non-empty"):
        nli.predict_pair("   ", "Valid hypothesis.")

    def _fail_load(*args, **kwargs):
        raise RuntimeError("simulated missing cache")

    monkeypatch.setattr("src.analysis.nli_classifier.CrossEncoder", _fail_load)
    with pytest.raises(NLIModelError, match="Failed to load local NLI model"):
        nli.predict_pair("Premise sentence.", "Hypothesis sentence.")


def test_bidirectional_selection_and_ambiguous_mock(
    tmp_path: Path, shared_embedder: LocalEmbedder
) -> None:
    """Verify bidirectional conflict capture, ambiguous flagging, and memory unload hooks."""
    settings = _make_settings(tmp_path, nli_candidate_min_similarity=0.50)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    svc.ingest_bytes(
        "doc1.txt",
        b"1. Policy\nEmployees working remotely must submit weekly status reports on Fridays.",
        _meta("DOC-1", "Remote Policy A"),
    )
    svc.ingest_bytes(
        "doc2.txt",
        b"1. Policy\nEmployees working remotely may submit status reports on Mondays or Fridays.",
        _meta("DOC-2", "Remote Policy B"),
    )
    store = FaissVectorStore(settings, repo, shared_embedder)
    store.index_pending_documents()

    class _MockAmbiguousNLI:
        def __init__(self) -> None:
            self.unloaded = False

        def predict_pairs(self, pairs):
            # Forward is neutral, backward has 0.55 contradiction (ambiguous band [0.45, 0.70)).
            return [
                NLIPrediction(pairs[0][0], pairs[0][1], "neutral", 0.30, 0.15, 0.55),
                NLIPrediction(pairs[1][0], pairs[1][1], "contradiction", 0.55, 0.10, 0.35),
            ]

        def select_bidirectional_result(self, fwd, bwd):
            return LocalNLIClassifier.select_bidirectional_result(self, fwd, bwd)

        def unload(self) -> None:
            self.unloaded = True

    class _MockLLM:
        def __init__(self) -> None:
            self.unload_called = False

        def unload_model(self):
            self.unload_called = True
            return True, "ok"

    mock_nli = _MockAmbiguousNLI()
    mock_llm = _MockLLM()
    detector = ContradictionDetector(settings, repo, store, mock_nli, llm_client=mock_llm)

    res = detector.scan_documents(unload_after_scan=True)
    assert res.status == "success"
    assert mock_llm.unload_called is True
    assert mock_nli.unloaded is True
    assert shared_embedder.is_loaded is False
    assert res.new_findings_stored == 1
    assert res.findings[0]["conflict_category"] == "ambiguous_conflict"
    assert res.findings[0]["review_status"] == "needs_review_ambiguous"


def test_missing_index_and_single_doc_handling(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """Handle missing/empty FAISS index and single-document corpora gracefully."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    store = FaissVectorStore(settings, repo, shared_embedder)
    detector = ContradictionDetector(settings, repo, store, shared_nli)

    empty_res = detector.scan_documents()
    assert empty_res.status == "empty_index"

    svc = IngestionService(settings, repo)
    svc.ingest_bytes(
        "only_one.txt",
        b"1. Scope\nFull-time staff must complete security training annually.",
        _meta("DOC-ONLY", "Single Doc"),
    )
    store.index_pending_documents()
    one_doc_res = detector.scan_documents()
    assert one_doc_res.status == "up_to_date"
    assert one_doc_res.documents_scanned == 1


def test_live_nli_pair_classifications(shared_nli: LocalNLIClassifier) -> None:
    """Verify real CPU DeBERTa NLI on numerical, negation, entailment, and neutral pairs."""
    label_map = shared_nli.label_map
    assert set(label_map.values()) == {"contradiction", "entailment", "neutral"}

    # 1. Numerical contradiction
    num_pred = shared_nli.predict_bidirectional(
        "Full-time staff receive 15 days of paid annual leave.",
        "Full-time staff receive 24 days of paid annual leave.",
    )
    assert num_pred.label == "contradiction"
    assert num_pred.contradiction_prob >= 0.70
    assert num_pred.bidirectional_agreement is True

    # 2. Negation contradiction
    neg_pred = shared_nli.predict_bidirectional(
        "All remote employees must use company-issued VPN for internal access.",
        "Remote employees are not required to use company-issued VPN for internal access.",
    )
    assert neg_pred.label == "contradiction"
    assert neg_pred.contradiction_prob >= 0.70
    assert neg_pred.bidirectional_agreement is True

    # 3. Supporting / entailment statements
    ent_pred = shared_nli.predict_bidirectional(
        "All employees must complete annual data privacy training.",
        "Every employee is required to finish data privacy training once a year.",
    )
    assert ent_pred.label == "entailment"
    assert ent_pred.entailment_prob >= 0.90

    # 4. Unrelated / neutral statements
    neu_pred = shared_nli.predict_bidirectional(
        "All full-time employees receive 20 days of annual paid leave.",
        "The company office is located in Bengaluru.",
    )
    assert neu_pred.label == "neutral"
    assert neu_pred.neutral_prob >= 0.90

    # 5. Similar wording with different meanings (directional disagreement -> flagged ambiguous, not confirmed)
    diff_meaning_pred = shared_nli.predict_bidirectional(
        "Employees must submit travel expense receipts within 7 business days.",
        "Employees must submit annual leave requests 7 business days in advance.",
    )
    assert diff_meaning_pred.bidirectional_agreement is False

    # Preserved real-world NLI limitation case: DeBERTa treats "two-factor" vs "multi-factor"
    # as conflicting quantifiers; tested explicitly here so model limitations stay visible.
    jargon_fp = shared_nli.predict_bidirectional(
        "Engineers must enable two-factor authentication for corporate VPN access.",
        "Multi-factor authentication is mandatory when engineers connect to the corporate VPN.",
    )
    assert jargon_fp.label == "contradiction"
    assert jargon_fp.contradiction_prob >= 0.70

    shared_nli.unload()
    assert shared_nli.is_loaded is False


def test_live_end_to_end_contradiction_scan_scopes_dates_dedup_and_deletion(
    tmp_path: Path, shared_embedder: LocalEmbedder, shared_nli: LocalNLIClassifier
) -> None:
    """End-to-end contradiction scan covering active conflicts, scopes, dates, dedup, and cleanup."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    svc = IngestionService(settings, repo)

    # 1. Active numerical contradiction (same scope, approved)
    svc.ingest_bytes(
        "leave_a.txt",
        b"1. Annual Leave\nFull-time employees receive 15 days of paid annual leave per calendar year.",
        _meta("DOC-LEAVE-A", "HR Leave Policy A", scope="Global", start_date="2025-01-01"),
    )
    svc.ingest_bytes(
        "leave_b.txt",
        b"1. Annual Leave\nFull-time employees receive 22 days of paid annual leave per calendar year.",
        _meta("DOC-LEAVE-B", "HR Leave Policy B", scope="Global", start_date="2025-01-01"),
    )

    # 2. Active negation contradiction (same scope, approved)
    svc.ingest_bytes(
        "usb_a.txt",
        b"1. Removable Media\nAll engineers must encrypt USB drives before storing project backups.",
        _meta("DOC-USB-A", "Security Standard A", scope="Engineering", category="IT Security"),
    )
    svc.ingest_bytes(
        "usb_b.txt",
        b"1. Removable Media\nEngineers are not required to encrypt USB drives for local project backups.",
        _meta("DOC-USB-B", "Security Standard B", scope="Engineering", category="IT Security"),
    )

    # 3. Supporting statements (entailment -> must NOT be stored as contradiction)
    svc.ingest_bytes(
        "train_a.txt",
        b"1. Privacy Compliance\nAll employees must complete annual data privacy training.",
        _meta("DOC-TRAIN-A", "Compliance Guide A", scope="Compliance", category="Compliance"),
    )
    svc.ingest_bytes(
        "train_b.txt",
        b"1. Privacy Training\nEvery employee is required to finish data privacy training once a year.",
        _meta("DOC-TRAIN-B", "Compliance Guide B", scope="Compliance", category="Compliance"),
    )

    # 4. Different valid scopes (India vs US -> scope_difference, NOT active contradiction)
    svc.ingest_bytes(
        "hours_in.txt",
        b"1. Working Hours\nThe standard full-time employee workweek is 40 hours.",
        _meta("DOC-SCOPE-IN", "India Workweek Policy", scope="India"),
    )
    svc.ingest_bytes(
        "hours_us.txt",
        b"1. Working Hours\nThe standard full-time employee workweek is 35 hours.",
        _meta("DOC-SCOPE-US", "US Workweek Policy", scope="US"),
    )

    # 5. Historical vs Current effective dates / supersession
    svc.ingest_bytes(
        "meals_2022.txt",
        b"1. Travel Meals\nDomestic business travel meal reimbursement is capped at 30 USD per day.",
        _meta(
            "DOC-MEALS-OLD",
            "Travel Meals 2022",
            version="1.0",
            start_date="2022-01-01",
            end_date="2023-12-31",
            category="Finance",
        ),
    )
    svc.ingest_bytes(
        "meals_2025.txt",
        b"1. Travel Meals\nDomestic business travel meal reimbursement is capped at 55 USD per day.",
        _meta(
            "DOC-MEALS-NEW",
            "Travel Meals 2025",
            version="2.0",
            start_date="2025-01-01",
            superseded_doc_id="DOC-MEALS-OLD",
            category="Finance",
        ),
    )

    # 6. Unrelated topic document (must be filtered out by FAISS similarity < 0.65 before NLI)
    svc.ingest_bytes(
        "cooling.txt",
        b"1. Server Room\nThe data center cooling system maintains a temperature of 20 degrees Celsius.",
        _meta("DOC-COOLING", "Facilities Cooling Guide", scope="Facilities", category="Other"),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    assert store.index_pending_documents().status == "success"

    detector = ContradictionDetector(settings, repo, store, shared_nli)
    scan1 = detector.scan_documents(unload_after_scan=True)

    assert scan1.status == "success"
    assert scan1.documents_scanned == 11
    assert shared_nli.is_loaded is False

    findings_by_docs = {
        tuple(sorted((f["doc_id_a"], f["doc_id_b"]))): f for f in scan1.findings
    }

    # Verify active numerical and negation contradictions detected
    leave_pair = findings_by_docs.get(("DOC-LEAVE-A", "DOC-LEAVE-B"))
    assert leave_pair is not None
    assert leave_pair["conflict_category"] == "potential_contradiction"
    assert leave_pair["review_status"] == "pending_review"

    usb_pair = findings_by_docs.get(("DOC-USB-A", "DOC-USB-B"))
    assert usb_pair is not None
    assert usb_pair["conflict_category"] == "potential_contradiction"

    # Verify entailment pair and unrelated facilities doc are NOT stored as contradictions
    assert ("DOC-TRAIN-A", "DOC-TRAIN-B") not in findings_by_docs
    assert all("DOC-COOLING" not in pair for pair in findings_by_docs)

    # Verify separate scopes and historical policies are not mislabeled as active contradictions
    scope_pair = findings_by_docs.get(("DOC-SCOPE-IN", "DOC-SCOPE-US"))
    assert scope_pair is not None
    assert scope_pair["conflict_category"] == "scope_difference"
    assert scope_pair["review_status"] == "needs_review_scope"

    hist_pair = findings_by_docs.get(("DOC-MEALS-NEW", "DOC-MEALS-OLD"))
    assert hist_pair is not None
    assert hist_pair["conflict_category"] == "historical_or_non_current"
    assert hist_pair["review_status"] == "needs_review_historical"

    # Verify repeated scan creates 0 duplicate findings
    scan2 = detector.scan_documents(unload_after_scan=True)
    assert scan2.new_findings_stored == 0
    assert scan2.total_findings == scan1.total_findings

    # Verify original documents remain untouched
    assert "15 days" in repo.get_document("DOC-LEAVE-A")["full_text"]
    assert "22 days" in repo.get_document("DOC-LEAVE-B")["full_text"]

    # Verify deleting a document cascades and removes stale findings
    assert store.remove_document("DOC-LEAVE-B") is True
    remaining = repo.list_contradiction_findings()
    assert all("DOC-LEAVE-B" not in (f["doc_id_a"], f["doc_id_b"]) for f in remaining)

    # Verify reindexing a changed document removes stale findings referencing old chunks
    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            "UPDATE document_pages SET page_text = ? WHERE doc_id = ? AND page_number = 1",
            ("1. Removable Media\nAll engineers must encrypt USB drives before storing backups.", "DOC-USB-B"),
        )
    assert store.reindex_document("DOC-USB-B").status == "success"
    after_reindex = repo.list_contradiction_findings()
    assert all("DOC-USB-B" not in (f["doc_id_a"], f["doc_id_b"]) for f in after_reindex)

    # Verify metadata updates clear stale findings for that document and reclassify cleanly on rescan
    repo.update_document_metadata("DOC-SCOPE-US", applicable_scope="India")
    assert all("DOC-SCOPE-US" not in (f["doc_id_a"], f["doc_id_b"]) for f in repo.list_contradiction_findings())
    after_meta_scan = detector.scan_documents(unload_after_scan=True)
    reclassified = {
        tuple(sorted((f["doc_id_a"], f["doc_id_b"]))): f for f in after_meta_scan.findings
    }.get(("DOC-SCOPE-IN", "DOC-SCOPE-US"))
    assert reclassified is not None
    assert reclassified["conflict_category"] == "potential_contradiction"

    # Verify changing detection thresholds clears stale findings that no longer qualify
    strict_scan = detector.scan_documents(min_similarity=0.999, unload_after_scan=True)
    assert strict_scan.total_findings == 0


def test_streamlit_contradiction_tab_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the 6-tab Streamlit UI renders Contradiction Detection cleanly."""
    from streamlit.testing.v1 import AppTest

    db_path = tmp_path / "processed" / "ui_phase7.db"
    raw_dir = tmp_path / "raw"
    faiss_path = tmp_path / "processed" / "ui_phase7.faiss"
    DocumentRepository(db_path)

    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(raw_dir))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(faiss_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path)).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Contradiction Detection").run()
    assert not app.exception
    assert any("Potential Contradictions Requiring Human Review" in msg.value for msg in app.info)
