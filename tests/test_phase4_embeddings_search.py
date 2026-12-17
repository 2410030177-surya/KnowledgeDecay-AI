"""Phase 4 tests for chunking, CPU BGE embeddings, FAISS indexing, and semantic search."""

from pathlib import Path

import numpy as np
import pymupdf
import pytest
import streamlit.config

from config.settings import Settings, get_settings
from src.db.repository import DocumentRepository
from src.embeddings.embedder import LocalEmbedder
from src.embeddings.vector_store import FaissVectorStore
from src.ingestion.chunker import DocumentChunker
from src.ingestion.service import IngestionService
from src.ingestion.validators import DocumentMetadataInput


def _make_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings inside tmp_path for clean testing."""
    return Settings(
        project_root=tmp_path,
        raw_data_dir=tmp_path / "raw",
        processed_data_dir=tmp_path / "processed",
        synthetic_corpus_dir=tmp_path / "synthetic_corpus",
        sqlite_db_path=tmp_path / "processed" / "test_phase4.db",
        faiss_index_path=tmp_path / "processed" / "test_chunks.faiss",
        chunk_size=500,
        chunk_overlap=100,
        embedding_batch_size=16,
    )


def _build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a synthetic multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 760), text)
    data = doc.tobytes()
    doc.close()
    return data


def _meta(title: str, doc_id: str, category: str = "Policy") -> DocumentMetadataInput:
    return DocumentMetadataInput(
        doc_id=doc_id,
        title=title,
        category=category,
        version="1.0",
        approval_status="Approved",
        source_authority="Corporate Operations",
        applicable_scope="Global",
    )


@pytest.fixture(scope="module")
def shared_embedder() -> LocalEmbedder:
    """Share one CPU offline embedder across module tests to keep RAM low."""
    embedder = LocalEmbedder(
        model_id="BAAI/bge-small-en-v1.5",
        device="cpu",
        batch_size=16,
    )
    yield embedder
    embedder.unload()


def test_chunking_overlap_and_deduplication(tmp_path: Path) -> None:
    """Verify 500-char chunking with 100-char overlap, page links, and no empty/duplicate chunks."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    # Create a two-page document with distinct sentences (> 700 chars per page)
    # so RecursiveCharacterTextSplitter produces >= 2 overlapping chunks per page.
    paragraph_a = "\n".join(
        [
            f"Rule {i}: Employees on client engagements must complete annual data privacy "
            f"and regulatory compliance training module {i} before accessing customer records."
            for i in range(1, 7)
        ]
    )
    paragraph_b = "\n".join(
        [
            f"Control {i}: Corporate laptops require full-disk AES-256 encryption, TPM verification, "
            f"and automatic screen locking within {i + 2} minutes of user inactivity."
            for i in range(1, 7)
        ]
    )
    pdf_bytes = _build_pdf_bytes(
        [
            f"1. Privacy Training\n{paragraph_a}",
            f"2. Device Encryption\n{paragraph_b}",
        ]
    )

    res = service.ingest_bytes("long_handbook.pdf", pdf_bytes, _meta("Security Handbook", "DOC-HB1"))
    assert res.status == "success"

    chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)
    ids = chunker.chunk_and_store_document(repo, "DOC-HB1")
    chunks = repo.get_document_chunks("DOC-HB1")

    assert len(ids) == len(chunks) >= 4
    assert all(len(c["chunk_text"]) <= 500 for c in chunks)
    assert all(c["chunk_text"].strip() != "" for c in chunks)
    assert len({c["chunk_hash"] for c in chunks}) == len(chunks)

    page1_chunks = [c for c in chunks if c["page_number"] == 1]
    page2_chunks = [c for c in chunks if c["page_number"] == 2]
    assert len(page1_chunks) >= 2 and len(page2_chunks) >= 2
    assert page1_chunks[0]["section_heading"] == "1. Privacy Training"
    assert page2_chunks[0]["section_heading"] == "2. Device Encryption"

    # Verify consecutive chunks on page 1 share overlapping text.
    tail_of_first = page1_chunks[0]["chunk_text"][-60:]
    assert tail_of_first[:30] in page1_chunks[1]["chunk_text"]


def test_embedding_dimensions_and_normalization(shared_embedder: LocalEmbedder) -> None:
    """Verify BGE-small generates 384-dim L2-normalized CPU embeddings."""
    vectors = shared_embedder.embed_texts(
        [
            "Full-time staff receive 18 days of annual paid leave.",
            "VPN login requires multi-factor authentication.",
        ]
    )
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    query_vec = shared_embedder.embed_query("How much vacation time do employees get?")
    assert query_vec.shape == (1, 384)
    assert np.isclose(float(np.linalg.norm(query_vec[0])), 1.0, atol=1e-5)


def test_faiss_indexing_persistence_duplicate_guard_and_search(
    tmp_path: Path, shared_embedder: LocalEmbedder
) -> None:
    """Verify FAISS indexing, duplicate prevention, restart persistence, and semantic search."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    leave_pdf = _build_pdf_bytes(
        [
            "1. Leave Entitlement\nFull-time staff receive 18 paid vacation days each calendar year.",
            "2. Sick Leave\nEmployees receive up to 10 paid medical leave days per year.",
        ]
    )
    service.ingest_bytes("leave.pdf", leave_pdf, _meta("Employee Leave Policy", "DOC-LEAVE"))
    service.ingest_bytes(
        "security.txt",
        b"1. Network Security\nEngineers must use an authenticator app for VPN MFA login.",
        _meta("IT Security Policy", "DOC-SEC", category="IT Security"),
    )
    service.ingest_bytes(
        "expenses.txt",
        b"1. Travel Meals\nDomestic business travel allows up to 45 USD per day for meals.",
        _meta("Expense Policy", "DOC-EXP", category="Finance"),
    )

    store = FaissVectorStore(settings, repo, shared_embedder)
    report1 = store.index_pending_documents()
    assert report1.status == "success"
    assert report1.chunks_indexed == 4
    assert report1.total_vectors == 4
    assert settings.faiss_index_path.exists()

    # Duplicate indexing prevention: running again must add 0 new vectors.
    report2 = store.index_pending_documents()
    assert report2.status == "up_to_date"
    assert report2.chunks_indexed == 0
    assert report2.total_vectors == 4

    # Simulate application restart by creating a new repository and FaissVectorStore instance.
    restarted_repo = DocumentRepository(settings.sqlite_db_path)
    restarted_store = FaissVectorStore(settings, restarted_repo, shared_embedder)
    consistency = restarted_store.verify_consistency()
    assert consistency["is_consistent"] is True
    assert consistency["faiss_count"] == 4

    # Paraphrased semantic query (no exact "vacation" -> matches "Leave Entitlement" vs other docs)
    q1 = restarted_store.search("How many paid holidays per year do full-time workers earn?", top_k=3)
    assert q1.status == "success"
    assert len(q1.results) == 3
    assert q1.results[0].doc_id == "DOC-LEAVE"
    assert q1.results[0].page_number == 1
    assert q1.results[0].doc_title == "Employee Leave Policy"
    assert -1.0 <= q1.results[0].score <= 1.0

    q2 = restarted_store.search("How do developers sign in securely to the corporate VPN?", top_k=2)
    assert q2.status == "success"
    assert q2.results[0].doc_id == "DOC-SEC"
    assert "authenticator app" in q2.results[0].chunk_text

    q3 = restarted_store.search("What is the daily food reimbursement limit during work trips?", top_k=2)
    assert q3.status == "success"
    assert q3.results[0].doc_id == "DOC-EXP"


def test_deleted_changed_docs_empty_queries_and_missing_index(
    tmp_path: Path, shared_embedder: LocalEmbedder
) -> None:
    """Verify safe handling of empty queries, missing/corrupt indexes, deleted and changed docs."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    store = FaissVectorStore(settings, repo, shared_embedder)

    # Empty query and missing index checks
    empty_q = store.search("   ")
    assert empty_q.status == "error"
    missing_idx = store.search("leave policy")
    assert missing_idx.status == "empty_index"

    # Ingest two docs and index
    service = IngestionService(settings, repo)
    service.ingest_bytes(
        "doc_a.txt",
        b"1. Travel\nEmployees fly economy class on domestic routes.",
        _meta("Travel Policy", "DOC-A"),
    )
    service.ingest_bytes(
        "doc_b.txt",
        b"1. Cafeteria\nComplimentary coffee and tea are available on floor 2.",
        _meta("Office Perks", "DOC-B"),
    )
    store.index_pending_documents()

    # Delete DOC-B and confirm it never appears in search results
    assert store.remove_document("DOC-B") is True
    assert store.verify_consistency()["is_consistent"] is True
    after_del = store.search("complimentary coffee on floor 2", top_k=5)
    assert all(r.doc_id != "DOC-B" for r in after_del.results)

    # Simulate document page change and reindex DOC-A
    from src.db.schema import get_connection

    with get_connection(settings.sqlite_db_path) as conn:
        conn.execute(
            "UPDATE document_pages SET page_text = ? WHERE doc_id = ? AND page_number = 1",
            ("1. Travel\nEmployees must book rail travel for trips under 300 km.", "DOC-A"),
        )
    reindex_report = store.reindex_document("DOC-A")
    assert reindex_report.status == "success"
    after_edit = store.search("rail travel under 300 km", top_k=1)
    assert after_edit.results[0].doc_id == "DOC-A"
    assert "rail travel" in after_edit.results[0].chunk_text
    assert "economy class" not in after_edit.results[0].chunk_text

    # Corrupt the FAISS index file and confirm verify_consistency + rebuild_index recover safely
    settings.faiss_index_path.write_bytes(b"corrupted-faiss-bytes")
    assert store.verify_consistency()["is_consistent"] is False
    corrupt_search = store.search("rail travel")
    assert corrupt_search.status == "empty_index"

    rebuilt = store.rebuild_index()
    assert rebuilt.status == "success"
    assert store.verify_consistency()["is_consistent"] is True
    recovered = store.search("rail travel", top_k=1)
    assert recovered.status == "success"
    assert recovered.results[0].doc_id == "DOC-A"


def test_upload_size_limit_consistency() -> None:
    """Verify Streamlit maxUploadSize matches backend Settings.max_upload_size_mb (25 MB)."""
    settings = get_settings()
    st_max_mb = streamlit.config.get_option("server.maxUploadSize")
    assert settings.max_upload_size_mb == 25
    assert st_max_mb == settings.max_upload_size_mb


def test_streamlit_search_tab_renders_without_eager_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Phase 4 UI tab renders cleanly in AppTest."""
    from streamlit.testing.v1 import AppTest

    settings = _make_settings(tmp_path)
    DocumentRepository(settings.sqlite_db_path)

    monkeypatch.setenv("SQLITE_DB_PATH", str(settings.sqlite_db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(settings.raw_data_dir))
    monkeypatch.setenv("FAISS_INDEX_PATH", str(settings.faiss_index_path))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path)).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Semantic Search").run()
    assert not app.exception
    assert any("Chunking & FAISS Vector Indexing" in h.value for h in app.subheader)
