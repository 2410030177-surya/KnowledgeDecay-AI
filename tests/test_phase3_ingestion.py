"""Phase 3 tests for document upload validation, PDF/TXT extraction, and SQLite CRUD."""

from pathlib import Path

import pymupdf
import pytest

from config.settings import Settings
from src.db.repository import (
    DocumentNotFoundError,
    DocumentPageRecord,
    DocumentRecord,
    DocumentRepository,
    DuplicateDocumentError,
)
from src.ingestion.service import IngestionService
from src.ingestion.validators import (
    DocumentMetadataInput,
    compute_sha256,
    sanitize_filename,
)


def _make_settings(tmp_path: Path, max_upload_mb: int = 5) -> Settings:
    """Create isolated Settings pointing strictly to a temporary test folder."""
    return Settings(
        project_root=tmp_path,
        raw_data_dir=tmp_path / "raw",
        processed_data_dir=tmp_path / "processed",
        synthetic_corpus_dir=tmp_path / "synthetic_corpus",
        sqlite_db_path=tmp_path / "processed" / "test_knowledgedecay.db",
        faiss_index_path=tmp_path / "processed" / "test_chunks.faiss",
        max_upload_size_mb=max_upload_mb,
    )


def _build_pdf_bytes(pages_text: list[str]) -> bytes:
    """Generate a synthetic multi-page PDF in memory using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        else:
            # Draw a rectangle so the page is non-empty visually but has zero text (scanned-like).
            page.draw_rect(pymupdf.Rect(50, 50, 200, 200), color=(0, 0, 0), width=2)
    data = doc.tobytes()
    doc.close()
    return data


def _default_meta(
    title: str = "Leave Policy",
    version: str = "1.0",
    effective_start_date: str | None = None,
    effective_end_date: str | None = None,
    superseded_doc_id: str | None = None,
    doc_id: str | None = None,
) -> DocumentMetadataInput:
    return DocumentMetadataInput(
        title=title,
        category="Policy",
        version=version,
        approval_status="Approved",
        source_authority="HR Department",
        applicable_scope="Global",
        effective_start_date=effective_start_date,
        effective_end_date=effective_end_date,
        superseded_doc_id=superseded_doc_id,
        doc_id=doc_id,
    )


def test_successful_pdf_upload_and_page_preservation(tmp_path: Path) -> None:
    """Upload a multi-page synthetic PDF and verify page numbers, headings, and DB persistence."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    pdf_bytes = _build_pdf_bytes(
        [
            "1. Purpose\nThis policy covers annual paid leave for full-time employees.",
            "2. Carry-Over Rules\nUp to 5 unused leave days may be carried forward.",
        ]
    )

    result = service.ingest_bytes(
        original_filename="leave_policy_v1.pdf",
        file_bytes=pdf_bytes,
        metadata=_default_meta(
            title="Annual Leave Policy",
            effective_start_date="2025-01-01",
        ),
    )

    assert result.status == "success"
    assert result.doc_id is not None
    assert result.page_count == 2
    assert result.stored_path is not None and result.stored_path.exists()
    assert result.stored_path.read_bytes() == pdf_bytes

    stored = repo.get_document(result.doc_id)
    assert stored is not None
    assert stored["title"] == "Annual Leave Policy"
    assert stored["effective_start_date"] == "2025-01-01"
    # Optional end date was omitted and must stay None (never invented).
    assert stored["effective_end_date"] is None
    assert stored["sha256_hash"] == compute_sha256(pdf_bytes)

    pages = repo.get_document_pages(result.doc_id)
    assert len(pages) == 2
    assert pages[0]["page_number"] == 1
    assert pages[0]["section_heading"] == "1. Purpose"
    assert "annual paid leave" in pages[0]["page_text"]
    assert pages[1]["page_number"] == 2
    assert pages[1]["section_heading"] == "2. Carry-Over Rules"


def test_multiple_uploads_and_same_filename_no_overwrite(tmp_path: Path) -> None:
    """Multiple TXT/PDF uploads persist cleanly and identical filenames do not overwrite."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    res1 = service.ingest_bytes(
        "policy.txt",
        b"# Overview\nRemote work allowed 2 days per week.",
        _default_meta(title="Remote Policy v1", version="1.0", doc_id="DOC-V1"),
    )
    res2 = service.ingest_bytes(
        "policy.txt",
        b"# Overview\nRemote work allowed 3 days per week.",
        _default_meta(
            title="Remote Policy v2",
            version="2.0",
            superseded_doc_id="DOC-V1",
            doc_id="DOC-V2",
        ),
    )
    res3 = service.ingest_bytes(
        "security.pdf",
        _build_pdf_bytes(["SECTION 1: MFA\nMFA is mandatory for VPN login."]),
        _default_meta(title="VPN MFA Policy", version="1.0"),
    )

    assert res1.status == "success"
    assert res2.status == "success"
    assert res3.status == "success"
    assert res1.stored_path != res2.stored_path
    assert res1.stored_path.exists() and res2.stored_path.exists()
    assert b"2 days" in res1.stored_path.read_bytes()
    assert b"3 days" in res2.stored_path.read_bytes()

    all_docs = repo.list_documents()
    assert len(all_docs) == 3
    v2 = repo.get_document("DOC-V2")
    assert v2 is not None and v2["superseded_doc_id"] == "DOC-V1"


def test_duplicate_sha256_detection_even_with_renamed_file(tmp_path: Path) -> None:
    """Uploading identical file content under a different filename is flagged as duplicate."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    payload = b"# Travel Policy\nEconomy flights required for trips under 6 hours."
    first = service.ingest_bytes("travel_v1.txt", payload, _default_meta(title="Travel Policy"))
    second = service.ingest_bytes(
        "travel_copy.txt", payload, _default_meta(title="Travel Policy Copy")
    )

    assert first.status == "success"
    assert second.status == "duplicate"
    assert second.doc_id == first.doc_id
    assert len(repo.list_documents()) == 1


def test_metadata_validation_dates_and_supersession(tmp_path: Path) -> None:
    """Validate invalid date ranges, bad formats, missing supersession targets, and self-links."""
    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    bad_range = service.ingest_bytes(
        "bad_dates.txt",
        b"Valid content here.",
        _default_meta(effective_start_date="2025-06-01", effective_end_date="2025-01-01"),
    )
    bad_format = service.ingest_bytes(
        "bad_fmt.txt",
        b"Valid content here.",
        _default_meta(effective_start_date="01-06-2025"),
    )
    missing_parent = service.ingest_bytes(
        "missing_sup.txt",
        b"Valid content here.",
        _default_meta(superseded_doc_id="DOC-DOES-NOT-EXIST"),
    )
    self_sup = service.ingest_bytes(
        "self_sup.txt",
        b"Valid content here.",
        _default_meta(doc_id="DOC-SELF", superseded_doc_id="DOC-SELF"),
    )

    assert bad_range.status == "error" and "earlier than start date" in bad_range.message
    assert bad_format.status == "error" and "YYYY-MM-DD" in bad_format.message
    assert missing_parent.status == "error" and "does not exist" in missing_parent.message
    assert self_sup.status == "error" and "cannot supersede itself" in self_sup.message
    assert len(repo.list_documents()) == 0


def test_empty_corrupted_scanned_and_unsupported_files(tmp_path: Path) -> None:
    """Gracefully reject empty, whitespace-only, corrupted, scanned PDF, oversized, and bad types."""
    settings = _make_settings(tmp_path, max_upload_mb=1)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    empty_txt = service.ingest_bytes("empty.txt", b"", _default_meta())
    ws_txt = service.ingest_bytes("blank.txt", b"   \n\t  ", _default_meta())
    binary_txt = service.ingest_bytes("fake.txt", b"\x00\x01\x02binary", _default_meta())
    corrupt_pdf = service.ingest_bytes("broken.pdf", b"%PDF-1.4\ncorrupted-bytes", _default_meta())
    scanned_pdf = service.ingest_bytes("scanned.pdf", _build_pdf_bytes([""]), _default_meta())
    unsupported = service.ingest_bytes("notes.docx", b"PK\x03\x04...", _default_meta())
    oversized = service.ingest_bytes("huge.txt", b"A" * (1024 * 1024 + 10), _default_meta())

    assert empty_txt.status == "error" and "empty" in empty_txt.message.lower()
    assert ws_txt.status == "error" and "no readable text" in ws_txt.message.lower()
    assert binary_txt.status == "error" and "binary" in binary_txt.message.lower()
    assert corrupt_pdf.status == "error" and "corrupted" in corrupt_pdf.message.lower()
    assert scanned_pdf.status == "error" and "scanned" in scanned_pdf.message.lower()
    assert unsupported.status == "error" and "unsupported" in unsupported.message.lower()
    assert oversized.status == "error" and "limit" in oversized.message.lower()
    assert len(repo.list_documents()) == 0


def test_unsafe_filenames_are_sanitized(tmp_path: Path) -> None:
    """Path traversal and unsafe filename characters are neutralized safely."""
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename(r"C:\secret\..\my <policy>:v1?.PDF") == "my_policy_v1.pdf"

    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)

    result = service.ingest_bytes(
        "../../evil\\..\\hr_policy?.txt",
        b"1. Scope\nApplies to all staff.",
        _default_meta(title="Sanitized Policy"),
    )
    assert result.status == "success"
    assert result.stored_path is not None
    assert result.stored_path.parent.resolve() == settings.raw_data_dir.resolve()
    assert ".." not in result.stored_path.name


def test_repository_crud_operations(tmp_path: Path) -> None:
    """Verify parameterized SQLite CRUD: create, read, filter, update, duplicate guard, delete."""
    repo = DocumentRepository(tmp_path / "crud.db")
    record = DocumentRecord(
        doc_id="DOC-CRUD1",
        title="Original Title",
        original_filename="orig.txt",
        stored_filename="DOC-CRUD1_orig.txt",
        stored_path="raw/DOC-CRUD1_orig.txt",
        file_type="txt",
        file_size_bytes=25,
        category="SOP",
        version="1.0",
        effective_start_date=None,
        effective_end_date=None,
        approval_status="Draft",
        source_authority="Engineering",
        applicable_scope="Engineering",
        superseded_doc_id=None,
        upload_timestamp="2026-12-07T08:00:00+00:00",
        sha256_hash="a" * 64,
        page_count=1,
        full_text="Step 1: Verify backups.",
    )
    pages = [DocumentPageRecord(page_number=1, section_heading=None, page_text="Step 1: Verify backups.")]

    repo.create_document(record, pages)
    assert repo.get_document("DOC-CRUD1")["approval_status"] == "Draft"
    assert len(repo.list_documents(category="SOP", approval_status="Draft")) == 1

    # Duplicate hash insert must raise DuplicateDocumentError
    with pytest.raises(DuplicateDocumentError):
        repo.create_document(record, pages)

    # Update whitelisted metadata
    repo.update_document_metadata("DOC-CRUD1", approval_status="Approved", version="1.1")
    updated = repo.get_document("DOC-CRUD1")
    assert updated["approval_status"] == "Approved"
    assert updated["version"] == "1.1"

    # Disallowed column updates must fail
    with pytest.raises(ValueError):
        repo.update_document_metadata("DOC-CRUD1", sha256_hash="b" * 64)

    with pytest.raises(DocumentNotFoundError):
        repo.update_document_metadata("DOC-MISSING", title="Nope")

    assert repo.delete_document("DOC-CRUD1") is True
    assert repo.get_document("DOC-CRUD1") is None
    assert repo.get_document_pages("DOC-CRUD1") == []


def test_streamlit_ui_renders_upload_and_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify the Streamlit Phase 3 UI renders both tabs and previews a stored document."""
    from streamlit.testing.v1 import AppTest

    settings = _make_settings(tmp_path)
    repo = DocumentRepository(settings.sqlite_db_path)
    service = IngestionService(settings, repo)
    service.ingest_bytes(
        "ui_sample.txt",
        b"1. Overview\nEmployees receive 18 days of paid leave.",
        _default_meta(title="UI Sample Policy"),
    )

    monkeypatch.setenv("SQLITE_DB_PATH", str(settings.sqlite_db_path))
    monkeypatch.setenv("RAW_DATA_DIR", str(settings.raw_data_dir))

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app = AppTest.from_file(str(app_path)).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Document Management").run()
    assert not app.exception
    assert len(app.tabs) == 2
    assert any("KnowledgeDecay AI" in m.value for m in app.markdown)
    assert len(app.dataframe) == 1
    assert "18 days of paid leave" in app.text_area[0].value
