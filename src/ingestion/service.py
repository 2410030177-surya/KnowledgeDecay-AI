"""Document ingestion service coordinating validation, storage, extraction, and SQLite."""

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from config.settings import Settings
from src.db.repository import (
    DocumentPageRecord,
    DocumentRecord,
    DocumentRepository,
    DuplicateDocumentError,
)
from src.ingestion.extractor import (
    ScannedPDFError,
    TextExtractionError,
    extract_pdf_pages,
    extract_txt_pages,
)
from src.ingestion.validators import (
    DocumentMetadataInput,
    DocumentValidationError,
    compute_sha256,
    validate_metadata,
    validate_upload_file,
)


@dataclass(frozen=True)
class IngestionResult:
    """Outcome summary returned after ingesting one uploaded document."""

    status: str  # "success", "duplicate", or "error"
    original_filename: str
    message: str
    doc_id: str | None = None
    stored_path: Path | None = None
    page_count: int = 0
    sha256_hash: str | None = None


def _generate_doc_id() -> str:
    """Generate a short, readable unique document ID."""
    return f"DOC-{uuid.uuid4().hex[:8].upper()}"


class IngestionService:
    """Coordinates safe document uploading, text extraction, and SQLite persistence."""

    def __init__(self, settings: Settings, repository: DocumentRepository) -> None:
        self.settings = settings
        self.repository = repository
        self.settings.raw_data_dir.mkdir(parents=True, exist_ok=True)

    def ingest_bytes(
        self,
        original_filename: str,
        file_bytes: bytes,
        metadata: DocumentMetadataInput,
    ) -> IngestionResult:
        """Validate, hash-check, extract text, store raw file, and persist in SQLite."""
        try:
            safe_name, file_type = validate_upload_file(
                original_filename=original_filename,
                file_bytes=file_bytes,
                allowed_extensions=self.settings.allowed_extensions,
                max_upload_bytes=self.settings.max_upload_bytes,
            )
        except DocumentValidationError as exc:
            return IngestionResult(
                status="error",
                original_filename=original_filename,
                message=str(exc),
            )

        sha256_hash = compute_sha256(file_bytes)

        # Check for exact duplicate content before writing anything to disk.
        existing = self.repository.get_document_by_hash(sha256_hash)
        if existing is not None:
            return IngestionResult(
                status="duplicate",
                original_filename=original_filename,
                doc_id=existing["doc_id"],
                sha256_hash=sha256_hash,
                message=(
                    f"Duplicate file detected: '{original_filename}' matches existing document "
                    f"'{existing['doc_id']}' ({existing['title']}). Existing file preserved."
                ),
            )

        existing_ids = {doc["doc_id"] for doc in self.repository.list_documents()}
        doc_id = metadata.doc_id.strip() if metadata.doc_id else _generate_doc_id()
        if doc_id in existing_ids:
            return IngestionResult(
                status="error",
                original_filename=original_filename,
                message=f"Document ID '{doc_id}' already exists. Existing records cannot be overwritten.",
            )

        candidate_meta = DocumentMetadataInput(
            title=metadata.title,
            category=metadata.category,
            version=metadata.version,
            approval_status=metadata.approval_status,
            source_authority=metadata.source_authority,
            applicable_scope=metadata.applicable_scope,
            effective_start_date=metadata.effective_start_date,
            effective_end_date=metadata.effective_end_date,
            superseded_doc_id=metadata.superseded_doc_id,
            doc_id=doc_id,
        )

        try:
            validated_meta = validate_metadata(candidate_meta, existing_doc_ids=existing_ids)
        except DocumentValidationError as exc:
            return IngestionResult(
                status="error",
                original_filename=original_filename,
                message=str(exc),
            )

        # Extract text before writing raw bytes to disk so failed files leave no orphan files.
        try:
            pages: list[DocumentPageRecord] = (
                extract_pdf_pages(file_bytes)
                if file_type == "pdf"
                else extract_txt_pages(file_bytes)
            )
        except (ScannedPDFError, TextExtractionError) as exc:
            return IngestionResult(
                status="error",
                original_filename=original_filename,
                message=str(exc),
            )

        # Prefix with doc_id so two different files sharing the same filename never overwrite.
        stored_filename = f"{doc_id}_{safe_name}"
        raw_dir_resolved = self.settings.raw_data_dir.resolve()
        target_path = (raw_dir_resolved / stored_filename).resolve()
        if target_path.parent != raw_dir_resolved:
            return IngestionResult(
                status="error",
                original_filename=original_filename,
                message="Unsafe target storage path rejected.",
            )
        if target_path.exists():
            return IngestionResult(
                status="error",
                original_filename=original_filename,
                message=f"Target file '{stored_filename}' already exists; refusing to overwrite.",
            )

        target_path.write_bytes(file_bytes)

        # Store portable relative path when inside project root so DB stays clean.
        try:
            stored_rel_path = str(target_path.relative_to(self.settings.project_root))
        except ValueError:
            stored_rel_path = str(target_path)

        full_text = "\n\n".join(
            f"[Page {page.page_number}]\n{page.page_text}" if page.page_text else ""
            for page in pages
        ).strip()

        record = DocumentRecord(
            doc_id=doc_id,
            title=validated_meta.title,
            original_filename=original_filename,
            stored_filename=stored_filename,
            stored_path=stored_rel_path,
            file_type=file_type,
            file_size_bytes=len(file_bytes),
            category=validated_meta.category,
            version=validated_meta.version,
            effective_start_date=validated_meta.effective_start_date,
            effective_end_date=validated_meta.effective_end_date,
            approval_status=validated_meta.approval_status,
            source_authority=validated_meta.source_authority,
            applicable_scope=validated_meta.applicable_scope,
            superseded_doc_id=validated_meta.superseded_doc_id,
            upload_timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            sha256_hash=sha256_hash,
            page_count=len(pages),
            full_text=full_text,
        )

        try:
            self.repository.create_document(record, pages)
        except DuplicateDocumentError as exc:
            # Remove the newly written raw file if the DB insert failed due to duplicate race.
            if target_path.exists():
                target_path.unlink()
            return IngestionResult(
                status="duplicate",
                original_filename=original_filename,
                doc_id=exc.existing_doc_id,
                sha256_hash=sha256_hash,
                message=str(exc),
            )

        return IngestionResult(
            status="success",
            original_filename=original_filename,
            doc_id=doc_id,
            stored_path=target_path,
            page_count=len(pages),
            sha256_hash=sha256_hash,
            message=f"Uploaded '{original_filename}' as '{doc_id}' ({len(pages)} page(s)).",
        )
