"""Parameterized SQLite CRUD repository for KnowledgeDecay AI documents."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.db.schema import get_connection, init_db


class DuplicateDocumentError(Exception):
    """Raised when an uploaded file matches an existing SHA-256 hash."""

    def __init__(self, message: str, existing_doc_id: str | None = None) -> None:
        super().__init__(message)
        self.existing_doc_id = existing_doc_id


class DocumentNotFoundError(Exception):
    """Raised when a requested document ID does not exist in SQLite."""


@dataclass(frozen=True)
class DocumentPageRecord:
    """Extracted text for one document page, preserved for future citations."""

    page_number: int
    section_heading: str | None
    page_text: str

    @property
    def char_count(self) -> int:
        return len(self.page_text)


@dataclass(frozen=True)
class DocumentRecord:
    """Complete document metadata and extracted text stored in SQLite."""

    doc_id: str
    title: str
    original_filename: str
    stored_filename: str
    stored_path: str
    file_type: str
    file_size_bytes: int
    category: str
    version: str
    effective_start_date: str | None
    effective_end_date: str | None
    approval_status: str
    source_authority: str
    applicable_scope: str
    superseded_doc_id: str | None
    upload_timestamp: str
    sha256_hash: str
    page_count: int
    full_text: str


# Only these metadata columns may be modified after initial ingestion.
UPDATABLE_METADATA_COLUMNS = frozenset(
    {
        "title",
        "category",
        "version",
        "effective_start_date",
        "effective_end_date",
        "approval_status",
        "source_authority",
        "applicable_scope",
        "superseded_doc_id",
    }
)


class DocumentRepository:
    """Simple SQLite repository providing safe, parameterized CRUD operations."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(self.db_path)

    def create_document(
        self,
        document: DocumentRecord,
        pages: list[DocumentPageRecord],
    ) -> str:
        """Insert a new document and its extracted pages inside one transaction.

        Never overwrites an existing document; raises DuplicateDocumentError if
        the SHA-256 hash already exists in the database.
        """
        existing = self.get_document_by_hash(document.sha256_hash)
        if existing is not None:
            raise DuplicateDocumentError(
                f"Identical file already exists as '{existing['doc_id']}' ({existing['title']}).",
                existing_doc_id=existing["doc_id"],
            )

        insert_doc_sql = """
            INSERT INTO documents (
                doc_id, title, original_filename, stored_filename, stored_path,
                file_type, file_size_bytes, category, version,
                effective_start_date, effective_end_date, approval_status,
                source_authority, applicable_scope, superseded_doc_id,
                upload_timestamp, sha256_hash, page_count, full_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        insert_page_sql = """
            INSERT INTO document_pages (
                doc_id, page_number, section_heading, page_text, char_count
            ) VALUES (?, ?, ?, ?, ?)
        """

        try:
            with get_connection(self.db_path) as conn:
                conn.execute(
                    insert_doc_sql,
                    (
                        document.doc_id,
                        document.title,
                        document.original_filename,
                        document.stored_filename,
                        document.stored_path,
                        document.file_type,
                        document.file_size_bytes,
                        document.category,
                        document.version,
                        document.effective_start_date,
                        document.effective_end_date,
                        document.approval_status,
                        document.source_authority,
                        document.applicable_scope,
                        document.superseded_doc_id,
                        document.upload_timestamp,
                        document.sha256_hash,
                        document.page_count,
                        document.full_text,
                    ),
                )
                conn.executemany(
                    insert_page_sql,
                    [
                        (
                            document.doc_id,
                            page.page_number,
                            page.section_heading,
                            page.page_text,
                            page.char_count,
                        )
                        for page in pages
                    ],
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateDocumentError(
                f"Could not insert document '{document.doc_id}': {exc}"
            ) from exc

        return document.doc_id

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        """Fetch a single document record by doc_id, or None if missing."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_document_by_hash(self, sha256_hash: str) -> dict[str, Any] | None:
        """Fetch an existing document matching the given SHA-256 file hash."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256_hash = ?",
                (sha256_hash,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_documents(
        self,
        category: str | None = None,
        approval_status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return document metadata summaries ordered by newest upload first."""
        query = """
            SELECT doc_id, title, original_filename, stored_filename, stored_path,
                   file_type, file_size_bytes, category, version,
                   effective_start_date, effective_end_date, approval_status,
                   source_authority, applicable_scope, superseded_doc_id,
                   upload_timestamp, sha256_hash, page_count
            FROM documents
        """
        conditions: list[str] = []
        params: list[Any] = []

        if category:
            conditions.append("category = ?")
            params.append(category)
        if approval_status:
            conditions.append("approval_status = ?")
            params.append(approval_status)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY upload_timestamp DESC"

        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_document_pages(self, doc_id: str) -> list[dict[str, Any]]:
        """Return ordered page-level extracted text and section headings for a document."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT page_number, section_heading, page_text, char_count
                FROM document_pages
                WHERE doc_id = ?
                ORDER BY page_number ASC
                """,
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def update_document_metadata(self, doc_id: str, **updates: Any) -> bool:
        """Update whitelisted metadata fields for an existing document."""
        if not updates:
            return False

        invalid_cols = set(updates.keys()) - UPDATABLE_METADATA_COLUMNS
        if invalid_cols:
            raise ValueError(f"Unsupported metadata columns for update: {sorted(invalid_cols)}")

        existing = self.get_document(doc_id)
        if existing is None:
            raise DocumentNotFoundError(f"Document '{doc_id}' was not found.")

        assignments = ", ".join(f"{col} = ?" for col in updates.keys())
        values = list(updates.values()) + [doc_id]

        with get_connection(self.db_path) as conn:
            conn.execute(f"UPDATE documents SET {assignments} WHERE doc_id = ?", values)
        return True

    def delete_document(self, doc_id: str) -> bool:
        """Explicitly delete a document record and its cascaded pages."""
        with get_connection(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cursor.rowcount > 0
