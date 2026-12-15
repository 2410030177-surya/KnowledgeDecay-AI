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
class DocumentChunkRecord:
    """Chunk of extracted page text persisted in SQLite and mapped to FAISS via faiss_id."""

    chunk_id: str
    doc_id: str
    page_number: int
    section_heading: str | None
    chunk_index: int
    chunk_text: str
    chunk_hash: str

    @property
    def char_count(self) -> int:
        return len(self.chunk_text)


@dataclass(frozen=True)
class ContradictionFindingRecord:
    """One NLI-detected potential conflict between two chunks from different documents."""

    finding_id: str
    pair_key: str
    doc_id_a: str
    doc_id_b: str
    chunk_id_a: str
    chunk_id_b: str
    page_number_a: int
    page_number_b: int
    section_a: str | None
    section_b: str | None
    passage_a: str
    passage_b: str
    nli_label: str
    contradiction_prob: float
    entailment_prob: float
    neutral_prob: float
    similarity_score: float
    conflict_category: str
    review_reason: str
    review_status: str
    detected_at: str


@dataclass(frozen=True)
class DuplicateFindingRecord:
    """One exact or semantic duplicate finding preserved with source evidence."""

    finding_id: str
    pair_key: str
    finding_type: str
    doc_id_a: str
    doc_id_b: str
    chunk_id_a: str | None
    chunk_id_b: str | None
    page_number_a: int
    page_number_b: int
    section_a: str | None
    section_b: str | None
    passage_a: str
    passage_b: str
    similarity_score: float
    nli_label: str | None
    entailment_prob: float | None
    contradiction_prob: float | None
    metadata_summary: str
    detection_reason: str
    review_status: str
    detected_at: str


@dataclass(frozen=True)
class OutdatedFindingRecord:
    """One potentially outdated active statement or unresolved policy conflict."""

    finding_id: str
    pair_key: str
    finding_type: str
    outdated_doc_id: str
    authoritative_doc_id: str
    outdated_chunk_id: str | None
    authoritative_chunk_id: str | None
    outdated_page_number: int
    authoritative_page_number: int
    outdated_section: str | None
    authoritative_section: str | None
    outdated_passage: str
    authoritative_passage: str
    similarity_score: float
    contradiction_prob: float | None
    nli_label: str | None
    metadata_summary: str
    detection_reason: str
    reference_date: str
    review_status: str
    detected_at: str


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


# Metadata columns whose change invalidates previously scanned contradiction categories.
CONFLICT_RELEVANT_METADATA_COLUMNS = frozenset(
    {
        "effective_start_date",
        "effective_end_date",
        "approval_status",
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
            # Clear stale contradiction findings whenever conflict-relevant metadata changes.
            if set(updates.keys()) & CONFLICT_RELEVANT_METADATA_COLUMNS:
                conn.execute(
                    "DELETE FROM contradiction_findings WHERE doc_id_a = ? OR doc_id_b = ?",
                    (doc_id, doc_id),
                )
            # Clear stale duplicate and outdated findings referencing this document.
            conn.execute(
                "DELETE FROM duplicate_findings WHERE doc_id_a = ? OR doc_id_b = ?",
                (doc_id, doc_id),
            )
            conn.execute(
                "DELETE FROM outdated_findings WHERE outdated_doc_id = ? OR authoritative_doc_id = ?",
                (doc_id, doc_id),
            )
        return True

    def delete_document(self, doc_id: str) -> bool:
        """Explicitly delete a document record and its cascaded pages and chunks."""
        with get_connection(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cursor.rowcount > 0

    def save_document_chunks(
        self,
        doc_id: str,
        chunks: list[DocumentChunkRecord],
        replace_existing: bool = False,
    ) -> list[int]:
        """Store chunks for a document in SQLite and return assigned faiss_id integers.

        If chunks already exist and replace_existing is False, returns existing
        faiss_ids without duplicating rows.
        """
        existing = self.get_document_chunks(doc_id)
        if existing and not replace_existing:
            return [int(row["faiss_id"]) for row in existing]

        insert_sql = """
            INSERT INTO document_chunks (
                chunk_id, doc_id, page_number, section_heading,
                chunk_index, chunk_text, char_count, chunk_hash, indexed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)
        """
        with get_connection(self.db_path) as conn:
            if replace_existing and existing:
                conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
                conn.execute(
                    "DELETE FROM duplicate_findings WHERE doc_id_a = ? OR doc_id_b = ?",
                    (doc_id, doc_id),
                )
                conn.execute(
                    "DELETE FROM outdated_findings WHERE outdated_doc_id = ? OR authoritative_doc_id = ?",
                    (doc_id, doc_id),
                )
            for chunk in chunks:
                conn.execute(
                    insert_sql,
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.page_number,
                        chunk.section_heading,
                        chunk.chunk_index,
                        chunk.chunk_text,
                        chunk.char_count,
                        chunk.chunk_hash,
                    ),
                )

        saved = self.get_document_chunks(doc_id)
        return [int(row["faiss_id"]) for row in saved]

    def get_document_chunks(self, doc_id: str) -> list[dict[str, Any]]:
        """Return ordered chunks for a document."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT faiss_id, chunk_id, doc_id, page_number, section_heading,
                       chunk_index, chunk_text, char_count, chunk_hash, indexed_at
                FROM document_chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_unindexed_chunks(self) -> list[dict[str, Any]]:
        """Return all chunks not yet marked as indexed in FAISS."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT faiss_id, chunk_id, doc_id, page_number, section_heading,
                       chunk_index, chunk_text, char_count, chunk_hash, indexed_at
                FROM document_chunks
                WHERE indexed_at IS NULL
                ORDER BY faiss_id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_indexed_chunks(self) -> list[dict[str, Any]]:
        """Return all chunks currently marked as indexed in FAISS."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT faiss_id, chunk_id, doc_id, page_number, section_heading,
                       chunk_index, chunk_text, char_count, chunk_hash, indexed_at
                FROM document_chunks
                WHERE indexed_at IS NOT NULL
                ORDER BY faiss_id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_chunks_indexed(self, faiss_ids: list[int], timestamp: str) -> None:
        """Record indexing timestamp for the given FAISS vector IDs."""
        if not faiss_ids:
            return
        placeholders = ", ".join("?" for _ in faiss_ids)
        with get_connection(self.db_path) as conn:
            conn.execute(
                f"UPDATE document_chunks SET indexed_at = ? WHERE faiss_id IN ({placeholders})",
                [timestamp, *faiss_ids],
            )

    def clear_all_indexed_flags(self) -> None:
        """Reset indexed_at to NULL across all chunks before a full index rebuild."""
        with get_connection(self.db_path) as conn:
            conn.execute("UPDATE document_chunks SET indexed_at = NULL")

    def get_chunks_by_faiss_ids(self, faiss_ids: list[int]) -> dict[int, dict[str, Any]]:
        """Fetch chunk text and parent document metadata keyed by faiss_id."""
        if not faiss_ids:
            return {}
        placeholders = ", ".join("?" for _ in faiss_ids)
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT c.faiss_id, c.chunk_id, c.doc_id, c.page_number, c.section_heading,
                       c.chunk_index, c.chunk_text, c.char_count, c.indexed_at,
                       d.title AS doc_title, d.original_filename, d.category,
                       d.version, d.approval_status, d.effective_start_date,
                       d.effective_end_date, d.source_authority, d.applicable_scope,
                       d.superseded_doc_id, d.category
                FROM document_chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.faiss_id IN ({placeholders})
                """,
                faiss_ids,
            ).fetchall()
        return {int(row["faiss_id"]): dict(row) for row in rows}

    def get_indexing_stats(self) -> dict[str, int]:
        """Return high-level document and chunk indexing counts from SQLite."""
        with get_connection(self.db_path) as conn:
            total_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunked_docs = conn.execute(
                "SELECT COUNT(DISTINCT doc_id) FROM document_chunks"
            ).fetchone()[0]
            indexed_docs = conn.execute(
                "SELECT COUNT(DISTINCT doc_id) FROM document_chunks WHERE indexed_at IS NOT NULL"
            ).fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            indexed_chunks = conn.execute(
                "SELECT COUNT(*) FROM document_chunks WHERE indexed_at IS NOT NULL"
            ).fetchone()[0]
        return {
            "total_documents": int(total_docs),
            "chunked_documents": int(chunked_docs),
            "indexed_documents": int(indexed_docs),
            "total_chunks": int(total_chunks),
            "indexed_chunks": int(indexed_chunks),
            "unindexed_chunks": int(total_chunks - indexed_chunks),
        }

    def get_all_indexed_chunks_with_docs(self) -> list[dict[str, Any]]:
        """Return all indexed chunks joined with parent document metadata."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT c.faiss_id, c.chunk_id, c.doc_id, c.page_number, c.section_heading,
                       c.chunk_index, c.chunk_text, c.char_count,
                       d.title AS doc_title, d.category, d.version, d.approval_status,
                       d.effective_start_date, d.effective_end_date,
                       d.source_authority, d.applicable_scope, d.superseded_doc_id
                FROM document_chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.indexed_at IS NOT NULL
                ORDER BY c.faiss_id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_existing_finding_pair_keys(self) -> set[str]:
        """Return canonical pair_keys already stored in contradiction_findings."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute("SELECT pair_key FROM contradiction_findings").fetchall()
        return {str(row["pair_key"]) for row in rows}

    def save_contradiction_findings(self, findings: list[ContradictionFindingRecord]) -> int:
        """Insert new contradiction findings without duplicating existing pair_keys."""
        if not findings:
            return 0
        insert_sql = """
            INSERT OR IGNORE INTO contradiction_findings (
                finding_id, pair_key, doc_id_a, doc_id_b, chunk_id_a, chunk_id_b,
                page_number_a, page_number_b, section_a, section_b,
                passage_a, passage_b, nli_label, contradiction_prob,
                entailment_prob, neutral_prob, similarity_score,
                conflict_category, review_reason, review_status, detected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        inserted = 0
        with get_connection(self.db_path) as conn:
            for item in findings:
                cur = conn.execute(
                    insert_sql,
                    (
                        item.finding_id,
                        item.pair_key,
                        item.doc_id_a,
                        item.doc_id_b,
                        item.chunk_id_a,
                        item.chunk_id_b,
                        item.page_number_a,
                        item.page_number_b,
                        item.section_a,
                        item.section_b,
                        item.passage_a,
                        item.passage_b,
                        item.nli_label,
                        item.contradiction_prob,
                        item.entailment_prob,
                        item.neutral_prob,
                        item.similarity_score,
                        item.conflict_category,
                        item.review_reason,
                        item.review_status,
                        item.detected_at,
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def list_contradiction_findings(
        self,
        review_status: str | None = None,
        conflict_category: str | None = None,
    ) -> list[dict[str, Any]]:
        """List stored contradiction findings joined with both document titles and metadata."""
        query = """
            SELECT f.*,
                   da.title AS doc_title_a, da.version AS version_a,
                   da.approval_status AS status_a, da.applicable_scope AS scope_a,
                   da.effective_start_date AS start_date_a, da.effective_end_date AS end_date_a,
                   db.title AS doc_title_b, db.version AS version_b,
                   db.approval_status AS status_b, db.applicable_scope AS scope_b,
                   db.effective_start_date AS start_date_b, db.effective_end_date AS end_date_b
            FROM contradiction_findings f
            INNER JOIN documents da ON f.doc_id_a = da.doc_id
            INNER JOIN documents db ON f.doc_id_b = db.doc_id
        """
        clauses: list[str] = []
        params: list[Any] = []
        if review_status:
            clauses.append("f.review_status = ?")
            params.append(review_status)
        if conflict_category:
            clauses.append("f.conflict_category = ?")
            params.append(conflict_category)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY f.contradiction_prob DESC, f.detected_at DESC"

        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def clear_contradiction_findings(self) -> int:
        """Delete all rows in contradiction_findings (used when explicitly rebuilding scans)."""
        with get_connection(self.db_path) as conn:
            cur = conn.execute("DELETE FROM contradiction_findings")
            return int(cur.rowcount)

    def get_scan_state(self, state_key: str) -> str | None:
        """Retrieve a persisted scan configuration string from scan_state."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT state_value FROM scan_state WHERE state_key = ?",
                (state_key,),
            ).fetchone()
        return str(row["state_value"]) if row is not None else None

    def set_scan_state(self, state_key: str, state_value: str, updated_at: str) -> None:
        """Persist or update a scan configuration string in scan_state."""
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO scan_state (state_key, state_value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(state_key) DO UPDATE SET
                    state_value = excluded.state_value,
                    updated_at = excluded.updated_at
                """,
                (state_key, state_value, updated_at),
            )

    def get_all_pages_with_docs(self) -> list[dict[str, Any]]:
        """Return all stored document pages joined with parent document metadata."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT p.doc_id, p.page_number, p.section_heading, p.page_text, p.char_count,
                       d.title AS doc_title, d.category, d.version, d.approval_status,
                       d.effective_start_date, d.effective_end_date,
                       d.source_authority, d.applicable_scope, d.superseded_doc_id,
                       d.sha256_hash
                FROM document_pages p
                INNER JOIN documents d ON p.doc_id = d.doc_id
                ORDER BY p.doc_id ASC, p.page_number ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_all_chunks_with_hash_and_docs(self) -> list[dict[str, Any]]:
        """Return all stored document chunks (indexed or unindexed) with chunk_hash and metadata."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT c.faiss_id, c.chunk_id, c.doc_id, c.page_number, c.section_heading,
                       c.chunk_index, c.chunk_text, c.chunk_hash, c.indexed_at,
                       d.title AS doc_title, d.category, d.version, d.approval_status,
                       d.effective_start_date, d.effective_end_date,
                       d.source_authority, d.applicable_scope, d.superseded_doc_id
                FROM document_chunks c
                INNER JOIN documents d ON c.doc_id = d.doc_id
                ORDER BY c.faiss_id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def get_existing_duplicate_pair_keys(self) -> set[str]:
        """Return canonical pair_keys already stored in duplicate_findings."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute("SELECT pair_key FROM duplicate_findings").fetchall()
        return {str(row["pair_key"]) for row in rows}

    def save_duplicate_findings(self, findings: list[DuplicateFindingRecord]) -> int:
        """Insert new duplicate findings without duplicating existing pair_keys."""
        if not findings:
            return 0
        insert_sql = """
            INSERT OR IGNORE INTO duplicate_findings (
                finding_id, pair_key, finding_type, doc_id_a, doc_id_b,
                chunk_id_a, chunk_id_b, page_number_a, page_number_b,
                section_a, section_b, passage_a, passage_b,
                similarity_score, nli_label, entailment_prob, contradiction_prob,
                metadata_summary, detection_reason, review_status, detected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        inserted = 0
        with get_connection(self.db_path) as conn:
            for item in findings:
                cur = conn.execute(
                    insert_sql,
                    (
                        item.finding_id,
                        item.pair_key,
                        item.finding_type,
                        item.doc_id_a,
                        item.doc_id_b,
                        item.chunk_id_a,
                        item.chunk_id_b,
                        item.page_number_a,
                        item.page_number_b,
                        item.section_a,
                        item.section_b,
                        item.passage_a,
                        item.passage_b,
                        item.similarity_score,
                        item.nli_label,
                        item.entailment_prob,
                        item.contradiction_prob,
                        item.metadata_summary,
                        item.detection_reason,
                        item.review_status,
                        item.detected_at,
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def list_duplicate_findings(self, finding_type: str | None = None) -> list[dict[str, Any]]:
        """List stored duplicate findings joined with both document titles and metadata."""
        query = """
            SELECT f.*,
                   da.title AS doc_title_a, da.version AS version_a,
                   da.approval_status AS status_a, da.applicable_scope AS scope_a,
                   da.source_authority AS authority_a,
                   db.title AS doc_title_b, db.version AS version_b,
                   db.approval_status AS status_b, db.applicable_scope AS scope_b,
                   db.source_authority AS authority_b
            FROM duplicate_findings f
            INNER JOIN documents da ON f.doc_id_a = da.doc_id
            INNER JOIN documents db ON f.doc_id_b = db.doc_id
        """
        params: list[Any] = []
        if finding_type:
            query += " WHERE f.finding_type = ?"
            params.append(finding_type)
        query += " ORDER BY f.similarity_score DESC, f.detected_at DESC"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def clear_duplicate_findings(self) -> int:
        """Delete all rows in duplicate_findings."""
        with get_connection(self.db_path) as conn:
            cur = conn.execute("DELETE FROM duplicate_findings")
            return int(cur.rowcount)

    def get_existing_outdated_pair_keys(self) -> set[str]:
        """Return canonical pair_keys already stored in outdated_findings."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute("SELECT pair_key FROM outdated_findings").fetchall()
        return {str(row["pair_key"]) for row in rows}

    def save_outdated_findings(self, findings: list[OutdatedFindingRecord]) -> int:
        """Insert new outdated findings without duplicating existing pair_keys."""
        if not findings:
            return 0
        insert_sql = """
            INSERT OR IGNORE INTO outdated_findings (
                finding_id, pair_key, finding_type,
                outdated_doc_id, authoritative_doc_id,
                outdated_chunk_id, authoritative_chunk_id,
                outdated_page_number, authoritative_page_number,
                outdated_section, authoritative_section,
                outdated_passage, authoritative_passage,
                similarity_score, contradiction_prob, nli_label,
                metadata_summary, detection_reason, reference_date,
                review_status, detected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        inserted = 0
        with get_connection(self.db_path) as conn:
            for item in findings:
                cur = conn.execute(
                    insert_sql,
                    (
                        item.finding_id,
                        item.pair_key,
                        item.finding_type,
                        item.outdated_doc_id,
                        item.authoritative_doc_id,
                        item.outdated_chunk_id,
                        item.authoritative_chunk_id,
                        item.outdated_page_number,
                        item.authoritative_page_number,
                        item.outdated_section,
                        item.authoritative_section,
                        item.outdated_passage,
                        item.authoritative_passage,
                        item.similarity_score,
                        item.contradiction_prob,
                        item.nli_label,
                        item.metadata_summary,
                        item.detection_reason,
                        item.reference_date,
                        item.review_status,
                        item.detected_at,
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def list_outdated_findings(self, finding_type: str | None = None) -> list[dict[str, Any]]:
        """List stored outdated findings joined with both document titles and metadata."""
        query = """
            SELECT f.*,
                   do.title AS outdated_doc_title, do.version AS outdated_version,
                   do.approval_status AS outdated_status, do.applicable_scope AS outdated_scope,
                   do.source_authority AS outdated_authority,
                   do.effective_start_date AS outdated_start_date,
                   do.effective_end_date AS outdated_end_date,
                   da.title AS authoritative_doc_title, da.version AS authoritative_version,
                   da.approval_status AS authoritative_status, da.applicable_scope AS authoritative_scope,
                   da.source_authority AS authoritative_authority,
                   da.effective_start_date AS authoritative_start_date,
                   da.effective_end_date AS authoritative_end_date
            FROM outdated_findings f
            INNER JOIN documents do ON f.outdated_doc_id = do.doc_id
            INNER JOIN documents da ON f.authoritative_doc_id = da.doc_id
        """
        params: list[Any] = []
        if finding_type:
            query += " WHERE f.finding_type = ?"
            params.append(finding_type)
        query += " ORDER BY f.detected_at DESC, f.similarity_score DESC"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def clear_outdated_findings(self) -> int:
        """Delete all rows in outdated_findings."""
        with get_connection(self.db_path) as conn:
            cur = conn.execute("DELETE FROM outdated_findings")
            return int(cur.rowcount)
