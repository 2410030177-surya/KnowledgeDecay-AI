"""Parameterized SQLite CRUD repository for KnowledgeDecay AI documents."""

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.db.schema import get_connection, init_db


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


ALLOWED_CORRECTION_STATUSES = (
    "pending_review",
    "approved",
    "edited_and_approved",
    "rejected",
    "needs_manual_review",
    "stale",
)
ACTIVE_CORRECTION_STATUSES = (
    "pending_review",
    "approved",
    "edited_and_approved",
    "needs_manual_review",
)


class StaleCorrectionError(Exception):
    """Raised when a user tries to review or approve a stale correction suggestion."""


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
class CorrectionSuggestionRecord:
    """One AI-generated correction suggestion stored separately from original documents."""

    correction_id: str
    finding_type: str  # "outdated", "contradiction", "duplicate", or "graph_impact"
    finding_id: str
    evidence_fingerprint: str
    original_doc_id: str
    original_chunk_id: str | None
    original_page_number: int | None
    original_section: str | None
    original_passage: str
    suggested_correction: str
    explanation: str
    correction_reason: str
    supporting_citations_json: str
    evidence_doc_ids_json: str
    reference_date: str
    applicable_scope: str
    validation_warnings_json: str
    model_id: str
    review_status: str
    created_at: str
    updated_at: str
    edited_correction: str | None = None
    reviewer_label: str | None = None
    review_notes: str | None = None
    stale_reason: str | None = None
    reviewed_at: str | None = None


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
class CorrectionSuggestionRecord:
    """One AI-generated correction suggestion stored separately from original documents."""

    correction_id: str
    finding_type: str  # "outdated", "contradiction", "duplicate", or "graph_impact"
    finding_id: str
    evidence_fingerprint: str
    original_doc_id: str
    original_chunk_id: str | None
    original_page_number: int | None
    original_section: str | None
    original_passage: str
    suggested_correction: str
    explanation: str
    correction_reason: str
    supporting_citations_json: str
    evidence_doc_ids_json: str
    reference_date: str
    applicable_scope: str
    validation_warnings_json: str
    model_id: str
    review_status: str
    created_at: str
    updated_at: str
    edited_correction: str | None = None
    reviewer_label: str | None = None
    review_notes: str | None = None
    stale_reason: str | None = None
    reviewed_at: str | None = None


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
class CorrectionSuggestionRecord:
    """One AI-generated correction suggestion stored separately from original documents."""

    correction_id: str
    finding_type: str  # "outdated", "contradiction", "duplicate", or "graph_impact"
    finding_id: str
    evidence_fingerprint: str
    original_doc_id: str
    original_chunk_id: str | None
    original_page_number: int | None
    original_section: str | None
    original_passage: str
    suggested_correction: str
    explanation: str
    correction_reason: str
    supporting_citations_json: str
    evidence_doc_ids_json: str
    reference_date: str
    applicable_scope: str
    validation_warnings_json: str
    model_id: str
    review_status: str
    created_at: str
    updated_at: str
    edited_correction: str | None = None
    reviewer_label: str | None = None
    review_notes: str | None = None
    stale_reason: str | None = None
    reviewed_at: str | None = None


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
            changed_cols = ", ".join(sorted(updates.keys()))
            self._invalidate_doc_from_assessed_scan_states_in_conn(conn, doc_id)
            self._mark_corrections_stale_for_doc_in_conn(
                conn,
                doc_id=doc_id,
                stale_reason=f"Source or evidence document '{doc_id}' metadata updated ({changed_cols}).",
            )
        return True

    def delete_document(self, doc_id: str) -> bool:
        """Explicitly delete a document record and its cascaded pages/chunks while preserving audit history."""
        with get_connection(self.db_path) as conn:
            self._invalidate_doc_from_assessed_scan_states_in_conn(conn, doc_id)
            self._mark_corrections_stale_for_doc_in_conn(
                conn,
                doc_id=doc_id,
                stale_reason=f"Source or cited evidence document '{doc_id}' was deleted.",
            )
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
                self._invalidate_doc_from_assessed_scan_states_in_conn(conn, doc_id)
                self._mark_corrections_stale_for_doc_in_conn(
                    conn,
                    doc_id=doc_id,
                    stale_reason=f"Document '{doc_id}' chunks were replaced/reindexed.",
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

    @staticmethod
    def _invalidate_doc_from_assessed_scan_states_in_conn(
        conn: sqlite3.Connection,
        doc_id: str,
    ) -> None:
        """Remove a modified/reindexed/deleted doc_id from persisted scan coverage records."""
        for key in (
            "contradiction_assessed_docs",
            "duplicate_assessed_docs",
            "outdated_assessed_docs",
        ):
            row = conn.execute(
                "SELECT state_value, updated_at FROM scan_state WHERE state_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                continue
            try:
                parsed = json.loads(str(row["state_value"]))
            except json.JSONDecodeError:
                continue
            changed = False
            if isinstance(parsed, list) and doc_id in parsed:
                parsed = [d for d in parsed if d != doc_id]
                changed = True
            elif isinstance(parsed, dict) and doc_id in parsed.get("doc_ids", []):
                parsed["doc_ids"] = [d for d in parsed["doc_ids"] if d != doc_id]
                changed = True
            if changed:
                conn.execute(
                    "UPDATE scan_state SET state_value = ? WHERE state_key = ?",
                    (json.dumps(parsed), key),
                )

    def clear_contradiction_findings(self) -> int:
        """Delete all rows in contradiction_findings and mark linked active corrections stale."""
        with get_connection(self.db_path) as conn:
            self._mark_corrections_stale_by_finding_type_in_conn(
                conn,
                finding_type="contradiction",
                stale_reason="Contradiction findings were cleared or rebuilt.",
            )
            conn.execute(
                "DELETE FROM scan_state WHERE state_key IN ('contradiction_assessed_docs', 'contradiction_scan_config')"
            )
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
        """Delete all rows in duplicate_findings and mark linked active corrections stale."""
        with get_connection(self.db_path) as conn:
            self._mark_corrections_stale_by_finding_type_in_conn(
                conn,
                finding_type="duplicate",
                stale_reason="Duplicate findings were cleared or rebuilt.",
            )
            conn.execute(
                "DELETE FROM scan_state WHERE state_key IN ('duplicate_assessed_docs', 'duplicate_scan_config')"
            )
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
        """Delete all rows in outdated_findings and mark linked active corrections stale."""
        with get_connection(self.db_path) as conn:
            self._mark_corrections_stale_by_finding_type_in_conn(
                conn,
                finding_type="outdated",
                stale_reason="Outdated findings were cleared or rebuilt.",
            )
            conn.execute(
                "DELETE FROM scan_state WHERE state_key IN ('outdated_assessed_docs', 'outdated_scan_config')"
            )
            cur = conn.execute("DELETE FROM outdated_findings")
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Phase 11: AI Correction Suggestions & Human Review Audit History
    # ------------------------------------------------------------------

    @staticmethod
    def _append_review_history_in_conn(
        conn: sqlite3.Connection,
        correction_id: str,
        action: str,
        previous_status: str | None,
        new_status: str,
        reviewer_label: str,
        notes: str | None = None,
        edited_text_snapshot: str | None = None,
        acted_at: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO correction_review_history (
                history_id, correction_id, action, previous_status,
                new_status, edited_text_snapshot, reviewer_label, notes, acted_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"HIST-{uuid.uuid4().hex[:12].upper()}",
                correction_id,
                action,
                previous_status,
                new_status,
                edited_text_snapshot,
                reviewer_label.strip() or "local_reviewer",
                notes,
                acted_at or _utc_now_iso(),
            ),
        )

    def _mark_corrections_stale_in_conn(
        self,
        conn: sqlite3.Connection,
        rows: list[sqlite3.Row],
        stale_reason: str,
        actor_label: str = "system",
    ) -> int:
        now_iso = _utc_now_iso()
        marked = 0
        for row in rows:
            prev_status = str(row["review_status"])
            if prev_status in ("stale", "rejected"):
                continue
            cid = str(row["correction_id"])
            conn.execute(
                """
                UPDATE correction_suggestions
                SET review_status = 'stale', stale_reason = ?, updated_at = ?
                WHERE correction_id = ?
                """,
                (stale_reason, now_iso, cid),
            )
            self._append_review_history_in_conn(
                conn,
                correction_id=cid,
                action="marked_stale",
                previous_status=prev_status,
                new_status="stale",
                reviewer_label=actor_label,
                notes=stale_reason,
                acted_at=now_iso,
            )
            marked += 1
        return marked

    def _mark_corrections_stale_for_doc_in_conn(
        self,
        conn: sqlite3.Connection,
        doc_id: str,
        stale_reason: str,
    ) -> int:
        candidates = conn.execute(
            """
            SELECT correction_id, original_doc_id, evidence_doc_ids_json, review_status
            FROM correction_suggestions
            WHERE review_status NOT IN ('stale', 'rejected')
            """
        ).fetchall()
        matched: list[sqlite3.Row] = []
        for row in candidates:
            if row["original_doc_id"] == doc_id:
                matched.append(row)
                continue
            try:
                ev_ids = json.loads(row["evidence_doc_ids_json"] or "[]")
            except json.JSONDecodeError:
                ev_ids = []
            if doc_id in ev_ids:
                matched.append(row)
        return self._mark_corrections_stale_in_conn(conn, matched, stale_reason)

    def _mark_corrections_stale_by_finding_type_in_conn(
        self,
        conn: sqlite3.Connection,
        finding_type: str,
        stale_reason: str,
    ) -> int:
        rows = conn.execute(
            """
            SELECT correction_id, review_status
            FROM correction_suggestions
            WHERE finding_type = ? AND review_status NOT IN ('stale', 'rejected')
            """,
            (finding_type,),
        ).fetchall()
        return self._mark_corrections_stale_in_conn(conn, rows, stale_reason)

    def get_contradiction_finding(self, finding_id: str) -> dict[str, Any] | None:
        """Fetch a single contradiction finding joined with both document titles."""
        items = self.list_contradiction_findings()
        return next((item for item in items if item["finding_id"] == finding_id), None)

    def get_duplicate_finding(self, finding_id: str) -> dict[str, Any] | None:
        """Fetch a single duplicate finding joined with both document titles."""
        items = self.list_duplicate_findings()
        return next((item for item in items if item["finding_id"] == finding_id), None)

    def get_outdated_finding(self, finding_id: str) -> dict[str, Any] | None:
        """Fetch a single outdated finding joined with both document metadata."""
        items = self.list_outdated_findings()
        return next((item for item in items if item["finding_id"] == finding_id), None)

    def find_active_correction(
        self,
        finding_type: str,
        finding_id: str,
        evidence_fingerprint: str,
    ) -> dict[str, Any] | None:
        """Return an existing active (non-stale, non-rejected) suggestion for identical evidence."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT *
                FROM correction_suggestions
                WHERE finding_type = ?
                  AND finding_id = ?
                  AND evidence_fingerprint = ?
                  AND review_status IN ('pending_review', 'needs_manual_review', 'approved', 'edited_and_approved')
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (finding_type, finding_id, evidence_fingerprint),
            ).fetchone()
        return dict(row) if row is not None else None

    def create_correction_suggestion(
        self,
        record: CorrectionSuggestionRecord,
        initial_action: str = "generated",
        actor_label: str = "system_ai",
        notes: str | None = None,
    ) -> str:
        """Insert a new unapproved suggestion and append an immutable creation audit event."""
        if record.review_status not in ("pending_review", "needs_manual_review"):
            raise ValueError(
                f"Initial AI suggestion status must be pending_review or needs_manual_review, got '{record.review_status}'."
            )

        with get_connection(self.db_path) as conn:
            # Any prior active suggestion for this finding whose evidence/date changed becomes stale.
            prior_rows = conn.execute(
                """
                SELECT correction_id, review_status
                FROM correction_suggestions
                WHERE finding_type = ? AND finding_id = ?
                  AND evidence_fingerprint != ?
                  AND review_status NOT IN ('stale', 'rejected')
                """,
                (record.finding_type, record.finding_id, record.evidence_fingerprint),
            ).fetchall()
            self._mark_corrections_stale_in_conn(
                conn,
                prior_rows,
                stale_reason=(
                    f"Superseded by newly generated suggestion at reference_date {record.reference_date} "
                    "or updated evidence fingerprint."
                ),
                actor_label=actor_label,
            )

            conn.execute(
                """
                INSERT INTO correction_suggestions (
                    correction_id, finding_type, finding_id, evidence_fingerprint,
                    original_doc_id, original_chunk_id, original_page_number, original_section,
                    original_passage, suggested_correction, edited_correction,
                    explanation, correction_reason, supporting_citations_json,
                    evidence_doc_ids_json, reference_date, applicable_scope,
                    validation_warnings_json, model_id, review_status,
                    reviewer_label, review_notes, stale_reason,
                    created_at, reviewed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.correction_id,
                    record.finding_type,
                    record.finding_id,
                    record.evidence_fingerprint,
                    record.original_doc_id,
                    record.original_chunk_id,
                    record.original_page_number,
                    record.original_section,
                    record.original_passage,
                    record.suggested_correction,
                    record.edited_correction,
                    record.explanation,
                    record.correction_reason,
                    record.supporting_citations_json,
                    record.evidence_doc_ids_json,
                    record.reference_date,
                    record.applicable_scope,
                    record.validation_warnings_json,
                    record.model_id,
                    record.review_status,
                    record.reviewer_label,
                    record.review_notes,
                    record.stale_reason,
                    record.created_at,
                    record.reviewed_at,
                    record.updated_at,
                ),
            )
            self._append_review_history_in_conn(
                conn,
                correction_id=record.correction_id,
                action=initial_action,
                previous_status=None,
                new_status=record.review_status,
                reviewer_label=actor_label,
                notes=notes,
                acted_at=record.created_at,
            )
        return record.correction_id

    def get_correction_suggestion(self, correction_id: str) -> dict[str, Any] | None:
        """Fetch one correction suggestion by ID."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM correction_suggestions WHERE correction_id = ?",
                (correction_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_correction_suggestions(
        self,
        review_status: str | None = None,
        finding_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """List stored correction suggestions ordered by most recently updated."""
        query = "SELECT * FROM correction_suggestions"
        clauses: list[str] = []
        params: list[Any] = []
        if review_status:
            clauses.append("review_status = ?")
            params.append(review_status)
        if finding_type:
            clauses.append("finding_type = ?")
            params.append(finding_type)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY updated_at DESC, created_at DESC"
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_correction_review_history(self, correction_id: str) -> list[dict[str, Any]]:
        """Return ordered audit history events for a single correction suggestion."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM correction_review_history
                WHERE correction_id = ?
                ORDER BY acted_at ASC, rowid ASC
                """,
                (correction_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_correction_summary_counts(self) -> dict[str, int]:
        """Return counts grouped by review_status for summary UI metrics."""
        counts = {status: 0 for status in ALLOWED_CORRECTION_STATUSES}
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT review_status, COUNT(*) AS cnt FROM correction_suggestions GROUP BY review_status"
            ).fetchall()
        for row in rows:
            counts[str(row["review_status"])] = int(row["cnt"])
        counts["total"] = sum(counts.values())
        return counts

    @staticmethod
    def _merge_edit_warnings(
        existing_warnings_json: str,
        edited_text: str,
        original_passage: str,
        supporting_citations_json: str,
    ) -> str:
        from src.rag.correction_engine import validate_human_edit_warnings

        try:
            existing = list(json.loads(existing_warnings_json or "[]"))
        except json.JSONDecodeError:
            existing = []
        # Strip prior human-edit warnings before recomputing for the latest edited text.
        base = [w for w in existing if not str(w).startswith("Human-edited text ") and "without supporting evidence" not in str(w)]
        new_warnings = validate_human_edit_warnings(
            edited_text=edited_text,
            original_passage=original_passage,
            supporting_citations_json=supporting_citations_json,
        )
        for w in new_warnings:
            if w not in base:
                base.append(w)
        return json.dumps(base)

    def _find_stale_reason_in_conn(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> str | None:
        """Recheck inside SQLite whether source docs, chunk, or finding vanished out-of-band."""
        orig_doc = str(row["original_doc_id"])
        if conn.execute("SELECT 1 FROM documents WHERE doc_id = ?", (orig_doc,)).fetchone() is None:
            return f"Original document '{orig_doc}' no longer exists."

        try:
            ev_ids = json.loads(row["evidence_doc_ids_json"] or "[]")
        except json.JSONDecodeError:
            ev_ids = []
        for did in ev_ids:
            if conn.execute("SELECT 1 FROM documents WHERE doc_id = ?", (did,)).fetchone() is None:
                return f"Supporting evidence document '{did}' no longer exists."

        orig_chunk_id = row["original_chunk_id"]
        if orig_chunk_id:
            if (
                conn.execute(
                    "SELECT 1 FROM document_chunks WHERE chunk_id = ?", (orig_chunk_id,)
                ).fetchone()
                is None
            ):
                return f"Original chunk '{orig_chunk_id}' no longer exists (document reindexed or removed)."

        ftype = str(row["finding_type"])
        fid = str(row["finding_id"])
        table_map = {
            "outdated": "outdated_findings",
            "contradiction": "contradiction_findings",
            "duplicate": "duplicate_findings",
        }
        table = table_map.get(ftype)
        if table is not None:
            if conn.execute(f"SELECT 1 FROM {table} WHERE finding_id = ?", (fid,)).fetchone() is None:
                return f"Linked {ftype} finding '{fid}' no longer exists in SQLite."
        return None

    def save_edited_correction(
        self,
        correction_id: str,
        edited_text: str,
        reviewer_label: str = "local_reviewer",
        notes: str = "",
    ) -> dict[str, Any]:
        """Persist human-edited text WITHOUT approving the suggestion or overwriting original AI text."""
        cleaned_edit = (edited_text or "").strip()
        if not cleaned_edit:
            raise ValueError("Edited correction text cannot be empty.")

        now_iso = _utc_now_iso()
        reviewer = (reviewer_label or "").strip() or "local_reviewer"
        cleaned_notes = notes.strip()
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM correction_suggestions WHERE correction_id = ?",
                (correction_id,),
            ).fetchone()
            if row is None:
                raise DocumentNotFoundError(f"Correction '{correction_id}' was not found.")
            prev_status = str(row["review_status"])
            if prev_status == "stale":
                raise StaleCorrectionError(
                    "Cannot edit a stale correction suggestion; regenerate against current evidence."
                )
            if prev_status == "rejected":
                raise ValueError("Cannot edit a rejected correction suggestion.")

            # Idempotency guard: avoid duplicate history rows on repeated identical Save clicks.
            if (
                cleaned_edit == (row["edited_correction"] or "").strip()
                and cleaned_notes == (row["review_notes"] or "").strip()
                and prev_status in ("pending_review", "needs_manual_review")
            ):
                return dict(row)

            updated_warnings_json = self._merge_edit_warnings(
                existing_warnings_json=str(row["validation_warnings_json"]),
                edited_text=cleaned_edit,
                original_passage=str(row["original_passage"]),
                supporting_citations_json=str(row["supporting_citations_json"]),
            )
            # Editing an already-approved suggestion resets it to pending_review so re-approval is explicit.
            next_status = "pending_review" if prev_status in ("approved", "edited_and_approved", "pending_review") else prev_status
            conn.execute(
                """
                UPDATE correction_suggestions
                SET edited_correction = ?, review_status = ?, reviewer_label = ?,
                    review_notes = ?, validation_warnings_json = ?, updated_at = ?
                WHERE correction_id = ?
                """,
                (
                    cleaned_edit,
                    next_status,
                    reviewer,
                    cleaned_notes or row["review_notes"],
                    updated_warnings_json,
                    now_iso,
                    correction_id,
                ),
            )
            self._append_review_history_in_conn(
                conn,
                correction_id=correction_id,
                action="edited",
                previous_status=prev_status,
                new_status=next_status,
                edited_text_snapshot=cleaned_edit,
                reviewer_label=reviewer,
                notes=cleaned_notes or "Saved human draft edit without approval.",
                acted_at=now_iso,
            )
        return self.get_correction_suggestion(correction_id)  # type: ignore[return-value]

    def approve_correction(
        self,
        correction_id: str,
        reviewer_label: str = "local_reviewer",
        notes: str = "",
        edited_text: str | None = None,
    ) -> dict[str, Any]:
        """Explicitly approve (or edit-and-approve) a non-stale correction suggestion."""
        now_iso = _utc_now_iso()
        reviewer = (reviewer_label or "").strip() or "local_reviewer"
        cleaned_notes = notes.strip()
        stale_detected_reason: str | None = None

        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM correction_suggestions WHERE correction_id = ?",
                (correction_id,),
            ).fetchone()
            if row is None:
                raise DocumentNotFoundError(f"Correction '{correction_id}' was not found.")
            prev_status = str(row["review_status"])
            if prev_status == "stale":
                raise StaleCorrectionError(
                    f"Cannot approve stale correction '{correction_id}': {row['stale_reason'] or 'Underlying evidence changed.'}"
                )
            if prev_status == "rejected":
                raise ValueError("Cannot approve a rejected correction suggestion; generate a fresh suggestion instead.")

            # Recheck live evidence freshness atomically inside the approval transaction before committing.
            stale_detected_reason = self._find_stale_reason_in_conn(conn, row)
            if stale_detected_reason is not None:
                self._mark_corrections_stale_in_conn(
                    conn,
                    [row],
                    stale_reason=stale_detected_reason,
                    actor_label=reviewer,
                )
            else:
                cleaned_edit = edited_text.strip() if edited_text is not None else None
                effective_edit = cleaned_edit if cleaned_edit else row["edited_correction"]

                if prev_status == "needs_manual_review" and not effective_edit:
                    raise ValueError(
                        "Suggestions marked 'needs_manual_review' cannot be approved as-is; "
                        "enter a verified human edit before approving, or reject it."
                    )

                # Idempotency guard against repeated Approve button clicks without changes.
                current_text = (row["edited_correction"] or row["suggested_correction"]).strip()
                if prev_status in ("approved", "edited_and_approved") and (
                    cleaned_edit is None or cleaned_edit == current_text
                ):
                    return dict(row)

                if effective_edit and effective_edit.strip() != str(row["suggested_correction"]).strip():
                    next_status = "edited_and_approved"
                    action = "edited_and_approved"
                    updated_warnings_json = self._merge_edit_warnings(
                        existing_warnings_json=str(row["validation_warnings_json"]),
                        edited_text=effective_edit,
                        original_passage=str(row["original_passage"]),
                        supporting_citations_json=str(row["supporting_citations_json"]),
                    )
                else:
                    next_status = "approved"
                    action = "approved"
                    effective_edit = row["edited_correction"]
                    updated_warnings_json = str(row["validation_warnings_json"])

                conn.execute(
                    """
                    UPDATE correction_suggestions
                    SET edited_correction = ?, review_status = ?, reviewer_label = ?,
                        review_notes = ?, validation_warnings_json = ?, reviewed_at = ?, updated_at = ?
                    WHERE correction_id = ?
                    """,
                    (
                        effective_edit,
                        next_status,
                        reviewer,
                        cleaned_notes or row["review_notes"],
                        updated_warnings_json,
                        now_iso,
                        now_iso,
                        correction_id,
                    ),
                )
                self._append_review_history_in_conn(
                    conn,
                    correction_id=correction_id,
                    action=action,
                    previous_status=prev_status,
                    new_status=next_status,
                    edited_text_snapshot=effective_edit,
                    reviewer_label=reviewer,
                    notes=cleaned_notes or f"Explicit human review action: {action}.",
                    acted_at=now_iso,
                )

        if stale_detected_reason is not None:
            raise StaleCorrectionError(
                f"Cannot approve correction '{correction_id}': {stale_detected_reason}"
            )
        return self.get_correction_suggestion(correction_id)  # type: ignore[return-value]

    def reject_correction(
        self,
        correction_id: str,
        reviewer_label: str = "local_reviewer",
        notes: str = "",
    ) -> dict[str, Any]:
        """Explicitly reject a non-stale, non-approved correction suggestion."""
        now_iso = _utc_now_iso()
        reviewer = (reviewer_label or "").strip() or "local_reviewer"
        cleaned_notes = notes.strip()
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM correction_suggestions WHERE correction_id = ?",
                (correction_id,),
            ).fetchone()
            if row is None:
                raise DocumentNotFoundError(f"Correction '{correction_id}' was not found.")
            prev_status = str(row["review_status"])
            if prev_status == "stale":
                raise StaleCorrectionError("Correction suggestion is already marked stale.")
            if prev_status in ("approved", "edited_and_approved"):
                raise ValueError(
                    "Cannot reject an already-approved correction directly; edit it first to return to pending review."
                )
            if prev_status == "rejected":
                # Idempotent guard against repeated Reject clicks.
                return dict(row)

            conn.execute(
                """
                UPDATE correction_suggestions
                SET review_status = 'rejected', reviewer_label = ?,
                    review_notes = ?, reviewed_at = ?, updated_at = ?
                WHERE correction_id = ?
                """,
                (reviewer, cleaned_notes or row["review_notes"], now_iso, now_iso, correction_id),
            )
            self._append_review_history_in_conn(
                conn,
                correction_id=correction_id,
                action="rejected",
                previous_status=prev_status,
                new_status="rejected",
                reviewer_label=reviewer,
                notes=cleaned_notes or "Explicit human rejection.",
                acted_at=now_iso,
            )
        return self.get_correction_suggestion(correction_id)  # type: ignore[return-value]

    def mark_correction_stale(
        self,
        correction_id: str,
        stale_reason: str,
        actor_label: str = "system",
    ) -> int:
        """Mark a single correction suggestion stale and append audit history."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT correction_id, review_status FROM correction_suggestions WHERE correction_id = ?",
                (correction_id,),
            ).fetchall()
            return self._mark_corrections_stale_in_conn(conn, rows, stale_reason, actor_label=actor_label)

    # ------------------------------------------------------------------
    # Phase 12: Dashboard Scan State, Audit Summaries & Health Snapshots
    # ------------------------------------------------------------------

    def list_all_scan_states(self) -> dict[str, dict[str, str]]:
        """Return all persisted scan_state keys with their values and updated_at timestamps."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT state_key, state_value, updated_at FROM scan_state ORDER BY updated_at DESC"
            ).fetchall()
        return {
            str(row["state_key"]): {
                "state_value": str(row["state_value"]),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        }

    def list_recent_review_history(self, limit: int = 15) -> list[dict[str, Any]]:
        """Return recent correction review events joined with finding_type and original_doc_id."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT h.history_id, h.correction_id, h.action, h.previous_status,
                       h.new_status, h.reviewer_label, h.notes, h.acted_at,
                       s.finding_type, s.finding_id, s.original_doc_id
                FROM correction_review_history h
                INNER JOIN correction_suggestions s ON h.correction_id = s.correction_id
                ORDER BY h.acted_at DESC, h.rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_health_snapshot(
        self,
        trigger_scan_type: str,
        reference_date: str,
        total_documents: int,
        eligible_assessed_documents: int,
        issue_free_documents: int,
        health_score: float | None,
        scan_coverage_pct: float,
        unresolved_findings_count: int,
        captured_at: str | None = None,
    ) -> str:
        """Persist a real timestamped Knowledge Health snapshot after an analysis run."""
        snapshot_id = f"SNAP-{uuid.uuid4().hex[:10].upper()}"
        ts = captured_at or _utc_now_iso()
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO health_snapshots (
                    snapshot_id, captured_at, trigger_scan_type, reference_date,
                    total_documents, eligible_assessed_documents, issue_free_documents,
                    health_score, scan_coverage_pct, unresolved_findings_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot_id,
                    ts,
                    trigger_scan_type,
                    reference_date,
                    int(total_documents),
                    int(eligible_assessed_documents),
                    int(issue_free_documents),
                    None if health_score is None else float(health_score),
                    float(scan_coverage_pct),
                    int(unresolved_findings_count),
                ),
            )
        return snapshot_id

    def list_health_snapshots(
        self,
        reference_date: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Return historical real health snapshots ordered chronologically (oldest first)."""
        query = "SELECT * FROM health_snapshots"
        params: list[Any] = []
        if reference_date:
            query += " WHERE reference_date = ?"
            params.append(reference_date)
        query += " ORDER BY captured_at DESC, rowid DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with get_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        # Reverse in Python so trend chart renders oldest -> newest cleanly.
        return [dict(row) for row in reversed(rows)]
