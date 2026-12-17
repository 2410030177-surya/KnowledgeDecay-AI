"""SQLite database connection and schema initialization for KnowledgeDecay AI.

Uses Python's built-in sqlite3 module directly (no ORM) so every SQL query
remains transparent, lightweight, and easy to understand.
"""

from contextlib import contextmanager
import sqlite3
from pathlib import Path
from typing import Iterator

DOCUMENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    file_type TEXT NOT NULL CHECK (file_type IN ('pdf', 'txt')),
    file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes > 0),
    category TEXT NOT NULL,
    version TEXT NOT NULL,
    effective_start_date TEXT,
    effective_end_date TEXT,
    approval_status TEXT NOT NULL,
    source_authority TEXT NOT NULL,
    applicable_scope TEXT NOT NULL,
    superseded_doc_id TEXT,
    upload_timestamp TEXT NOT NULL,
    sha256_hash TEXT NOT NULL UNIQUE,
    page_count INTEGER NOT NULL CHECK (page_count >= 1),
    full_text TEXT NOT NULL,
    FOREIGN KEY (superseded_doc_id) REFERENCES documents (doc_id) ON DELETE SET NULL
);
"""

DOCUMENT_PAGES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS document_pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    section_heading TEXT,
    page_text TEXT NOT NULL,
    char_count INTEGER NOT NULL CHECK (char_count >= 0),
    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE,
    UNIQUE (doc_id, page_number)
);
"""

DOCUMENT_CHUNKS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS document_chunks (
    faiss_id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT NOT NULL UNIQUE,
    doc_id TEXT NOT NULL,
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    section_heading TEXT,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_text TEXT NOT NULL,
    char_count INTEGER NOT NULL CHECK (char_count > 0),
    chunk_hash TEXT NOT NULL,
    indexed_at TEXT,
    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);
"""

CONTRADICTION_FINDINGS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS contradiction_findings (
    finding_id TEXT PRIMARY KEY,
    pair_key TEXT NOT NULL UNIQUE,
    doc_id_a TEXT NOT NULL,
    doc_id_b TEXT NOT NULL,
    chunk_id_a TEXT NOT NULL,
    chunk_id_b TEXT NOT NULL,
    page_number_a INTEGER NOT NULL,
    page_number_b INTEGER NOT NULL,
    section_a TEXT,
    section_b TEXT,
    passage_a TEXT NOT NULL,
    passage_b TEXT NOT NULL,
    nli_label TEXT NOT NULL,
    contradiction_prob REAL NOT NULL,
    entailment_prob REAL NOT NULL,
    neutral_prob REAL NOT NULL,
    similarity_score REAL NOT NULL,
    conflict_category TEXT NOT NULL,
    review_reason TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'pending_review',
    detected_at TEXT NOT NULL,
    FOREIGN KEY (doc_id_a) REFERENCES documents (doc_id) ON DELETE CASCADE,
    FOREIGN KEY (doc_id_b) REFERENCES documents (doc_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id_a) REFERENCES document_chunks (chunk_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id_b) REFERENCES document_chunks (chunk_id) ON DELETE CASCADE
);
"""

SCAN_STATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS scan_state (
    state_key TEXT PRIMARY KEY,
    state_value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

DUPLICATE_FINDINGS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS duplicate_findings (
    finding_id TEXT PRIMARY KEY,
    pair_key TEXT NOT NULL UNIQUE,
    finding_type TEXT NOT NULL,
    doc_id_a TEXT NOT NULL,
    doc_id_b TEXT NOT NULL,
    chunk_id_a TEXT,
    chunk_id_b TEXT,
    page_number_a INTEGER NOT NULL,
    page_number_b INTEGER NOT NULL,
    section_a TEXT,
    section_b TEXT,
    passage_a TEXT NOT NULL,
    passage_b TEXT NOT NULL,
    similarity_score REAL NOT NULL,
    nli_label TEXT,
    entailment_prob REAL,
    contradiction_prob REAL,
    metadata_summary TEXT NOT NULL,
    detection_reason TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'pending_review',
    detected_at TEXT NOT NULL,
    FOREIGN KEY (doc_id_a) REFERENCES documents (doc_id) ON DELETE CASCADE,
    FOREIGN KEY (doc_id_b) REFERENCES documents (doc_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id_a) REFERENCES document_chunks (chunk_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id_b) REFERENCES document_chunks (chunk_id) ON DELETE CASCADE
);
"""

OUTDATED_FINDINGS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS outdated_findings (
    finding_id TEXT PRIMARY KEY,
    pair_key TEXT NOT NULL UNIQUE,
    finding_type TEXT NOT NULL,
    outdated_doc_id TEXT NOT NULL,
    authoritative_doc_id TEXT NOT NULL,
    outdated_chunk_id TEXT,
    authoritative_chunk_id TEXT,
    outdated_page_number INTEGER NOT NULL,
    authoritative_page_number INTEGER NOT NULL,
    outdated_section TEXT,
    authoritative_section TEXT,
    outdated_passage TEXT NOT NULL,
    authoritative_passage TEXT NOT NULL,
    similarity_score REAL NOT NULL,
    contradiction_prob REAL,
    nli_label TEXT,
    metadata_summary TEXT NOT NULL,
    detection_reason TEXT NOT NULL,
    reference_date TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'pending_review',
    detected_at TEXT NOT NULL,
    FOREIGN KEY (outdated_doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE,
    FOREIGN KEY (authoritative_doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE,
    FOREIGN KEY (outdated_chunk_id) REFERENCES document_chunks (chunk_id) ON DELETE CASCADE,
    FOREIGN KEY (authoritative_chunk_id) REFERENCES document_chunks (chunk_id) ON DELETE CASCADE
);
"""

# Stored separately from uploaded documents without ON DELETE CASCADE so deleted sources preserve audit history.
CORRECTION_SUGGESTIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS correction_suggestions (
    correction_id TEXT PRIMARY KEY,
    finding_type TEXT NOT NULL,
    finding_id TEXT NOT NULL,
    evidence_fingerprint TEXT NOT NULL,
    original_doc_id TEXT NOT NULL,
    original_chunk_id TEXT,
    original_page_number INTEGER,
    original_section TEXT,
    original_passage TEXT NOT NULL,
    suggested_correction TEXT NOT NULL,
    edited_correction TEXT,
    explanation TEXT NOT NULL,
    correction_reason TEXT NOT NULL,
    supporting_citations_json TEXT NOT NULL,
    evidence_doc_ids_json TEXT NOT NULL,
    reference_date TEXT NOT NULL,
    applicable_scope TEXT NOT NULL,
    validation_warnings_json TEXT NOT NULL,
    model_id TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'pending_review',
    reviewer_label TEXT,
    review_notes TEXT,
    stale_reason TEXT,
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    updated_at TEXT NOT NULL
);
"""

CORRECTION_REVIEW_HISTORY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS correction_review_history (
    history_id TEXT PRIMARY KEY,
    correction_id TEXT NOT NULL,
    action TEXT NOT NULL,
    previous_status TEXT,
    new_status TEXT NOT NULL,
    edited_text_snapshot TEXT,
    reviewer_label TEXT NOT NULL,
    notes TEXT,
    acted_at TEXT NOT NULL,
    FOREIGN KEY (correction_id) REFERENCES correction_suggestions (correction_id) ON DELETE RESTRICT
);
"""

# Stores genuine timestamped snapshots ONLY after completed analysis scans (never fabricated).
HEALTH_SNAPSHOTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS health_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    captured_at TEXT NOT NULL,
    trigger_scan_type TEXT NOT NULL,
    reference_date TEXT NOT NULL,
    total_documents INTEGER NOT NULL,
    eligible_assessed_documents INTEGER NOT NULL,
    issue_free_documents INTEGER NOT NULL,
    health_score REAL,
    scan_coverage_pct REAL NOT NULL,
    unresolved_findings_count INTEGER NOT NULL
);
"""

INDEXES_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents (sha256_hash);",
    "CREATE INDEX IF NOT EXISTS idx_documents_category ON documents (category);",
    "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (approval_status);",
    "CREATE INDEX IF NOT EXISTS idx_pages_doc_id ON document_pages (doc_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks (doc_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_hash ON document_chunks (chunk_hash);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_indexed_at ON document_chunks (indexed_at);",
    "CREATE INDEX IF NOT EXISTS idx_findings_docs ON contradiction_findings (doc_id_a, doc_id_b);",
    "CREATE INDEX IF NOT EXISTS idx_findings_status ON contradiction_findings (review_status);",
    "CREATE INDEX IF NOT EXISTS idx_dup_findings_docs ON duplicate_findings (doc_id_a, doc_id_b);",
    "CREATE INDEX IF NOT EXISTS idx_dup_findings_type ON duplicate_findings (finding_type);",
    "CREATE INDEX IF NOT EXISTS idx_outdated_findings_docs ON outdated_findings (outdated_doc_id, authoritative_doc_id);",
    "CREATE INDEX IF NOT EXISTS idx_outdated_findings_type ON outdated_findings (finding_type);",
    "CREATE INDEX IF NOT EXISTS idx_corr_status ON correction_suggestions (review_status);",
    "CREATE INDEX IF NOT EXISTS idx_corr_finding ON correction_suggestions (finding_type, finding_id);",
    "CREATE INDEX IF NOT EXISTS idx_corr_orig_doc ON correction_suggestions (original_doc_id);",
    "CREATE INDEX IF NOT EXISTS idx_corr_history_corr_id ON correction_review_history (correction_id);",
    "CREATE INDEX IF NOT EXISTS idx_health_snapshots_captured ON health_snapshots (captured_at);",
)


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys and close it cleanly after commit/rollback."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    """Create database tables and indexes if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(DOCUMENTS_TABLE_SQL)
        conn.execute(DOCUMENT_PAGES_TABLE_SQL)
        conn.execute(DOCUMENT_CHUNKS_TABLE_SQL)
        conn.execute(CONTRADICTION_FINDINGS_TABLE_SQL)
        conn.execute(SCAN_STATE_TABLE_SQL)
        conn.execute(DUPLICATE_FINDINGS_TABLE_SQL)
        conn.execute(OUTDATED_FINDINGS_TABLE_SQL)
        conn.execute(CORRECTION_SUGGESTIONS_TABLE_SQL)
        conn.execute(CORRECTION_REVIEW_HISTORY_TABLE_SQL)
        conn.execute(HEALTH_SNAPSHOTS_TABLE_SQL)
        for index_sql in INDEXES_SQL:
            conn.execute(index_sql)
