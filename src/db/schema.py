"""SQLite database connection and schema initialization for KnowledgeDecay AI.

Uses Python's built-in sqlite3 module directly (no ORM) so every SQL query
remains transparent, lightweight, and easy to understand.
"""

import sqlite3
from pathlib import Path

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

INDEXES_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents (sha256_hash);",
    "CREATE INDEX IF NOT EXISTS idx_documents_category ON documents (category);",
    "CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (approval_status);",
    "CREATE INDEX IF NOT EXISTS idx_pages_doc_id ON document_pages (doc_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON document_chunks (doc_id);",
    "CREATE INDEX IF NOT EXISTS idx_chunks_indexed_at ON document_chunks (indexed_at);",
    "CREATE INDEX IF NOT EXISTS idx_findings_docs ON contradiction_findings (doc_id_a, doc_id_b);",
    "CREATE INDEX IF NOT EXISTS idx_findings_status ON contradiction_findings (review_status);",
)


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign key enforcement and dict-like rows."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path) -> None:
    """Create database tables and indexes if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(DOCUMENTS_TABLE_SQL)
        conn.execute(DOCUMENT_PAGES_TABLE_SQL)
        conn.execute(DOCUMENT_CHUNKS_TABLE_SQL)
        conn.execute(CONTRADICTION_FINDINGS_TABLE_SQL)
        conn.execute(SCAN_STATE_TABLE_SQL)
        for index_sql in INDEXES_SQL:
            conn.execute(index_sql)
