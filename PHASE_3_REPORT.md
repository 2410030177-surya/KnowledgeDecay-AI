# KnowledgeDecay AI — Phase 3 Completion Report

**Date:** 2026-12-07  
**Status:** Phase 3 Complete (Awaiting explicit user approval before Git commit or Phase 4)  
**Policy:** All test counts, file sizes, and storage figures below are directly observed measurements. No results are fabricated.

---

## 1. Completed Features

1. **Multi-File Document Upload & Validation (`src/ingestion/validators.py`):**
   - Supports `.pdf` and `.txt` uploads with a configurable `25 MB` per-file size limit.
   - Rejects empty (`0`-byte), whitespace-only, binary-disguised `.txt`, oversized, and unsupported file types gracefully.
   - Sanitizes unsafe filenames (strips `../`, drive prefixes, null bytes, and special characters) and prefixes saved files with `<doc_id>_` inside `data/raw/` so two different files sharing a filename never overwrite each other.
   - Validates all 13 metadata fields, ISO `YYYY-MM-DD` effective dates (`effective_end_date >= effective_start_date`), and `superseded_doc_id` existence/non-self-reference without inventing missing optional values.
2. **PDF & TXT Text Extraction (`src/ingestion/extractor.py`):**
   - Uses `PyMuPDF` (`pymupdf`) for page-by-page PDF extraction and standard Python decoding (`utf-8-sig`, `utf-8`, `cp1252`, `latin-1`) for TXT files.
   - Preserves `page_number` and detects section headings (`# Heading`, numbered sections, short ALL-CAPS headers) when clearly present.
   - Detects corrupted/encrypted PDFs and scanned image-only PDFs lacking extractable text, returning a clear user message without installing any OCR libraries.
3. **SQLite Database & CRUD Layer (`src/db/schema.py`, `src/db/repository.py`):**
   - Uses standard Python `sqlite3` (no ORM) with `PRAGMA foreign_keys = ON` and parameterized SQL (`?` placeholders).
   - Stores document metadata and full text in `documents`, and page-by-page extracted text in `document_pages`.
   - Enforces SHA-256 uniqueness to detect identical files even when renamed, without overwriting or deleting existing records.
4. **Ingestion Service & Basic Streamlit UI (`src/ingestion/service.py`, `ui/pages_ingestion.py`, `app.py`):**
   - Orchestrates validation -> SHA-256 duplicate check -> metadata validation -> text extraction -> collision-proof disk storage -> transactional SQLite insert.
   - Provides a clean two-tab Streamlit UI (`Upload Documents` and `Document Library & Preview`) with opt-in date checkboxes (so omitted dates stay `None`), category/status filters, metadata inspector, and page-by-page text preview.

---

## 2. Files Created and Modified

| File | Action | Measured Size | Purpose |
| :--- | :--- | ---: | :--- |
| `config/settings.py` | Modified | `2,051 B` | Added `max_upload_size_mb`, `allowed_extensions`, `max_upload_bytes` |
| `src/db/schema.py` | Created | `2,541 B` | SQLite connection helper, `documents` & `document_pages` DDL, indexes |
| `src/db/repository.py` | Created | `8,965 B` | Parameterized SQLite CRUD (`create`, `get`, `get_by_hash`, `list`, `get_pages`, `update_metadata`, `delete`) |
| `src/ingestion/validators.py` | Created | `6,792 B` | Filename sanitization, SHA-256 hashing, file & metadata validation |
| `src/ingestion/extractor.py` | Created | `4,742 B` | PyMuPDF PDF & Python TXT extraction, heading & scanned-PDF detection |
| `src/ingestion/service.py` | Created | `7,966 B` | End-to-end ingestion orchestration & collision-proof storage |
| `ui/pages_ingestion.py` | Created | `9,090 B` | Basic Streamlit multi-file upload form and document/page previewer |
| `app.py` | Modified | `655 B` | Wired `render_ingestion_page(settings)` |
| `data/synthetic_corpus/sample_leave_policy_v1.txt` | Created | `308 B` | Synthetic sample policy for manual testing |
| `data/synthetic_corpus/sample_it_security_policy_v2.txt` | Created | `263 B` | Synthetic sample IT policy for manual testing |
| `tests/test_phase3_ingestion.py` | Created | `13,208 B` | Comprehensive Phase 3 ingestion, SQLite CRUD, and `AppTest` UI suite |
| `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`, `PHASE_3_REPORT.md` | Updated / Created | — | Phase 3 documentation and verified test records |

---

## 3. Database Schema

### `documents` Table
- `doc_id` (`TEXT PRIMARY KEY`) — Unique generated or caller-supplied ID (e.g., `DOC-XXXXXXXX`)
- `title` (`TEXT NOT NULL`)
- `original_filename` (`TEXT NOT NULL`), `stored_filename` (`TEXT NOT NULL`), `stored_path` (`TEXT NOT NULL`)
- `file_type` (`TEXT NOT NULL`, `'pdf'` or `'txt'`), `file_size_bytes` (`INTEGER NOT NULL`)
- `category` (`TEXT NOT NULL`), `version` (`TEXT NOT NULL`)
- `effective_start_date` (`TEXT`, nullable `YYYY-MM-DD`), `effective_end_date` (`TEXT`, nullable `YYYY-MM-DD`)
- `approval_status` (`TEXT NOT NULL`), `source_authority` (`TEXT NOT NULL`), `applicable_scope` (`TEXT NOT NULL`)
- `superseded_doc_id` (`TEXT`, nullable FK -> `documents(doc_id)` `ON DELETE SET NULL`)
- `upload_timestamp` (`TEXT NOT NULL`, UTC ISO-8601)
- `sha256_hash` (`TEXT NOT NULL UNIQUE`)
- `page_count` (`INTEGER NOT NULL`), `full_text` (`TEXT NOT NULL`)

### `document_pages` Table
- `id` (`INTEGER PRIMARY KEY AUTOINCREMENT`)
- `doc_id` (`TEXT NOT NULL`, FK -> `documents(doc_id)` `ON DELETE CASCADE`)
- `page_number` (`INTEGER NOT NULL`)
- `section_heading` (`TEXT`, nullable)
- `page_text` (`TEXT NOT NULL`), `char_count` (`INTEGER NOT NULL`)
- `UNIQUE (doc_id, page_number)`

---

## 4. Beginner-Friendly Explanation (For Placement Interviews)

1. **Why hash before saving (`compute_sha256`)?** Computing a cryptographic SHA-256 fingerprint of raw bytes lets us detect exact duplicate files in `O(1)` index lookup time even if a user renames the file, before wasting disk writes or embedding compute later.
2. **Why store both `documents` and `document_pages`?** Keeping metadata in `documents` makes temporal filtering (effective dates, version, authority, scope) fast via SQL indexes, while `document_pages` preserves exact page numbers and headings so future RAG answers can return verifiable page citations.
3. **Why extract before saving raw files?** If a PDF is corrupted or scanned (image-only), rejecting it *before* writing to `data/raw/` guarantees zero orphan files on disk and keeps the database and filesystem consistent.
4. **Why parameterized SQL instead of an ORM?** Using `sqlite3` with `?` placeholders prevents SQL injection, avoids extra dependencies, and makes every query easy to read and debug.
5. **Why opt-in date checkboxes in Streamlit?** A standard date widget defaults to today's date, which would silently fabricate missing effective dates. Explicit checkboxes ensure omitted dates remain `NULL`/`None`.

---

## 5. How to Run the Application & Tests

From `<PROJECT_ROOT>` (using the existing C-drive `.venv`):

```powershell
# Run all automated tests (Phase 2 + Phase 3)
.venv\Scripts\python.exe -m pytest

# Launch the basic Streamlit ingestion UI (localhost only)
.venv\Scripts\streamlit.exe run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

---

## 6. Actual Test Results

- **`pytest` Full Suite (`.venv\Scripts\python.exe -m pytest`):** **16 passed in 9.81s** (0 failures, 0 warnings)
  - 8 Phase 3 tests (`tests/test_phase3_ingestion.py`): multi-page PDF upload & page preservation, multi-file upload without overwriting same filenames, renamed duplicate SHA-256 detection, date & supersession metadata validation, empty/whitespace/binary/corrupted/scanned-PDF/unsupported/oversized rejections, unsafe filename sanitization, parameterized SQLite CRUD, and Streamlit `AppTest` rendering.
  - 8 Phase 2 regression tests (`tests/test_smoke_phase2.py`): Python 3.12 `.venv`, CPU-only PyTorch, SQLite, PyMuPDF, FAISS CPU, NetworkX/Plotly/Scikit-learn, LangChain splitters, and Streamlit/C-drive settings.
- **Live Streamlit Health Check:** `http://127.0.0.1:8501/_stcore/health` returned `200 ok`.
- **Heavy AI Models Loaded:** None (as required for Phase 3).

---

## 7. Additional Storage Consumed (C Drive Only)

- **New/Modified Phase 3 Code, Samples & Tests (11 files):** `56,581 B` (`55.25 KB`), plus updated Markdown docs.
- **Runtime `data/raw/` & `data/processed/`:** `0` user uploads created during automated testing (tests ran in isolated temporary directories).
- **C Drive Snapshot:** `79.79 GB` free (pre-Phase 3) -> `77.32 GB` free (post-Phase 3, reflecting normal Windows background/pagefile activity alongside workspace files). No packages or AI models were installed, and D drive was untouched.

---

## 8. Errors & Limitations

- **Error Resolved During Testing:** `streamlit.testing.v1.AppTest.from_file("app.py")` resolves relative paths relative to `tests/` rather than `<PROJECT_ROOT>`, causing a `FileNotFoundError` on first run. **Fix:** Resolved `app.py` via `Path(__file__).resolve().parent.parent / "app.py"`, after which all 16 tests passed.
- **Current Limitations (By Design for Phase 3):**
  - Scanned/image-only PDFs are detected and rejected cleanly because OCR is intentionally not installed.
  - Heading detection (`detect_section_heading`) is heuristic-based for the first 8 non-empty lines per page; deeper section chunking is scheduled for later phases.
  - Semantic duplicate detection, NLI contradiction detection, knowledge graph, Temporal RAG, and the full Knowledge Health Dashboard are not yet implemented.

---

## 9. Readiness for Phase 4

All Phase 3 ingestion, validation, extraction, SQLite persistence, basic UI, and regression/unit tests are complete and passing. The workspace is clean, public-GitHub-safe, and ready for your review before committing to GitHub or proceeding to **Phase 4**.
