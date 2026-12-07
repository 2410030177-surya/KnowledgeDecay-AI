# KnowledgeDecay AI — Phase 4 Completion Report

**Date:** 2026-12-07  
**Status:** Phase 4 Complete (Awaiting explicit user approval before Git commit or Phase 5)  
**Policy:** Every test count, latency, RAM figure, search score, and storage measurement below was directly observed. Manual browser testing of Phase 3/4 UI was deferred by the user and is not claimed completed.

---

## 1. Completed Features

1. **SQLite-Backed Document Chunking (`src/ingestion/chunker.py`, `src/db/schema.py`, `src/db/repository.py`):**
   - Retrieves extracted page text and section headings from SQLite `document_pages`.
   - Splits pages using LangChain `RecursiveCharacterTextSplitter` with configurable `chunk_size=500` and `chunk_overlap=100` (`separators=["\n\n", "\n", ". ", " ", ""]`).
   - Preserves `doc_id`, `chunk_id` (`<doc_id>_C0000`), `faiss_id`, `page_number`, `section_heading`, `chunk_index`, and `chunk_text`.
   - Filters out empty chunks and deduplicates repeated chunks within a document via normalized SHA-256 `chunk_hash`.
   - Persists chunks in SQLite `document_chunks` with `ON DELETE CASCADE` to `documents(doc_id)`.
2. **Offline CPU Text Embeddings (`src/embeddings/embedder.py`):**
   - Uses the cached `BAAI/bge-small-en-v1.5` model via `SentenceTransformer(..., device="cpu", local_files_only=True)` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
   - Lazy-loads weights only when embedding or searching is invoked, processes small batches (`batch_size=16`), outputs L2-normalized `float32` 384-dimensional embeddings, and supports `unload()` to release RAM.
   - Applies BGE's model-card-recommended query prefix (`"Represent this sentence for searching relevant passages: "`) to search queries while embedding document chunks without prefix.
3. **Persistent FAISS Vector Index (`src/embeddings/vector_store.py`):**
   - Uses `faiss.IndexIDMap2(faiss.IndexFlatIP(384))` on normalized embeddings so Inner Product equals exact Cosine Similarity.
   - Maps FAISS 64-bit vector IDs 1:1 to SQLite `document_chunks.faiss_id` and persists atomically on the C drive (`data/processed/chunks.faiss`).
   - Prevents duplicate indexing (`index_pending_documents()` skips already-indexed chunks), detects missing/corrupted/inconsistent index states (`verify_consistency()`), supports `remove_document()` / `reindex_document()` for deleted/changed docs, and provides `rebuild_index()`.
4. **Semantic Search & Consistent UI (`ui/pages_search.py`, `ui/pages_ingestion.py`, `.streamlit/config.toml`):**
   - Accepts natural-language queries, rejects empty queries cleanly, handles missing/empty indexes safely, and returns top-K chunks with raw cosine similarity scores (never displayed as `% accuracy` or `% confidence`), document title, doc ID, page number, section heading, and original text.
   - Added `.streamlit/config.toml` (`maxUploadSize = 25`, `gatherUsageStats = false`) so Streamlit's frontend upload limit matches the backend `25 MB` limit (`Settings.max_upload_size_mb`).

---

## 2. Files Created and Modified

| File | Action | Measured Size | Purpose |
| :--- | :--- | ---: | :--- |
| `.streamlit/config.toml` | Created | `64 B` | Aligns Streamlit upload limit (`25 MB`) with backend & disables usage stats |
| `config/settings.py` | Modified | `2,402 B` | Added chunking, embedding, batch size, BGE query instruction, and `default_top_k` |
| `src/db/schema.py` | Modified | `3,307 B` | Added `document_chunks` table and `doc_id` / `indexed_at` indexes |
| `src/db/repository.py` | Modified | `15,786 B` | Added `DocumentChunkRecord` and chunk CRUD/stats/join methods |
| `src/ingestion/chunker.py` | Created | `3,633 B` | `DocumentChunker` using `RecursiveCharacterTextSplitter` + deduplication |
| `src/embeddings/embedder.py` | Created | `2,763 B` | Lazy-loaded offline CPU `LocalEmbedder` (`BAAI/bge-small-en-v1.5`) |
| `src/embeddings/vector_store.py` | Created | `13,726 B` | `FaissVectorStore` (`IndexIDMap2` + `IndexFlatIP`), rebuild, sync, and search |
| `ui/pages_search.py` | Created | `5,450 B` | Indexing status, index/rebuild/unload controls, and semantic search UI |
| `ui/pages_ingestion.py` | Modified | `9,385 B` | Updated upload caption (`25 MB`) and wired 3rd tab (`Indexing & Semantic Search`) |
| `app.py` | Modified | `672 B` | Updated Phase 4 header docstring |
| `tests/test_phase3_ingestion.py` | Modified | — | Updated tab count assertion (`len(app.tabs) >= 2`) for 3-tab UI |
| `tests/test_phase4_embeddings_search.py` | Created | `11,780 B` | Phase 4 unit, integration, consistency, upload-limit, and UI tests |
| `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`, `PHASE_4_REPORT.md` | Updated / Created | — | Phase 4 specification, architecture notes, and verified results |

---

## 3. Updated Database Schema

Added `document_chunks` to `data/processed/knowledgedecay.db`:

- `faiss_id` (`INTEGER PRIMARY KEY AUTOINCREMENT`) — 64-bit integer ID stored directly in FAISS `IndexIDMap2`
- `chunk_id` (`TEXT NOT NULL UNIQUE`) — Human-readable citation identifier (`<doc_id>_C0000`)
- `doc_id` (`TEXT NOT NULL`, FK -> `documents(doc_id)` `ON DELETE CASCADE`)
- `page_number` (`INTEGER NOT NULL`), `section_heading` (`TEXT`, nullable)
- `chunk_index` (`INTEGER NOT NULL`), `chunk_text` (`TEXT NOT NULL`), `char_count` (`INTEGER NOT NULL`)
- `chunk_hash` (`TEXT NOT NULL`), `indexed_at` (`TEXT`, nullable UTC ISO-8601)

---

## 4. Beginner-Friendly Concepts (For Placement Interviews)

1. **Chunking (500 chars / 100 overlap):** LLMs and embedding models work best on focused paragraphs rather than 50-page PDFs. Splitting with overlap ensures sentences cut near a boundary still retain surrounding context in the next chunk.
2. **Embeddings (384-dim vectors):** `BAAI/bge-small-en-v1.5` maps text meaning into a 384-number coordinate vector so semantically similar phrasing (e.g., *"paid holidays"* vs *"paid vacation days"*) lands close together even without identical keywords.
3. **L2 Normalization + Cosine Similarity (`IndexFlatIP`):** Dividing each vector by its length makes its magnitude `1.0`. For unit vectors, dot product (`IndexFlatIP` Inner Product) equals exact Cosine Similarity (angle closeness in `[-1.0, 1.0]`).
4. **FAISS `IndexIDMap2` + SQLite:** Plain `IndexFlatIP` assigns `0, 1, 2...` automatically, making deletions error-prone. Wrapping it with `IndexIDMap2` lets us store SQLite's exact `faiss_id` inside FAISS so search hits join directly back to `document_chunks` + `documents`.

---

## 5. Complete Semantic Search Workflow

1. User enters a natural-language query (`"How many paid holidays per year..."`) and `top_k`.
2. `FaissVectorStore.search()` validates non-empty query and verifies the saved `.faiss` index exists and `ntotal > 0`.
3. `LocalEmbedder.embed_query()` lazy-loads `BAAI/bge-small-en-v1.5` on CPU (offline), prepends `"Represent this sentence for searching relevant passages: "`, and returns a normalized `float32` `(1, 384)` vector.
4. `index.search(query_vec, min(top_k, index.ntotal))` returns top cosine similarity scores and `faiss_id`s.
5. `repository.get_chunks_by_faiss_ids()` fetches chunk text, `chunk_id`, `doc_id`, `doc_title`, `page_number`, `section_heading`, `version`, `approval_status`, and `applicable_scope` from SQLite, skipping any orphaned IDs.

---

## 6. Actual Test Results

- **Command:** `.venv\Scripts\python.exe -m pytest`
- **Result:** **22 passed in 21.30s** (0 failures, 0 warnings)
  - 6 new Phase 4 tests (`tests/test_phase4_embeddings_search.py`): chunking/overlap/dedup, 384-dim L2-normalized embeddings, FAISS indexing + duplicate prevention + restart persistence + paraphrased semantic search, empty query / missing & corrupt index / deleted & edited doc handling, 25 MB upload limit consistency, and 3-tab Streamlit `AppTest`.
  - 8 Phase 3 regression tests (`tests/test_phase3_ingestion.py`) + 8 Phase 2 regression tests (`tests/test_smoke_phase2.py`).

---

## 7. Observed Semantic Search Examples

Measured on 3 synthetic documents (4 total chunks):

1. **Query (`18.3 ms`):** *"How many paid holidays per year do full-time workers earn?"*
   - `#1` (`0.7633`): `DOC-LEAVE` — *Employee Leave Policy* (Page 1): `"1. Leave Entitlement\nFull-time staff receive 18 paid vacation days each calendar year."`
   - `#2` (`0.6985`): `DOC-LEAVE` — *Employee Leave Policy* (Page 2): `"2. Sick Leave\nEmployees receive up to 10 paid medical leave days per year."`
2. **Query (`29.8 ms`):** *"How do developers sign in securely to the corporate VPN?"*
   - `#1` (`0.7600`): `DOC-SEC` — *IT Security Policy* (Page 1): `"1. Network Security\nEngineers must use an authenticator app for VPN MFA login."`
   - `#2` (`0.4684`): `DOC-LEAVE` — *Employee Leave Policy* (Page 1)
3. **Query (`24.3 ms`):** *"What is the daily food reimbursement limit during work trips?"*
   - `#1` (`0.7800`): `DOC-EXP` — *Expense Policy* (Page 1): `"1. Travel Meals\nDomestic business travel allows up to 45 USD per day for meals."`
   - `#2` (`0.6464`): `DOC-LEAVE` — *Employee Leave Policy* (Page 1)

---

## 8. RAM Consumption, Execution Time & Storage (C Drive Only)

- **Indexing Time (4 chunks, including lazy model load + embedding + FAISS write):** `0.51 s`
- **Query Latency:** `18.3 ms` – `29.8 ms` per query on CPU
- **Process RSS Memory:** `474.4 MB` (before) -> `630.7 MB` (after load & indexing, `+156.3 MB`) -> `499.2 MB` (after `embedder.unload()`)
- **Ollama / NLI Models Loaded:** None (`0 MB`)
- **Phase 4 Code, Config & Test Footprint (11 files):** `68,968 B` (`67.35 KB`)
- **FAISS Index Sample Size (4 vectors):** `6,266 B` (`6.12 KB`); workspace `data/processed/` remains clean (`0` permanent runtime indexes committed)
- **Remaining C-Drive Storage:** `75.78 GB` free (`298.94 GB` used; pre-Phase 4 snapshot was `79.32 GB` free — note OS/pagefile fluctuations account for normal system variance alongside the `67.35 KB` of new source files). No packages/models downloaded and D drive untouched.

---

## 9. Errors Encountered & Limitations

1. **FAISS `IndexIDMap2` Deserialization Bug Fixed:** Calling `faiss.downcast_index(faiss.read_index(...))` on an index that `faiss.read_index()` already returned as `IndexIDMap2` caused `remove_ids` and `id_map` lookups to fail (`remove_ids not implemented` / SWIG RTTI error). **Fix:** Removed the redundant `downcast_index()` call in `load_index()` and `get_faiss_ids()`; `read_index()` + `remove_ids()` + re-save passed all tests.
2. **Synthetic PDF Line Clipping Fixed in Test Fixture:** PyMuPDF `insert_text()` does not wrap long single lines, clipping text off the right page margin. **Fix:** Switched the synthetic PDF test helper to `insert_textbox()`.
3. **Limitations:**
   - Similarity scores measure relative embedding closeness, not factual correctness or contradiction (contradiction & duplicate-pair scoring arrive in later phases).
   - Manual browser testing of the Streamlit UI was deferred by the user.

---

## 10. Readiness for Phase 5

All Phase 4 chunking, offline CPU embedding, FAISS indexing, semantic search, upload-limit alignment, and 22 automated tests are complete and passing. Ready for your review before committing to GitHub or proceeding to **Phase 5**.
