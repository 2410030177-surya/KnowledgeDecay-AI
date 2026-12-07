# KnowledgeDecay AI — Project Progress

## Phase Checklist

- [x] **Phase 1: Environment Verification and Planning**
  - Verified hardware (i5-12450HX, 12 GB RAM, RTX 2050 4 GB VRAM, C: 86.58 GB free), Python/uv/Git/Docker status, and absence of Ollama.
  - Approved stack, C-drive-only storage policy, and 15-phase plan.
- [x] **Phase 2: Environment Setup, Project Foundation & Smoke Testing**
  - [x] Verified model identifiers, availability, and licenses (`llama3.2:3b`, `BAAI/bge-small-en-v1.5`, `cross-encoder/nli-deberta-v3-small`, `Ollama.Ollama` v0.40.21).
  - [x] Provisioned isolated Python `3.12.14` `.venv` via `uv` with `uv.lock` and CPU-only PyTorch (`2.15.0+cpu`) on C drive.
  - [x] Created modular folder structure, `pyproject.toml`, `.gitignore`, `.env.example`, `config/settings.py`, `app.py`, and core docs (`README.md`, `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`).
  - [x] Installed official Ollama `0.40.21` and pulled `llama3.2:3b` (`1925.85 MB`) on C drive (`127.0.0.1:11434`).
  - [x] Downloaded and verified CPU inference + offline loading for `BAAI/bge-small-en-v1.5` (`128.27 MB`) and `cross-encoder/nli-deberta-v3-small` (`551.92 MB`).
  - [x] Passed all 8 `pytest` smoke tests (`7.23s`), Streamlit health check (`200 ok`), and C-drive-only storage audit (`77.75 GB` free on C:, D: untouched).
- [x] **Phase 3: Document Ingestion & SQLite Database**
  - [x] Implemented `src/db/schema.py` & `src/db/repository.py` (parameterized SQLite CRUD for `documents` and `document_pages`).
  - [x] Implemented `src/ingestion/validators.py`, `src/ingestion/extractor.py` (PyMuPDF PDF + Python TXT + scanned PDF detection), and `src/ingestion/service.py` (SHA-256 duplicate check + safe C-drive storage).
  - [x] Built basic Streamlit upload & document viewer interface (`ui/pages_ingestion.py`, `app.py`).
  - [x] Added synthetic samples (`data/synthetic_corpus/`) and Phase 3 test suite (`tests/test_phase3_ingestion.py`) — 16/16 tests passed (`9.81s`).
  - [x] Created `PHASE_3_REPORT.md` and updated specs/test results. *(Awaiting user approval to commit/push or start Phase 4)*
- [x] **Phase 4: Document Chunking, Embeddings, FAISS Indexing & Semantic Search**
  - [x] Extended SQLite schema with `document_chunks` (`faiss_id` primary key + `chunk_id`, `page_number`, `section_heading`, `chunk_hash`, `indexed_at`).
  - [x] Implemented `src/ingestion/chunker.py` (`RecursiveCharacterTextSplitter`, 500 chars / 100 overlap, empty & duplicate chunk filtering).
  - [x] Implemented `src/embeddings/embedder.py` (lazy-loaded offline CPU `BAAI/bge-small-en-v1.5`, 384-dim L2-normalized, batch size 16, BGE query prefix, `unload()`).
  - [x] Implemented `src/embeddings/vector_store.py` (`faiss.IndexIDMap2(IndexFlatIP(384))`, persistence, consistency verification, duplicate-index guard, delete/reindex sync, rebuild).
  - [x] Extended Streamlit UI (`ui/pages_search.py`, `.streamlit/config.toml` aligning 25 MB upload limit across frontend & backend).
  - [x] Verified 22/22 `pytest` tests (`21.30s`), measured RAM/latency/search examples, and created `PHASE_4_REPORT.md`. *(Awaiting user approval before commit or Phase 5; manual browser testing of Phase 3/4 UI remains deferred by user)*
- [ ] **Phase 5:** Semantic similarity & duplicate detection engine.
- [ ] **Phase 6:** CPU embedding pipeline (`BAAI/bge-small-en-v1.5`) & persistent FAISS index.
- [ ] **Phase 7:** Semantic similarity & duplicate detection engine.
- [ ] **Phase 8:** Outdated information, version & effective-date decay detector.
- [ ] **Phase 9:** NLI contradiction detection engine (`cross-encoder/nli-deberta-v3-small`).
- [ ] **Phase 10:** NetworkX graph-based change impact analysis.
- [ ] **Phase 11:** Basic RAG vs. Temporal RAG engine (`llama3.2:3b`).
- [ ] **Phase 12:** AI-generated corrections, citation verification & human approval workflow.
- [ ] **Phase 13:** Streamlit Knowledge Health Dashboard UI.
- [ ] **Phase 14:** Accuracy evaluation & benchmarking (`scikit-learn` + full `pytest` suite).
- [ ] **Phase 15:** Final review, optional Docker setup, and interview study guide.
