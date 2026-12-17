# KnowledgeDecay AI — Architecture Decisions

## 1. Hardware-Aware Model & Compute Split

The verified target machine has **12 GB system RAM** (~2.45 GB free during baseline inspection) and an **NVIDIA RTX 2050 with 4 GB VRAM**. Running PyTorch embeddings, DeBERTa NLI, and Llama 3.2 3B simultaneously on the GPU would exceed 4 GB VRAM and trigger OOM or heavy Windows paging.

**Decision:**
- **GPU (RTX 2050, 4 GB VRAM):** Reserved primarily for **Ollama** running `llama3.2:3b` (4-bit quantized, ~1.93 GB weights). Measured Phase 5 testing showed that using `num_ctx=2048` (with `temperature=0.1`, `max_tokens=256`) keeps the runtime at `2.3 GB` and fits **100% on GPU** (`2,303 MiB / 4,096 MiB` VRAM), whereas `num_ctx=4096` spilled 20% to CPU.
- **CPU (i5-12450HX, 8 cores / 12 threads):** Dedicated to **PyTorch CPU-only** running `BAAI/bge-small-en-v1.5` (384-dim embeddings) and `cross-encoder/nli-deberta-v3-small` (NLI classification).
- **Lazy Loading & Mutual Exclusion:** Models are loaded on demand; `LocalLLMClient.generate()` explicitly unloads `LocalEmbedder` if loaded in RAM before running Ollama inference, and supports `unload_model()` (`keep_alive=0`).

## 2. Technology Stack Decisions

| Component | Decision | Why |
| :--- | :--- | :--- |
| **Env Manager** | `uv` + Python 3.12 `.venv` | Isolates dependencies from Anaconda `base` and ensures stable prebuilt Windows ML wheels (`faiss-cpu`, `torch`, `pymupdf`). |
| **LLM Runtime** | Ollama (`127.0.0.1:11434`) | Localhost-only quantized inference with GPU acceleration and zero paid APIs. |
| **Embeddings & Search** | `sentence-transformers` + `faiss-cpu` | Fast local CPU vector indexing; `faiss-gpu` lacks official Windows pip wheels. |
| **RAG Orchestration** | `langchain-core` + `langchain-text-splitters` + Custom Python | Keeps recursive chunking standard while keeping Temporal RAG, policy ranking, auditing, and citation checks transparent and easy to study. |
| **Persistence** | SQLite + local FAISS files | Zero-server ACID metadata, version history, issue tracking, and human approval audit logs. |
| **Graph & Viz** | `NetworkX` + `Plotly` | Lightweight directed knowledge graph analysis (`supersedes`, `contradicts`, `duplicates`, `references`) and interactive Streamlit plots. |
| **UI & Testing** | `Streamlit`, `scikit-learn`, `pytest` | Rapid multi-page UI, real precision/recall/F1 evaluation, and reproducible automated tests. |

## 3. Core Algorithmic Principles

- **Semantic Similarity Is Only a Candidate Filter:** High cosine similarity does not imply duplication or contradiction. Candidate pairs are further evaluated using text hashing, metadata comparison (version, effective date, authority, scope), and NLI entailment/contradiction scores.
- **Temporal & Scope Preservation:** Historical documents and scope-specific exceptions (e.g., regional vs. global policies) are preserved rather than blindly overwritten.
- **Grounded Generation & Citation Validation:** Prompts separate trusted instructions from `<question>` and `<retrieved_sources>` (with non-destructive heuristic suspicious-line sanitization via `sanitize_passage_for_prompt`) within a conservative `1200`-token context budget (`num_ctx=2048`). Programmatic post-checks verify cited `[S#]` labels exist in retrieved evidence (retrying once or abstaining safely on invalid labels), and insufficient evidence returns an explicit abstention response. Note: syntactic label validation confirms label existence, not semantic entailment; regex filtering is not complete prompt-injection protection.
- **Untrusted Document Boundary:** Uploaded PDF/TXT content is parsed strictly as plain text data and wrapped in clear `<source>` blocks so embedded prompt-injection directives are isolated from system instructions.

## 4. Phase 3–4 Storage, Chunking & Vector Index Layout (C Drive Only)

- Project code, `.venv`, SQLite DB (`data/processed/knowledgedecay.db`), FAISS index (`data/processed/chunks.faiss`), and raw files (`data/raw/`) live inside `<PROJECT_ROOT>` on the C drive.
- Uploaded raw files are stored under `<doc_id>_<sanitized_filename>` after SHA-256 duplicate verification and text extraction succeed, preventing partial/orphan files or accidental overwriting.
- SQLite uses ten normalized tables (`documents`, `document_pages`, `document_chunks`, `contradiction_findings`, `scan_state`, `duplicate_findings`, `outdated_findings`, `correction_suggestions`, `correction_review_history`, `health_snapshots`) with parameterized `sqlite3` queries (no ORM) and `@contextmanager` connection closure. Document/chunk/finding/metadata deletes or edits mark linked `correction_suggestions` as `stale` (with inside-transaction approval freshness rechecks and non-restoring revalidation) rather than cascade-deleting audit records, so original documents stay unmodified and immutable `correction_review_history` survives even after source deletion. `health_snapshots` and `*_assessed_docs` in `scan_state` are recorded strictly after real completed analysis scans so dashboard coverage and trends never show fabricated data.
- `document_chunks.faiss_id` (`INTEGER PRIMARY KEY AUTOINCREMENT`) serves as the explicit 64-bit ID inside `faiss.IndexIDMap2(faiss.IndexFlatIP(384))`, keeping vector IDs and SQLite chunks synchronized and allowing clean removal or rebuild when documents change or are deleted.
- `LocalEmbedder` and `LocalNLIClassifier` lazy-load offline on CPU; `ContradictionDetector`, `DuplicateDetector`, and `OutdatedDetector` reconstruct vectors directly from FAISS `IndexIDMap2`, unload Ollama/embedder before loading DeBERTa NLI (`batch_size=8`), and unload NLI in `finally`.
- `DuplicateDetector` checks exact SHA-256 hashes on SQLite `document_chunks` and `document_pages` (since `DocumentChunker` collapses identical chunks within a document) and guards semantic similarity (`0.85`) with numeric/negation checks and NLI entailment. `OutdatedDetector` pre-filters historical, draft, future-effective, and separate-scope documents prior to NLI and enforces authority-tier + effective-date + supersession rules so equal-authority conflicts and missing dates remain flagged for human review.
- `TemporalRAGPipeline` (`src/rag/temporal_rag.py`) layers deterministic temporal query parsing (`parse_temporal_query`), bounded FAISS candidate expansion (`20` to `50`), historical/supersession eligibility filtering, cycle detection, and same-scope CPU NLI conflict suppression on top of Phase 6's `sanitize_passage_for_prompt`, `validate_citations`, and `2048`-token context budgeting. `LocalEmbedder` and `LocalNLIClassifier` unload before `LocalLLMClient.generate()` runs `llama3.2:3b`.
- `KnowledgeGraphService` (`src/graph/knowledge_graph.py`) rebuilds an in-memory NetworkX `MultiDiGraph` from SQLite as the single source of truth (filtering `outdated_findings` strictly to `reference_date` and reusing FAISS `IndexIDMap2` vectors without reloading BGE/NLI/Ollama). Relationship provenance strictly distinguishes `explicit_metadata` (`supersedes`), `machine_detected` (`references`, `outdated_against`, `contradicts`, `duplicates`, retaining `review_status` unless explicitly human-confirmed), and `inferred_similarity` (`related_to`). Impact analysis runs level-order BFS (`O(V + E)` traversal plus `O(E log E)` equal-depth edge-priority sorting, where shortest path depth always takes precedence) up to `max_depth`, while bounding `related_to` similarity links to depth-1 advisory reviews.
- Ollama binary/models and Hugging Face / PyTorch / uv caches remain in standard C-drive user locations.
- No files, models, or caches are placed on D drive.
