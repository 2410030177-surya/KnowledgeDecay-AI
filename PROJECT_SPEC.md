# KnowledgeDecay AI — Project Specification

## 1. Objective

Build a privacy-focused, fully local AI application that detects outdated, contradictory, and duplicate information in company documents using Generative AI, Temporal RAG, Natural Language Inference (NLI), and graph-based analysis.

## 2. Functional Requirements

1. **Document Ingestion & Version Tracking** *(Implemented in Phase 3)*
   - Support PDF (`PyMuPDF`) and TXT uploads (single and multi-file) with 25 MB size limit, filename sanitization, and collision-proof storage (`<doc_id>_<safe_filename>`).
   - Preserve original uploaded files untouched (`data/raw/`) and store page-level text + section headings in SQLite (`document_pages`).
   - Detect scanned/image-only PDFs without extractable text and reject gracefully without installing OCR libraries.
   - Track document ID, title, original filename, category, version, effective start/end dates, approval status, source authority, applicable scope, superseded document ID, upload timestamp, and SHA-256 hash without inventing missing metadata.
2. **Chunking, Embeddings, FAISS Indexing & Semantic Search** *(Implemented in Phase 4)*
   - Split extracted document pages via `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=100`), deduplicate identical chunks, and persist in SQLite `document_chunks`.
   - Generate 384-dim L2-normalized embeddings locally on CPU using `BAAI/bge-small-en-v1.5` (`local_files_only=True`, batch size `16`, BGE query instruction prefix for search queries).
   - Index vectors in persistent `faiss.IndexIDMap2(faiss.IndexFlatIP(384))` mapped 1:1 to `document_chunks.faiss_id`, with duplicate-index prevention, deleted/changed document synchronization, and index rebuild recovery.
   - Support natural-language semantic search returning top-K chunks with raw cosine similarity scores (never presented as accuracy/confidence percentages) and source citations.
   - Enforce consistent `25 MB` per-file upload limit across `.streamlit/config.toml` and backend `Settings`.
   - *(Implemented in Phase 8)* Exact SHA-256 duplicate checks (`exact_document_duplicate`, `exact_passage_duplicate`, `within_document_repeat` from `document_pages`) and NLI-guarded semantic duplicate detection (`src/analysis/duplicate_detector.py`).
3. **NLI Contradiction Detection** *(Implemented in Phase 7)*
   - Pre-filter cross-document candidate pairs via FAISS vector similarity (`nli_candidate_min_similarity=0.65`, `nli_max_candidates_per_chunk=3`) before running `cross-encoder/nli-deberta-v3-small` offline on CPU (`nli_batch_size=8`), reading `id2label` directly from model config.
   - Evaluate bidirectional `(A->B, B->A)` NLI predictions (`nli_contradiction_threshold=0.70`, `nli_ambiguous_threshold=0.45`), flagging directional disagreements as `ambiguous_conflict`.
   - Distinguish potential active contradictions (`potential_contradiction`) from superseded/non-approved/disjoint-date records (`historical_or_non_current`) and separate applicable scopes (`scope_difference`), storing deduplicated findings in SQLite `contradiction_findings` with cascade cleanup. Exposed via `Contradiction Detection` tab (`ui/pages_contradictions.py`).
4. **Duplicate & Outdated Information Detection** *(Implemented in Phase 8)*
   - **Duplicate Detection (`src/analysis/duplicate_detector.py`):** Preserves upload-time SHA-256 rejection in `IngestionService`, detects identical normalized document texts, cross-document identical chunks/paragraphs/sentences, and within-document repeats from preserved `document_pages` (explicitly noting that `DocumentChunker` deduplicates identical within-document chunks). Filters high-similarity (`duplicate_semantic_threshold=0.85`) FAISS candidates using numeric-token matching, negation checks, scope checks, and bidirectional CPU NLI (`duplicate_entailment_threshold=0.70`), flagging asymmetric/different-scope overlaps as `uncertain_semantic_duplicate`.
   - **Outdated Information Detection (`src/analysis/outdated_detector.py`):** Evaluates documents against an explicit `reference_date` using effective dates, approval status, explicit `superseded_doc_id`, applicable scope, and a non-version-based `source_authority` tier hierarchy (`compute_authority_rank`). Protects historical policies, unapproved drafts, future-effective policies, and valid scope exceptions from false outdated flags; marks missing-date conflicts as `uncertain_missing_metadata` and equal-authority conflicts as `unresolved_equal_authority`. Stores findings in `duplicate_findings` and `outdated_findings` with stale cleanup and renders the `Duplicate & Outdated Information` tab (`ui/pages_duplicates_outdated.py`).
5. **Basic RAG & Temporal RAG**
   - **Basic RAG** *(Implemented in Phase 6)*: `BasicRAGPipeline` (`src/rag/basic_rag.py`) retrieves top-K chunks (`rag_top_k=3`, `rag_min_similarity=0.55`) via FAISS + SQLite, unloads `LocalEmbedder`, builds a conservative-budget prompt (`rag_max_context_tokens=1200` within `num_ctx=2048`) with `<<<DOCUMENT_EVIDENCE>>>` delimiters, generates grounded answers via `llama3.2:3b`, validates `[S#]` citation existence (with 1 retry and safe abstention), reports conflicting passages side-by-side, and returns an explicit insufficient-evidence message when evidence is absent. Exposed via `Ask Your Documents (Basic RAG)` (`ui/pages_rag.py`).
   - **Temporal RAG** *(Implemented in Phase 9)*: `TemporalRAGPipeline` (`src/rag/temporal_rag.py`) parses explicit dates, month-year windows, and ambiguity/conflict rules (`parse_temporal_query`), expands FAISS candidate pools (`temporal_candidate_pool_size=20`, up to `50`), evaluates effective dates, approval status (including historically verified `Archived`/`Deprecated` records), supersession chains/cycles, scope, and `compute_authority_rank` + CPU NLI conflict resolution, surfaces excluded candidate explanations and unresolved conflicts, and generates cited `[S#]` answers via `llama3.2:3b` within `2048`-token context budgets. Exposed via `Advanced Temporal RAG` (`ui/pages_temporal_rag.py`) with optional Basic RAG baseline comparison.
6. **Graph-Based Change Impact Analysis** *(Implemented in Phase 10)*
   - `KnowledgeGraphService` (`src/graph/knowledge_graph.py`) rebuilds a NetworkX `MultiDiGraph` from SQLite metadata, explicit `supersedes` links (`explicit_metadata`), auto-extracted text `references`, stored `outdated_against` (filtered strictly by `reference_date`), `contradicts`, and `duplicates` findings (`machine_detected`, preserving uncertainty/`review_status` unless explicitly marked human-confirmed), plus bounded FAISS semantic `related_to` similarity edges (`inferred_similarity`, `graph_related_min_similarity=0.72`, `graph_max_related_per_doc=3`).
   - Level-order BFS (`analyze_impact`, default `graph_default_max_depth=2`) respects dependency edge direction, avoids cycles/duplicate impacts across multi-paths, guarantees shortest BFS path depth always beats longer paths while using edge priority only to break equal-depth ties (`O(V + E)` traversal + `O(E log E)` equal-depth frontier sorting), separates inferred similarity reviews (`related_to`) and non-causal/indirect reviews from explicit metadata, preserves historical records and valid scope exceptions, and warns on draft, future-effective, or missing-metadata sources. Exposed with Plotly visualization via `Knowledge Graph & Change Impact` (`ui/pages_knowledge_graph.py`).
7. **AI-Generated Corrections with Citation Validation** *(Implemented in Phase 11)*
   - `CorrectionEngine` (`src/rag/correction_engine.py`) generates grounded revision suggestions for eligible `outdated`, `contradiction`, `duplicate`, and `graph_impact` findings using Temporal RAG evidence (`correction_top_k=3`, `correction_min_similarity=0.50`, `correction_max_context_tokens=1200`) and local `llama3.2:3b` (`num_ctx=2048`), while forcing equal-authority conflicts, missing-date cases, historical policies, valid scope exceptions, drafts/future-effective sources, duplicate consolidation checks, and graph-inferred edges into `needs_manual_review`.
   - Validates structured output, `[S#]` citation existence & applicability, unsupported numeric claims, omitted unrelated original requirements/conditions (`detect_omitted_original_conditions`), insufficient-evidence disclaimers, prompt-injection sanitization, and optional CPU NLI contradiction/completeness signals (without ever claiming syntactic checks or NLI prove factual completeness/truth).
8. **Human Approval Workflow & Dashboard** *(HITL Workflow Implemented in Phase 11; Enterprise UI & Dashboard Implemented in Phase 12)*
   - SQLite `correction_suggestions` and immutable `correction_review_history` tables store pending suggestions, separate human edits (with non-blocking edit validation warnings and zero auto-approval), explicit `approved` / `edited_and_approved` / `rejected` / `needs_manual_review` / `stale` states, reviewer labels (local audit tags only, not RBAC), review timestamps, idempotent click guards, inside-transaction approval freshness checks, and non-restoring stale invalidation across deletions, metadata updates, chunk reindexing, finding clears, and `reference_date` shifts.
   - Exposed in `AI Corrections & Human Review` (`ui/pages_corrections.py`) inside the 10-section dark-navy sidebar-navigated Streamlit application (`ui/theme.py`, `.streamlit/config.toml`), where only the active selected section renders on rerun.
   - **Knowledge Health Dashboard** (`src/analysis/health_dashboard.py`, `ui/pages_dashboard.py`) serves as the default landing page computing real SQLite counts, category/scope/status/finding/reference-date filters, transparent document-level Knowledge Health Score (`100 * issue-free eligible assessed docs / total eligible assessed docs`, gating score display at `>= 50%` comprehensive scan coverage across contradiction, duplicate, and outdated scanners while reporting partial coverage separately, showing `Not assessed` below 50% coverage, and separating correction review progress from actual document health), Plotly distributions, genuine `health_snapshots` trend charts (with incompatible reference-date snapshot counts tracked separately), explainable rule-based priority queue navigation, lightweight local system status without loading AI weights, and Markdown/CSV summary exports (without raw document contents).
- **Local Generative LLM (`src/rag/llm_client.py`):** *(Implemented in Phase 5)*
  - Wraps local Ollama (`127.0.0.1:11434`) running `llama3.2:3b` (`temperature=0.1`, `num_ctx=2048`, `num_predict=256`, `timeout=120s`, `keep_alive="5m"`).
  - Enforces localhost-only URLs, unloads CPU embeddings before LLM calls when loaded, handles offline/missing-model/timeout/memory errors gracefully, and supports explicit `keep_alive=0` unloading.
  - Includes a clearly labeled non-RAG `Local AI Testing` tab (`ui/pages_llm.py`) in Streamlit.
9. **Evaluation & Benchmarking**
   - Measure detection accuracy (`scikit-learn` precision, recall, F1) on synthetic labeled documents.
   - Never fabricate accuracy scores, benchmarks, or test outputs.

## 3. Privacy, Security & Offline Constraints

- Zero paid APIs or mandatory cloud services.
- Fully local AI processing; offline operation after initial model downloads.
- Localhost-only service bindings (`127.0.0.1:11434` for Ollama, local Streamlit).
- Use only synthetic or public documents during development.
- Disable optional telemetry where supported (`ANONYMIZED_TELEMETRY=false`, `STREAMLIT_BROWSER_GATHER_USAGE_STATS=false`, `HF_HUB_DISABLE_TELEMETRY=1`).
- Treat uploaded documents strictly as untrusted data; never execute instructions embedded inside document text (prompt-injection awareness).
- Never commit raw/confidential documents, SQLite databases, vector indexes, `.env`, virtual environments, or model files to Git.

## 4. Storage & Hardware Constraints

- **Storage:** C drive only (`<PROJECT_ROOT>` and standard C-drive user caches). Zero project files or caches on D drive.
- **Hardware:** Windows 11, Intel Core i5-12450HX, 12 GB RAM, NVIDIA RTX 2050 (4 GB VRAM).
- **Execution Policy:** Run embeddings and NLI on CPU; reserve GPU VRAM primarily for Ollama; lazy-load models and avoid running all models simultaneously; support CPU fallback.
