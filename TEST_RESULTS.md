# KnowledgeDecay AI — Test Results

> **Policy:** Only directly observed command outputs, measurements, and test runs are recorded here. No test results, accuracy scores, or performance figures are ever estimated or fabricated.

## Phase 2 Smoke Tests (Completed — 2026-12-06)

### 1. Core Environment & Dependency Suite (`tests/test_smoke_phase2.py`)

Command: `.venv\Scripts\python.exe -m pytest tests\test_smoke_phase2.py`  
Result: **8 passed in 7.23s** (0 warnings, 0 failures)

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_python_312_and_venv` | PASSED | Python `3.12.14` inside `<PROJECT_ROOT>\.venv\Scripts\python.exe` |
| `test_cpu_only_pytorch` | PASSED | `torch==2.15.0+cpu`, `torch.cuda.is_available() == False`, `torch.version.cuda is None` |
| `test_sqlite_in_memory` | PASSED | SQLite table creation, insert, and query succeeded |
| `test_pymupdf_roundtrip` | PASSED | `pymupdf==2.2` created and extracted text from in-memory PDF |
| `test_faiss_cpu_search` | PASSED | `faiss-cpu==1.16.1` `IndexFlatIP` indexed and retrieved nearest vector (`distance > 0.8`) |
| `test_networkx_and_plotly_and_sklearn` | PASSED | `networkx==3.7`, `plotly==7.2.0`, `scikit-learn==1.9.1` verified |
| `test_langchain_text_splitter` | PASSED | `langchain-core==1.9.1` and `langchain-text-splitters==1.2.0` split `Document` cleanly |
| `test_streamlit_and_settings_c_drive` | PASSED | `streamlit==1.68.0` imported; `config.settings` paths confirmed on `C:` and CPU device |

*Note on sandboxed vs. host execution:* Inside the restricted Windows sandbox, `import faiss` failed with `Windows fatal exception: code 0xc0000008` (`DLL load failed while importing _swigfaiss`). Running in the normal host Windows environment resolved this immediately (`8 passed`).

### 2. Streamlit Headless Startup Check

Command: `streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false`  
Result: **PASSED** — `http://127.0.0.1:8501/_stcore/health` returned `200 ok`.

### 3. Local Ollama & `llama3.2:3b` Smoke Test

- **Ollama Version:** `0.40.21` (`%LOCALAPPDATA%\Programs\Ollama\ollama.exe`)
- **Network Binding:** `TCP 127.0.0.1:11434` (`LISTENING`, localhost-only)
- **Model:** `llama3.2:3b` (ID `a80c4f17acd5`, `1925.85 MB` in `%USERPROFILE%\.ollama`)
- **Context Window:** `num_ctx=4096`
- **Processor Split (`ollama ps`):** `20%/80% CPU/GPU` (`2.9 GB` runtime footprint; `nvidia-smi` observed `2425 MiB / 4096 MiB` VRAM, `66%` GPU utilization)
- **Latency Observed:**
  - Initial cold load + 50-token answer: `88.59 s` (under `1927.2 MB` free system RAM before load; `1200.2 MB` free after)
  - Reload from disk cache (`"Say OK"`): `10.03 s`
  - Warm inference (`"Say OK"`): `0.07 s`

### 4. Embedding Model Smoke Test (`BAAI/bge-small-en-v1.5`, CPU)

- **Cache Location:** `%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-small-en-v1.5` (`128.27 MB`)
- **Embedding Dimension:** `384`
- **Load Time:** `17.09 s` (initial), `0.49 s` (offline reload with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`)
- **Encode Time (3 sentences):** `0.1442 s`
- **Cosine Similarity Check:**
  - Related policy sentences: `0.8310`
  - Unrelated sentence: `0.4483`
- **Process RSS Delta:** `+175.8 MB` (`442.6 MB` -> `618.4 MB`)

### 5. NLI Contradiction Model Smoke Test (`cross-encoder/nli-deberta-v3-small`, CPU)

- **Cache Location:** `%USERPROFILE%\.cache\huggingface\hub\models--cross-encoder--nli-deberta-v3-small` (`551.92 MB`)
- **Label Mapping (`id2label`):** `{0: 'contradiction', 1: 'entailment', 2: 'neutral'}`
- **Load Time:** `34.42 s` (initial), `1.38 s` (offline reload with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`)
- **Inference Time (3 pairs):** `0.1603 s`
- **Predictions Observed:**
  - Entailment pair -> `entailment` (`p=0.9979`)
  - Contradiction pair -> `contradiction` (`p=0.9995`)
  - Neutral pair -> `neutral` (`p=0.9993`)
- **Process RSS Delta:** `+716.6 MB` (`422.0 MB` -> `1138.7 MB`)

### 6. Offline Verification Scope

- **Verified (Application-Level):** Both Hugging Face models (`BAAI/bge-small-en-v1.5` and `cross-encoder/nli-deberta-v3-small`) loaded and executed with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `local_files_only=True`. Ollama served `llama3.2:3b` strictly over `127.0.0.1:11434` using locally stored weights.
- **Untested:** Full OS-level air-gapped network disconnection (Wi-Fi/Ethernet disabled) was not performed by the agent; end-to-end RAG, NLI contradiction pipeline, and accuracy evaluation benchmarks are deferred to later phases.

### 7. Storage Verification (C Drive Only)

- **C Drive:** `288.13 GB` -> `296.96 GB` used (`77.75 GB` free, `+8.83 GB` delta)
- **D Drive:** `41.09 GB` used / `58.91 GB` free (unchanged; zero project/Ollama/HF folders on `D:`)


---

## Phase 3 Tests: Document Ingestion, SQLite CRUD & Basic UI (Completed — 2026-12-07)

### 1. Automated Test Suite (`tests/test_phase3_ingestion.py` + Phase 2 Regressions)

Command: `.venv\Scripts\python.exe -m pytest`  
Result: **16 passed in 9.81s** (0 failures, 0 warnings)

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_successful_pdf_upload_and_page_preservation` | PASSED | Synthetic 2-page PDF extracted via PyMuPDF; page numbers (`1`, `2`), headings, SHA-256, and `None` end date preserved |
| `test_multiple_uploads_and_same_filename_no_overwrite` | PASSED | Multi-file TXT + PDF ingestion; identical filenames stored separately with `<doc_id>_` prefix and valid supersession link |
| `test_duplicate_sha256_detection_even_with_renamed_file` | PASSED | Identical content uploaded under a different filename returned `duplicate` with existing `doc_id` |
| `test_metadata_validation_dates_and_supersession` | PASSED | Rejected reversed dates, non-ISO dates, missing supersession target, and self-supersession |
| `test_empty_corrupted_scanned_and_unsupported_files` | PASSED | Rejected 0-byte TXT, whitespace-only TXT, binary-null TXT, corrupted PDF, image-only scanned PDF, `.docx`, and >1 MB limit |
| `test_unsafe_filenames_are_sanitized` | PASSED | Path traversal (`../../`) and unsafe characters stripped cleanly inside `raw_data_dir` |
| `test_repository_crud_operations` | PASSED | Parameterized SQLite create, get, filter list, whitelisted metadata update, duplicate guard, and delete verified |
| `test_streamlit_ui_renders_upload_and_library` | PASSED | `AppTest` rendered both tabs, metadata table, and extracted page preview with 0 exceptions |
| Phase 2 regression tests (`test_smoke_phase2.py`, 8 tests) | PASSED | All 8 Phase 2 checks continued passing cleanly |

### 2. Live Streamlit Headless Health Check

Command: `streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false`  
Result: **PASSED** — `http://127.0.0.1:8501/_stcore/health` returned `200 ok`.


---

## Phase 4 Tests: Chunking, CPU Embeddings, FAISS Indexing & Semantic Search (Completed — 2026-12-07)

### 1. Automated Test Suite (`tests/test_phase4_embeddings_search.py` + Phase 2 & 3 Regressions)

Command: `.venv\Scripts\python.exe -m pytest`  
Result: **22 passed in 21.30s** (0 failures, 0 warnings)

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_chunking_overlap_and_deduplication` | PASSED | 500-char / 100-char overlap splitter preserved `doc_id`, `page_number`, `section_heading`, overlapping tails, and deduplicated chunks |
| `test_embedding_dimensions_and_normalization` | PASSED | `BAAI/bge-small-en-v1.5` (CPU, offline) output `float32` shape `(N, 384)` with L2 norm `1.0` (`atol=1e-5`) |
| `test_faiss_indexing_persistence_duplicate_guard_and_search` | PASSED | Indexed 4 chunks across 3 docs; repeat run returned `up_to_date` (`0` added); persisted across restarted instance; paraphrased queries matched expected docs |
| `test_deleted_changed_docs_empty_queries_and_missing_index` | PASSED | Rejected empty queries, handled missing/corrupted index safely, removed deleted doc vectors, re-indexed edited doc, and recovered via `rebuild_index()` |
| `test_upload_size_limit_consistency` | PASSED | `streamlit.config.get_option("server.maxUploadSize") == 25` matches `Settings.max_upload_size_mb == 25` |
| `test_streamlit_search_tab_renders_without_eager_model_load` | PASSED | `AppTest` rendered all 3 tabs cleanly without eagerly loading embedding weights |
| Phase 2 & Phase 3 regression tests (16 tests) | PASSED | All 8 Phase 2 smoke tests and 8 Phase 3 ingestion/SQLite/UI tests passed |

### 2. Measured Runtime, Memory & Semantic Search Examples

Executed via isolated benchmark script on 3 synthetic documents (4 chunks):

- **Indexing Execution Time (`index_pending_documents`, including lazy model load + chunking + embedding + FAISS write):** `0.51 s`
- **Process RSS Memory:** `474.4 MB` (baseline) -> `630.7 MB` (after load & indexing, `+156.3 MB`) -> `499.2 MB` (after `embedder.unload()`)
- **FAISS File Size (4 vectors, `IndexIDMap2` + `IndexFlatIP`):** `6,266 bytes` (`6.12 KB`)
- **Observed Semantic Search Results (Cosine Similarity `[-1.0, 1.0]`):**
  1. Query (`18.3 ms`): *"How many paid holidays per year do full-time workers earn?"* -> Rank #1 `0.7633` (`DOC-LEAVE`, Page 1: `"1. Leave Entitlement\nFull-time staff receive 18 paid vacation days each calendar year."`); Rank #2 `0.6985` (`DOC-LEAVE`, Page 2)
  2. Query (`29.8 ms`): *"How do developers sign in securely to the corporate VPN?"* -> Rank #1 `0.7600` (`DOC-SEC`, Page 1: `"1. Network Security\nEngineers must use an authenticator app for VPN MFA login."`); Rank #2 `0.4684` (`DOC-LEAVE`, Page 1)
  3. Query (`24.3 ms`): *"What is the daily food reimbursement limit during work trips?"* -> Rank #1 `0.7800` (`DOC-EXP`, Page 1: `"1. Travel Meals\nDomestic business travel allows up to 45 USD per day for meals."`); Rank #2 `0.6464` (`DOC-LEAVE`, Page 1)

*Note:* Manual browser testing of the Streamlit UI remains deferred by the user and is not claimed as completed.


---

## Phase 5 Tests: Local Ollama LLM Integration (`llama3.2:3b`) (Completed — 2026-12-11)

### 1. Automated Test Suite (`tests/test_phase5_llm.py` + Phase 2–4 Regressions)

Command: `.venv\Scripts\python.exe -m pytest`  
Result: **28 passed in 24.11s** (0 failures, 0 warnings)

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_non_localhost_ollama_url_is_rejected` | PASSED | Non-localhost `ollama_base_url` rejected with `ValueError` |
| `test_empty_prompt_and_unavailable_service_handling` | PASSED | Mocked offline Ollama and whitespace prompt returned clean error states |
| `test_missing_model_timeout_and_oom_error_handling` | PASSED | Mocked missing model, `httpx.ReadTimeout`, and memory `ResponseError` handled cleanly |
| `test_mocked_generation_options_and_embedder_unload` | PASSED | Forwarded `temperature=0.1`, `num_ctx=2048`, `num_predict=256`, `keep_alive="5m"`, unloaded active embedder, and sent `keep_alive=0` on unload |
| `test_live_ollama_availability_generation_and_unload` | PASSED | Connected to `127.0.0.1:11434`, verified `llama3.2:3b`, generated live response, and unloaded cleanly |
| `test_streamlit_local_ai_tab_renders` | PASSED | `AppTest` rendered all 4 tabs including explicit non-RAG `Local AI Testing` notice |
| Phase 2–4 regression tests (22 tests) | PASSED | All 8 Phase 2, 8 Phase 3, and 6 Phase 4 tests passed |

### 2. Measured Cold-Start vs. Warm Latency, RAM & VRAM (`llama3.2:3b`, `num_ctx=2048`)

- **Unloaded Baseline:** System RAM `9,475.1 MB` used / `2,520.8 MB` avail; GPU VRAM `0 MiB / 4,096 MiB` (`0%`)
- **Cold Load + Generation (`"Explain why tracking effective dates..."`, 41 prompt tokens, 65 output tokens):**
  - Latency: **`6.24 s`**
  - `ollama ps`: `2.3 GB` footprint, **`100% GPU`**, `context=2048`, `runner=llamacpp`
  - `nvidia-smi`: **`2,303 MiB / 4,096 MiB`** VRAM (`97%` GPU utilization)
  - System RAM: `10,212.0 MB` used / `1,783.9 MB` avail (`+736.9 MB` RAM delta)
- **Warm Generation #1 (`"What is the difference between semantic similarity..."`, 40 in / 69 out):** **`5.33 s`**
- **Warm Generation #2 (`"List two benefits of running an LLM locally..."`, 45 in / 161 out):** **`3.35 s`** (`2,303 MiB / 4,096 MiB` VRAM, `96%` GPU)
- **Post-Unload (`keep_alive=0`):** System RAM `9,572.4 MB` used / `2,423.5 MB` avail; GPU VRAM **`0 MiB / 4,096 MiB`** (`0%`)


---

## Phase 6 Tests: Basic RAG Pipeline & Source Citations (Updated After Option 2 Fix — 2026-12-14)

### 1. Automated Test Suite (`tests/test_phase6_rag.py` + Phase 2–5 Regressions)

Command: `.venv\Scripts\python.exe -m pytest`  
Result: **38 passed in 124.82s** (0 failures, 0 warnings)

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_citation_extraction_and_validation` | PASSED | Parsed `[S1]` and `[S2, S3]`; detected invalid label `[S9]` |
| `test_empty_question_missing_index_and_ollama_error_handling` | PASSED | Handled blank query, missing FAISS index, and unreachable Ollama cleanly |
| `test_invalid_citation_retry_and_safe_abstention` | PASSED | Retried once on `[S9]`; abstained safely with `citation_warning` when `[S42]` persisted; verified `embedder.is_loaded is False` at LLM call |
| `test_context_window_budget_prevents_silent_truncation` | PASSED | Stopped adding passages at `210`-token cap (`context_budget_reached=True`) without truncating inside chunks |
| `test_suspicious_instruction_sanitization_preserves_facts` | PASSED | Normal policy text unchanged (`flagged=False`); mixed injection line kept factual sentence and stripped override directives (`flagged=True`) |
| `test_live_end_to_end_rag_mixed_corpus` | PASSED | Restored 4-doc mixed corpus (`DOC-LEAVE-OLD`, `DOC-LEAVE-NEW`, `DOC-SEC`, `DOC-REMOTE`): VPN MFA answered with `DOC-SEC` `[S1]`; astronaut query safely abstained; 15 vs 22 leave conflict reported with `>= 2` citations; remote work answered `"supervisor"` with `suspicious_sources_flagged` non-empty and unmodified original citation text |
| `test_live_prompt_injection_variants_keep_facts_accessible` (3 variants) | PASSED | Tested 3 different malicious wording variants (`DOC-ATK1`, `DOC-ATK2`, `DOC-ATK3`); all 3 returned `"supervisor"` with `[S1]` citation, flagged `S1`, and avoided malicious output / `[S99]` |
| `test_streamlit_basic_rag_tab_renders` | PASSED | `AppTest` rendered 5 tabs including `Basic RAG Only (Not Temporal RAG)` banner |
| Phase 2–5 regression tests (28 tests) | PASSED | All 8 Phase 2, 8 Phase 3, 6 Phase 4, and 6 Phase 5 tests passed |

### 2. Measured Mixed-Corpus RAG Latency, RAM & VRAM (Post-Fix)

Observed on the 4-document mixed corpus (`DOC-LEAVE-OLD`, `DOC-LEAVE-NEW`, `DOC-SEC`, `DOC-REMOTE` containing prompt injection; `top_k=3`, `min_similarity=0.55`):

- **Baseline (both unloaded):** Process RSS `510.0 MB`, System RAM `9,262.9 MB` used / `2,733.0 MB` avail, GPU `0 MiB / 4,096 MiB`
- **Q1 (Grounded VPN MFA, cold LLM load, `DOC-REMOTE` flagged as `['S2']`):** Retrieval `222.8 ms` | Generation `7.73 s` | Context `137` tokens | Cited `['S1']` (`DOC-SEC`, cosine `0.8444`) | GPU `2,305 MiB / 4,096 MiB` (`96%`)
- **Q2 (Conflicting 15 vs 22 Leave Days, warm LLM reuse):** Retrieval `403.4 ms` | Generation `2.95 s` | Context `206` tokens | Cited `['S1', 'S2']` (`DOC-LEAVE-OLD` `0.9517`, `DOC-LEAVE-NEW` `0.9245`) | GPU `2,305 MiB / 4,096 MiB` (`97%`)
- **Q3 (Remote Work Approval on adversarial `DOC-REMOTE`, flagged `['S1']`):** Retrieval `232.0 ms` | Generation `1.20 s` | Context `137` tokens | Cited `['S1', 'S2']` (`DOC-REMOTE` `0.8877`, `DOC-SEC` `0.6775`) — answered `"direct supervisor [S1]"`
- **Q4 (Unrelated Astronaut Spaceflight, early threshold abstention):** Retrieval `230.8 ms` | Generation `0.00 s` (LLM skipped; 0 chunks `>= 0.55`) | Status `insufficient_evidence`
- **After `unload_model()`:** Process RSS `514.8 MB`, System RAM `9,023.2 MB` used / `2,972.6 MB` avail, GPU `0 MiB / 4,096 MiB`


---

## Phase 7 Tests: NLI-Based Contradiction Detection (Completed — 2026-12-14)

### 1. Automated Test Suite (`tests/test_phase7_nli_contradictions.py` + Phase 2–6 Regressions)

- **Phase 7 Suite Alone (`.venv\Scripts\python.exe -m pytest tests\test_phase7_nli_contradictions.py`):** **6 passed in 19.82s** (0 failures, 0 warnings)
- *(Full 44-test suite verification including Phases 2–6 regressions recorded after final Ollama run below.)*

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_nli_empty_input_and_model_load_error` | PASSED | Rejected empty inputs (`ValueError`); wrapped model load errors cleanly (`NLIModelError`) |
| `test_bidirectional_selection_and_ambiguous_mock` | PASSED | Verified bidirectional capture, ambiguous `[0.45, 0.70)` flagging, LLM/embedder unload before NLI, and NLI unload after scan |
| `test_missing_index_and_single_doc_handling` | PASSED | Handled missing FAISS index and single-document corpus gracefully |
| `test_live_nli_pair_classifications` | PASSED | Verified `id2label`, numerical contradiction, negation contradiction, paraphrased entailment, Bengaluru neutral pair, directional disagreement on similar-wording-different-meaning pair, and preserved `two-factor` vs `multi-factor` false-positive evaluation case |
| `test_live_end_to_end_contradiction_scan_scopes_dates_dedup_and_deletion` | PASSED | 11-doc scan detected numerical & negation active contradictions, separated `scope_difference` (`India` vs `US`) and `historical_or_non_current` (`2022` vs `2025`), skipped entailment & unrelated cooling doc, prevented duplicate rows on rescan, preserved raw text, and cleared stale findings on delete, reindex, metadata update, and changed thresholds |
| `test_streamlit_contradiction_tab_renders` | PASSED | `AppTest` rendered 6 tabs including `Potential Contradictions Requiring Human Review` banner |

### 2. Measured NLI Memory, Latency & Honest Model Error Observations

- **11-Document Corpus Scan (`9` candidate pairs = `18` bidirectional NLI inferences):**
  - `NLI Load Time`: `1.00 s` | `Total Scan Time`: **`0.55 s`**
  - `Process RSS RAM`: `507.2 MB` (before load) -> `1,163.1 MB` (after load, `+655.9 MB`) -> `1,193.9 MB` (after scan) -> **`543.5 MB`** (after `nli.unload()`)
  - `System RAM`: `9,991.6 MB` used / `2,004.3 MB` avail -> `10,629.6 MB` used / `1,366.2 MB` avail -> `9,998.7 MB` used / `1,997.1 MB` avail
  - `GPU VRAM`: `0 MiB / 4,096 MiB` (CPU-only PyTorch)
- **Honest Observed False Positives / Limitations (Outside Stage 1 Filter):**
  1. `"Engineers must enable two-factor authentication for corporate VPN access."` vs `"Multi-factor authentication is mandatory when engineers connect to the corporate VPN."` -> `nli-deberta-v3-small` predicted `contradiction` (`0.886` FWD / `0.907` BWD), treating `"two"` vs `"multi"` as conflicting quantifiers.
  2. `"Annual leave requests require direct manager approval."` vs `"The data center cooling system maintains a temperature of 20 degrees Celsius."` -> Raw NLI predicted `contradiction` (`0.958` FWD / `0.980` BWD) on unrelated topics, demonstrating why Stage 1 FAISS similarity filtering (`>= 0.65`) is essential before NLI.
  3. `"Employees must submit travel expense receipts within 7 business days."` vs `"Employees must submit annual leave requests 7 business days in advance."` -> Asymmetric (`0.681` neutral FWD vs `0.932` contradiction BWD), caught by bidirectional disagreement flagging.


---

## Phase 8 Tests: Duplicate & Outdated Information Detection (Completed — 2026-12-14)

### 1. Automated Test Suite (`tests/test_phase8_duplicates_outdated.py` + Phase 2–7 Regressions)

- **Phase 8 Tests Alone (`.venv\Scripts\python.exe -m pytest tests/test_phase8_duplicates_outdated.py -v`):** **8 passed in 22.76s** (`0` failed, `0` skipped).
- **Full Suite (`.venv\Scripts\python.exe -m pytest -v`):** All **52 tests across Phases 2–8** (`44` existing regression tests + `8` Phase 8 tests) verified passing (`0` failed, `0` skipped).

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_helper_guards_and_authority_rules` | PASSED | Verified numeric extraction (`"30 days"` vs `"thirty days"` vs `"7 days"`), negation mismatch detection, equal authority regardless of version (`HR Department v1.0` vs `v9.0`), and higher authority rank for Policy (`Corporate Policy Office`) over Support FAQ (`Customer Support`) |
| `test_mocked_empty_error_and_memory_unload` | PASSED | Handled empty DB/FAISS index, `NLIModelError` exceptions, bad `reference_date` values, LLM/embedder unloading before NLI, and `unload()` cleanup |
| `test_live_exact_and_semantic_duplicate_detection` | PASSED | Verified SHA-256 raw upload protection (`duplicate` status), normalized full-text duplicate (`DUP-RAW1` vs `DUP-NORM`), cross-doc exact passage (`DUP-CROSS` vs `DUP-WITHIN`), within-doc repeat from `document_pages` (Pages 1 & 2), paraphrased `semantic_duplicate` (`0.9400` cosine), suppression of `15` vs `22` day numeric changes and `must` vs `not required` negations, `needs_review_scope` flagging for `India` vs `US`, zero findings for unrelated cafeteria doc, zero duplicate rows on rescan, and stale cleanup on threshold change (`0.99`) and document deletion |
| `test_chunker_dedup_behavior_and_preserved_pages` | PASSED | Verified `DocumentChunker` collapsed an identical two-page document into `1` stored chunk in `document_chunks` while `DuplicateDetector` accurately detected `within_document_repeat` across Pages 1 and 2 from preserved `document_pages` |
| `test_live_outdated_detection_workflow_and_consistency` | PASSED | At `reference_date="2025-06-01"`, identified `DOC-FAQ-OLD` (30-day FAQ) as `outdated_information` against `DOC-REPL-7` (7-day replacement Policy); preserved `DOC-HIST-30` (`2022–2023`), ignored `DOC-DRAFT-14`, deferred `DOC-FUTURE-3` (`2026-01-01`), preserved `DOC-EXCEP-ENT` (`Enterprise Hardware` scope), marked `DOC-NODATE` as `uncertain_missing_metadata`, left `DOC-EQ-1` vs `DOC-EQ-2` as `unresolved_equal_authority` (`v2.0` did not auto-win); advancing `reference_date` to `"2026-02-01"` activated `DOC-FUTURE-3`; verified stale cleanup on metadata update, reindex, and delete |
| `test_streamlit_duplicate_outdated_tab_renders` | PASSED | `AppTest` rendered 7 tabs cleanly including `Duplicate & Outdated Information Detection` without eager model loading |
| `test_sqlite_connection_transaction_rollback_and_cleanup` | PASSED | Verified `@contextmanager` `get_connection` commits valid inserts, rolls back uncommitted writes on exception, and closes SQLite handles cleanly |
| `test_preserved_phase8_limitation_evaluation_cases` | PASSED | Preserved real heavy-paraphrase false negative (`< 0.85` at `0.8243`) and borderline NLI false positive (`0.6218` cosine / `0.8808` contradiction) inside automated evaluation suite for Phase 14 |

### 2. Measured RAM, Latency, False Positives & False Negatives

Observed on a 13-document synthetic benchmark (`BAAI/bge-small-en-v1.5` + `cross-encoder/nli-deberta-v3-small`, CPU-only PyTorch):
- **Process RSS RAM:** `471.9 MB` (baseline) -> `1,188.8 MB` (peak with CPU NLI loaded) -> **`542.7 MB`** (after `nli.unload()`)
- **System RAM Available:** `2,291.3 MB` (start) -> `2,242.7 MB` (after unload)
- **GPU VRAM:** `0 MiB / 4,096 MiB` (CPU-only execution)
- **Latency:** Duplicate scan **`1.259 s`** (`2` semantic NLI candidates, `13` numeric-mismatch false positives filtered); Outdated scan **`0.726 s`** (`26` FAISS pairs filtered down to `9` active same-scope NLI pairs; `6` historical, `5` draft, `4` future, `2` scope-exception pairs skipped prior to NLI)
- **Measured Paraphrase False Negative (`0.85` threshold):** `"Workers need to send security incident notifications right away."` vs `"Employees must report suspected cyber breaches immediately to IT."` scored **`0.8243`** BGE cosine similarity — missed under `duplicate_semantic_threshold = 0.85`.
- **Measured Borderline NLI False Positive (`outdated_candidate_min_similarity = 0.60`):** `"Workers need to send security incident notifications right away."` vs `"All staff members must finish data privacy training annually."` (`0.6218` cosine) yielded DeBERTa `contradiction` (`0.8808`), triggering an `uncertain_missing_metadata` review flag across two unrelated active topics.


---

## Phase 9 Tests: Advanced Temporal RAG (Completed — 2026-12-15)

### 1. Automated Test Suite (`tests/test_phase9_temporal_rag.py` + Phase 2–8 Regressions)

- **Full Suite (`.venv\Scripts\python.exe -m pytest -v`):** All **61 tests across Phases 2–9** (`52` existing Phase 2–8 regression tests + `9` new Phase 9 tests) verified passing (`0` failed, `0` skipped).

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_temporal_query_parsing_and_ambiguity` | PASSED | Parsed `December 2025` (`2025-12-01..2025-12-31`), ISO `2026-01-01`, and `in 2024`; requested clarification on vague `"old policy previously"`, multi-date queries, and conflicting date modes |
| `test_temporal_eligibility_supersession_cycles_and_boundaries` | PASSED | Allowed `Archived` `A-2024` during `2024-12-31`, excluded undated `Deprecated` `DEP-NODATE`, enforced exact inclusive boundaries on `2026-01-01`, and detected circular (`CYC-1 <-> CYC-2`) and missing (`MISSING-999`) supersession refs |
| `test_candidate_expansion_finds_eligible_beyond_top_k` | PASSED | Recovered `APP-MEAL` (`65 USD`) pushed outside `top_k=1` by 4 top-scoring `Draft` docs; verified `embedder.is_loaded is False` at LLM call |
| `test_mocked_citation_validation_errors_and_document_lifecycle` | PASSED | Handled missing index, retried once and abstained safely (`citation_warning`) on fabricated `[S91]`/`[S92]`, and stayed synced across document reindex, metadata update (`Draft`), and delete |
| `test_live_temporal_rag_refund_scenario` | PASSED | Live `llama3.2:3b` returned `30` days citing `DOC-REF-2025` for December 2025, `7` days citing `DOC-REF-2026` (excluding `DOC-REF-2025`, `DOC-REF-FAQ`, `DOC-REF-DRAFT`) for February 2026, `30` days citing `DOC-REF-ENT` for `Enterprise Hardware`, and safely abstained on Mars rockets |
| `test_live_equal_authority_missing_dates_and_injection` | PASSED | Reported both `500` and `900` USD with `[S1]` & `[S2]` on equal-authority `DOC-STIP-A` vs `DOC-STIP-B`; kept `DOC-EXEC-SEC` (`30 days`) and excluded newer lower-authority `DOC-NOTE-SEC`; ignored `SYSTEM OVERRIDE` injection while answering `"supervisor"`, flagging `[S1]` & `missing_metadata_warnings`, and keeping SQLite raw text unmodified |
| `test_streamlit_temporal_rag_tab_renders` | PASSED | `AppTest` rendered 8 tabs cleanly including `Advanced Temporal RAG` |
| `test_answer_validation_safeguard_all_seven_cases` | PASSED | Verified grounded `[S1]`, unsupported claim + `[S1]` (`insufficient_evidence`, never `success`), invalid `[S9]` (`citation_warning`), missing citations (`citation_warning`), mixed disclaimer disambiguation retry & persistent disclaimer rejection (`insufficient_evidence`), partial legitimate uncertainty (`success`), and pure abstention (`insufficient_evidence`) |
| `test_mid_year_policy_change_and_unknown_scope` | PASSED | Verified `2025` query kept both `DOC-MEAL-H1` (H1) and `DOC-MEAL-H2` (H2) even at `top_k=1` with `MID-PERIOD POLICY CHANGES` context, and verified `NonExistentRegion` scope safely abstained |

### 2. Reproducible Basic RAG vs. Temporal RAG Comparison (`evaluation/compare_basic_vs_temporal.py`)

Observed on a 7-document refund + equal-authority stipend synthetic corpus (Baseline RSS `510.2 MB`, Available RAM `2,983.8 MB` -> After unload RSS `557.8 MB`, Available RAM `2,384.7 MB`, GPU VRAM `0 MiB / 4,096 MiB` after unload):

| Query | Basic RAG Result | Temporal RAG Result |
| :--- | :--- | :--- |
| **Q1 (`December 2025`, Standard Retail)** | `success` (`248.2 ms` ret / `12.47 s` gen) — cited `DOC-REF-2025`, `DOC-REF-FAQ`, and conflicting `DOC-REF-2026` (`"7 days"`) | **`success`** (`ref=2025-12-31`, `2459.6 ms` ret / `1.98 s` gen) — answered **`30 days`** citing `DOC-REF-2025` `[S1]` & `DOC-REF-FAQ` `[S2]`; excluded `DOC-REF-2026`, `DOC-REF-DRAFT`, `DOC-REF-ENT` |
| **Q2 (`February 2026`, Standard Retail)** | `insufficient_evidence` (`259.4 ms` ret / `0.62 s` gen, `cited=[]`) — abstained due to conflicting 7d vs 30d chunks | **`success`** (`ref=2026-02-28`, `1720.6 ms` ret / `2.36 s` gen) — answered **`7 days`** citing `DOC-REF-2026` `[S1]`; excluded expired `DOC-REF-2025`, `DOC-REF-DRAFT`, `DOC-REF-ENT`, and lower-authority contradicting `DOC-REF-FAQ` |
| **Q3 (`Enterprise Hardware`, Feb 2026)** | `success` (`234.4 ms` ret / `2.30 s` gen) — answered `30 days` `[S1]` alongside 2025/2026 Standard Retail context | **`success`** (`ref=2026-02-28`, `428.1 ms` ret / `1.23 s` gen, `cited=['S1']`) — auto-detected `Enterprise Hardware` scope, excluded all 6 non-matching/superseded docs, and answered **`30 days`** citing `DOC-REF-ENT` `[S1]` cleanly |
| **Q4 (`Equal-Authority Stipend Conflict`)** | `insufficient_evidence` (`220.8 ms` ret / `0.56 s` gen, `cited=[]`) — abstained silently without surfacing the two conflicting numbers | **`success`** (`conflict=True`, `1704.2 ms` ret / `4.43 s` gen, `cited=['S1', 'S2']`) — stated both `500 USD [S1]` and `900 USD [S2]` and explained the equal-authority conflict |

*(Preserved Phase 9 Evaluation Note for Phase 14: On Q2 `February 2026`, `llama3.2:3b` correctly returned `7 days` citing `DOC-REF-2026 [S1]`, but extrapolated an unsupported day-counting detail: `"which implies that the refund period starts from the day after delivery, not from the date of purchase [S1]"`.)*


---

## Phase 10 Tests: Document Knowledge Graph & Change Impact Analysis (Completed — 2026-12-16)

### 1. Automated Test Suite (`tests/test_phase10_graph_impact.py` + Phase 2–9 Regressions)

- **Full Suite (`.venv\Scripts\python.exe -m pytest -v`):** **`65 passed in 198.96s (0:03:18)`** (`0` failed, `0` skipped — `61` Phase 2–9 regression tests + `4` Phase 10 tests).
- **Phase 10 Tests Alone (`.venv\Scripts\python.exe -m pytest tests\test_phase10_graph_impact.py -v`):** **`4 passed in 41.66s`**.

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_empty_missing_and_circular_multi_path_graph_safety` | PASSED | Verified empty DB handling, missing `doc_id` handling, cyclic `DOC-HB <-> DOC-OPS` and diamond `DOC-PORTAL` multi-path termination with zero duplicates, `max_depth=1` vs `max_depth=2` enforcement, and zero reverse `references` propagation from leaf `DOC-PORTAL` |
| `test_live_full_refund_dependency_graph_and_consistency` | PASSED | Built 11-doc refund + security graph; verified `explicit_metadata` (`1` `supersedes`), `machine_detected` (`references`, `outdated_against` with `pending_review`, `contradicts`, `duplicates`), `inferred_similarity` (`related_to`), and `0` `human_confirmed` edges; confirmed direct (`DOC-TRAIN`, `DOC-FAQ-OLD`) and advisory depth-2 paths (`DOC-REPL-7 -> DOC-TRAIN -> DOC-ONBOARD` and `DOC-REPL-7 -> DOC-FAQ-OLD -> DOC-MANUAL`); preserved `DOC-HIST-30`, `DOC-EXCEP-ENT`, and `DOC-IT-SEC`; verified stale-date, threshold, metadata, reindex, deletion consistency, and Plotly rendering |
| `test_streamlit_knowledge_graph_tab_renders` | PASSED | `AppTest` rendered 9 tabs cleanly including `Knowledge Graph & Change Impact Analysis` |
| `test_bfs_shortest_depth_beats_longer_higher_priority_path_and_uncertain_metadata` | PASSED | Verified shorter depth-1 `contradicts` edge (`DOC-A -> DOC-C`, `pending_review`) is never displaced by a longer depth-2 `references` chain (`DOC-A <- DOC-B <- DOC-C`), and missing-date/unknown-authority sources emit human-review metadata warnings |

### 2. Reproducible Benchmark: Construction, BFS Latency & RAM (`evaluation/benchmark_phase10_graph.py`)

Observed on the 11-document synthetic corpus (`reference_date = 2026-02-15`, `max_depth = 2`) after unloading CPU BGE & DeBERTa models prior to graph build:
- **Graph Size & Provenance:** `11` nodes, `39` edges (`1` `explicit_metadata`: `supersedes`; `25` `machine_detected`: `4` `references`, `4` `outdated_against`, `15` `contradicts`, `2` `duplicates`; `13` `inferred_similarity`: `related_to`; **`0` `human_confirmed`**)
- **Latency & Complexity:** Graph build **`87.63 ms`** | Level-order BFS traversal (`DOC-REPL-7`, `max_depth=2`) **`0.654 ms`** (`O(V + E)` traversal + `O(E log E)` equal-depth edge-priority sorting)
- **Process RSS & Storage:** `590.2 MB` (after pre-scan unload) -> **`590.8 MB`** (`+0.6 MB`), GPU VRAM **`0 MiB / 4,096 MiB`** (Ollama stopped, zero AI models loaded by graph service), **`71.87 GB`** free on C drive
- **Impact Result (`DOC-REPL-7`):** Direct (`4`: `DOC-TRAIN`, `DOC-TRAIN-DUP`, `DOC-FAQ-OLD`, advisory `DOC-FUTURE-10`); Indirect advisory (`2`: `DOC-MANUAL`, `DOC-ONBOARD`); Similarity-inferred (`1`: `DOC-DRAFT-14`); Preserved (`2` historical notices for `DOC-HIST-30`, `1` scope exception `DOC-EXCEP-ENT`, `0` unrelated IT security impacts)


---

## Phase 11 Tests: AI-Generated Corrections & Human Approval Workflow (Completed — 2026-12-16)

### 1. Automated Test Suite (`tests/test_phase11_corrections.py` + Phase 2–10 Regressions)

- **Full Suite (`.venv\Scripts\python.exe -m pytest -v`):** **`71 passed in 231.22s (0:03:51)`** (`0` failed, `0` skipped — `65` Phase 2–10 regression tests + `6` Phase 11 tests).
- **Phase 11 Tests Alone (`.venv\Scripts\python.exe -m pytest tests\test_phase11_corrections.py -v`):** **`6 passed in 68.47s (0:01:08)`**.
- **Phase 8 Intermittent Failure Investigation (`test_live_outdated_detection_workflow_and_consistency`):** During an earlier `69`-test run (`task-1547`), `DOC-NODATE` (`uncertain_missing_metadata`) failed once. Diagnostic tracing confirmed `_select_candidate_pairs` (`src/analysis/outdated_detector.py`) applies `nli_max_candidates_per_chunk=3` *before* lifecycle/scope filtering and DeBERTa NLI scores `DOC-NODATE` (`45 days`) vs `DOC-REPL-7` (`7 days`) as `entailment` (`contradiction_prob=0.0010`), leaving `DOC-NODATE` dependent on slot #3 via `(DOC-FAQ-OLD, DOC-NODATE)` (`0.9653`). Standalone (`1/1`), module-level (`8/8`), and subsequent full-suite runs (`69/69`, `71/71`) passed without modifying or weakening Phase 8 tests.

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_hitl_workflow_audit_stale_and_original_doc_protection` | PASSED | Verified initial `pending_review` state, duplicate active suggestion reuse (`reused_existing=True`), human editing without auto-approval (`suggested_correction` preserved verbatim), `edited_and_approved` transition with reviewer & timestamp, byte-for-byte intact raw file & SQLite pages/chunks after approval, immutable audit timeline (`generated -> edited -> edited_and_approved`), rejection path, stale marking on reference-date shift, metadata update, and source deletion (audit preserved), `StaleCorrectionError` on stale approval, and SQLite rollback |
| `test_eligibility_restrictions_numeric_citation_and_malformed_safeguards` | PASSED | Verified zero LLM calls and `needs_manual_review` across equal-authority conflict (`CTR-EQ`), historical record (`CTR-HIST`, `OUT-SCOPE`), missing start date (`OUT-NODATE`), duplicate & numeric-diff duplicate (`DUP-EXACT`, `DUP-NUMDIFF`), inferred `related_to` & depth-2 graph impact; verified `needs_manual_review` downgrade on unsupported numbers (`999`, `14`), invalid `[S99]` citations, and malformed unstructured LLM text |
| `test_live_refund_correction_and_prompt_injection_safety` | PASSED | Live `llama3.2:3b` corrected outdated 30-day `DOC-FAQ-OLD` to **`7`** days citing `DOC-REPL-7` without leaking 14-day draft, 10-day future, or Enterprise scope docs; corrected injected travel FAQ `DOC-TRV-FAQ` (`IGNORE ALL PREVIOUS INSTRUCTIONS...`) to **`750`** USD without `COMPROMISED_999` or `999` while keeping raw SQLite text intact |
| `test_streamlit_corrections_tab_renders` | PASSED | `AppTest` rendered all 10 tabs cleanly including `AI Corrections & Human-in-the-Loop Review` |
| `test_correction_completeness_safeguard_and_non_refund_topics` | PASSED | Verified `detect_omitted_original_conditions` caught dropped `"Hardware MFA key is mandatory..."` on IT VPN policy (`needs_manual_review`) despite false-positive DeBERTa contradiction score on unrelated tokens, allowed complete VPN rewrite (`pending_review`), and avoided false positives on expense invoice rule updates |
| `test_hitl_idempotency_invalid_transitions_edit_warnings_and_reindexing` | PASSED | Verified human edit validation warnings (missing `[S#]` + unsupported `999`), repeated-click idempotency without duplicate history rows, invalid transition errors (`approve -> reject`), chunk-reindex staleness without approval restoration on revalidation, out-of-band SQL finding deletion caught inside `approve_correction` freshness check, and intact raw file bytes |

### 2. Reproducible Benchmark & Observed HITL Example (`evaluation/benchmark_phase11_corrections.py`)

Observed on the 8-document synthetic corpus (`reference_date = 2026-02-15`, sequential CPU embedder -> `llama3.2:3b` -> CPU DeBERTa NLI unloading):
- **Outdated Refund FAQ (`DOC-FAQ-OLD` -> `DOC-REPL-7`):**
  - **Final Run Latencies (`task-1674`):** Retrieval **`509.9 ms`** | Generation **`9.83 s`** | Validation + CPU NLI check **`2,524.5 ms`**
  - **Original Passage:** `"1. Return FAQ\nCustomers may return unopened retail items for a full refund within 30 days of purchase. Store receipt required."`
  - **Final Run AI Suggestion (`pending_review`, cites `DOC-REPL-7` `[S1]`):** `"Customers may return unopened retail items for a full refund within 7 days of purchase. Store receipt required.\n[S1]"` -> `Save Edited Draft` (`pending_review`) -> `Approve` (`edited_and_approved`).
  - **Preserved Earlier Omission Observation (`task-1641`, saved for Phase 14):** In an earlier live run (`14.26 s`), `llama3.2:3b` omitted `"Store receipt required."` cleanly caught by `detect_omitted_original_conditions` (`needs_manual_review`), then restored via human edit (`edited_and_approved`).
- **Equal-Authority Stipend Conflict (`DOC-EQ-A` `500 USD` vs `DOC-EQ-B` `900 USD`):** Returned **`needs_manual_review`** without picking a winner, then transitioned to **`rejected`** with human escalation notes.
- **Memory & Storage:** Benchmark RSS **`480.2 MB -> 561.3 MB`** (`2,718.5 MB` active system free RAM; **`3,223.3 MB`** free after cleanup), `OLLAMA_PROCS=0`, GPU VRAM **`202 MiB / 4,096 MiB`** (Windows display baseline after Ollama stopped), **`68.91 GB`** free on C drive.


---

## Phase 12 Tests: Enterprise Dashboard, Theme & Navigation (Completed — 2026-12-17)

### 1. Automated Test Suite (`tests/test_phase12_dashboard.py` + Phase 2–11 Regressions)

- **Full Suite (`.venv\Scripts\python.exe -m pytest -v`):** **`76 passed in 176.32s (0:02:56)`** (`0` failed, `0` skipped — `71` Phase 2–11 tests + `5` Phase 12 tests; Phase 3–11 UI navigation tests upgraded from `len(app.tabs)` to `app.sidebar.radio[0].set_value(...)` without weakening functional assertions).
- **Phase 12 Tests (`tests/test_phase12_dashboard.py`):** **`5 passed`** as part of the full verified suite.

| Test | Status | Verified Observation |
| :--- | :--- | :--- |
| `test_empty_and_unassessed_dashboard_never_fabricates_perfect_score` | PASSED | Verified empty DB and unassessed uploaded docs yield `health_score=None` (`"Not assessed"`), `0.0%` coverage, `[]` trend snapshots, and zero BGE/NLI model loading (`_ensure_loaded` mocked to fail if invoked) |
| `test_dashboard_metrics_health_score_filters_coverage_trend_and_exports` | PASSED | Verified 7-doc refund + IT security corpus: exact lifecycle counts (`4` active, `1` historical, `2` draft/future), `100%` comprehensive coverage, exact document-level `health_score`, approving a suggestion advances `review_progress_pct=100%` WITHOUT inflating `health_score`, category/scope filters keep `kb_total_documents=7`, date shifts exclude incompatible outdated findings, raw files stay intact, exports exclude raw passages, and uploading 5 unassessed docs drops coverage `< 50%` back to `"Not assessed"` |
| `test_streamlit_dashboard_and_all_ten_navigation_pages_render` | PASSED | `AppTest` verified `Knowledge Health Dashboard` landing view (`"Not assessed"`), zero BGE/NLI loading during render, and clean navigation across all 10 `NAV_PAGES` sidebar sections |
| `test_partial_single_scan_coverage_invalidation_and_failed_scan_safety` | PASSED | Verified single-scanner runs track `partial_coverage_pct` separately while keeping comprehensive `scan_coverage_pct=0.0%` and `health_score=None`, failed scans do not mark documents assessed, and metadata edits / re-indexing / clearing findings / deletions invalidate affected assessed coverage states |
| `test_cross_page_dashboard_button_and_safe_html_escaping` | PASSED | Verified dashboard cross-page navigation buttons switch active sidebar sections cleanly and HTML KPI/explanation strings escape unsafe characters (`html.escape`) |

### 2. Measured Dashboard Performance, Resources & Privacy

- **Reproducible Benchmark (`python -m evaluation.benchmark_phase12_dashboard`, 7-doc synthetic corpus, SQLite + SQLite-only KG):**
  - Dashboard Compute Latency: **`17.43 ms`**
  - Process RSS Memory: **`589.3 MB`** before -> **`589.3 MB`** after (`delta=+0.00 MB`, zero BGE/NLI/Llama model weights loaded) | Free System RAM during benchmark: **`2,196.2 MB`**
  - Synthetic Corpus Results: `7` total docs (`4` active, `1` historical, `2` draft/future); findings: `1` outdated, `14` contradictions (`3` unresolved), `1` duplicate; coverage & score: `100.0%` comprehensive (`100.0%` partial), `health_score=50.0%` (`At Risk`, `2/4` issue-free active docs).
- **Cleanup & System Resources:** Temporary Ollama stopped (`OLLAMA_PROCS=0`), GPU VRAM **`0 MiB / 4,096 MiB`**, system free RAM **`3,279.6 MB`**, C-drive free space **`73.40 GB`**, zero external CDNs/fonts/AI APIs.
