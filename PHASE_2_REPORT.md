# KnowledgeDecay AI — Phase 2 Completion Report

**Date:** 2026-12-06  
**Status:** Phase 2 Complete (Awaiting explicit user approval for Phase 3)  
**Policy:** Every version, size, latency, memory figure, and test result below was directly observed in Phase 2 command outputs. Nothing has been estimated or fabricated.

---

## 1. Completed Setup Tasks

1. Provisioned an isolated **Python 3.12.14** runtime via `uv 0.12.5` and created `.venv` inside `<PROJECT_ROOT>\.venv`. Existing Python `3.13.7` and Anaconda (`base`, `anaconda3`) installations remained untouched.
2. Generated reproducible dependency lockfile (`uv.lock`) from `pyproject.toml` and synced **103 packages**, configured with **CPU-only PyTorch** (`https://download.pytorch.org/whl/cpu`).
3. Installed official **Ollama `0.40.21`** via `winget` (`Ollama.Ollama`) onto the C drive, verified localhost-only binding (`127.0.0.1:11434`), and pulled `llama3.2:3b`.
4. Downloaded and verified CPU inference and offline cache reloading for `BAAI/bge-small-en-v1.5` and `cross-encoder/nli-deberta-v3-small` on the C drive.
5. Created the modular project foundation (`app.py`, `config/`, `src/`, `ui/`, `tests/`, `data/`, `evaluation/`, `docs/`, `pyproject.toml`, `.env.example`, `.gitignore`, `README.md`, `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`).
6. Ran all Phase 2 smoke tests individually and verified C-drive-only storage compliance.

---

## 2. Installed Software & Dependency Versions

### System & Runtime Software
- **OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`)
- **CPU:** 12th Gen Intel Core i5-12450HX (8 cores / 12 logical processors)
- **GPU:** NVIDIA GeForce RTX 2050 (4096 MiB VRAM, Driver `581.86`, max CUDA `13.0`)
- **Python (Project `.venv`):** `3.12.14` (`%APPDATA%\uv\python\cpython-3.12.14-windows-x86_64-none\python.exe`)
- **Package Manager:** `uv 0.12.5`
- **Git:** `2.51.0.windows.2`
- **Ollama:** `0.40.21` (`%LOCALAPPDATA%\Programs\Ollama\ollama.exe`)

### Core Python Dependencies (`.venv`, 103 Packages Total)
- **Deep Learning & Transformers:** `torch==2.15.0+cpu`, `sentence-transformers==6.3.0`, `transformers==5.26.0`, `huggingface-hub==2.6.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `onnxruntime==1.32.0`
- **Vector Search & LLM Client:** `faiss-cpu==1.16.1`, `ollama==0.6.5`
- **LangChain Components:** `langchain-core==1.9.1`, `langchain-text-splitters==1.2.0`
- **PDF & Data Processing:** `pymupdf==2.2`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `pydantic==2.14.4`, `pydantic-settings==2.16.4`
- **Graph, Visualization & Evaluation:** `networkx==3.7`, `plotly==7.2.0`, `scikit-learn==1.9.1`
- **Frontend & Testing:** `streamlit==1.68.0`, `pytest==9.2.0`
- **Database:** Python standard library `sqlite3`

---

## 3. AI Model Details

| Role | Model Identifier | Source / License | Execution Target | Measured Disk Size |
| :--- | :--- | :--- | :--- | :--- |
| **Local Generative LLM** | `llama3.2:3b` (`a80c4f17acd5`) | Ollama Registry / Meta Llama 3.2 Community License | GPU + CPU (`20% CPU / 80% GPU` via Ollama) | `1,925.85 MB` (`%USERPROFILE%\.ollama`) |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` (384-dim) | Hugging Face Hub / MIT | CPU (`device="cpu"`) | `128.27 MB` |
| **NLI Contradiction Model** | `cross-encoder/nli-deberta-v3-small` | Hugging Face Hub / Apache-2.0 | CPU (`device="cpu"`) | `551.92 MB` |

---

## 4. Smoke Test Results

### 4.1 Core Environment & Libraries (`tests/test_smoke_phase2.py`)
- **Command:** `.venv\Scripts\python.exe -m pytest tests\test_smoke_phase2.py`
- **Result:** **8 passed in 7.23s** (0 warnings, 0 failures)
  1. `test_python_312_and_venv` — PASSED (Python `3.12.14` inside `.venv` on `C:`)
  2. `test_cpu_only_pytorch` — PASSED (`torch==2.15.0+cpu`, `torch.cuda.is_available() == False`, `torch.version.cuda is None`)
  3. `test_sqlite_in_memory` — PASSED (SQLite table create, insert, and select)
  4. `test_pymupdf_roundtrip` — PASSED (`pymupdf==2.2` in-memory PDF creation and text extraction)
  5. `test_faiss_cpu_search` — PASSED (`faiss-cpu==1.16.1` `IndexFlatIP` nearest-neighbor search, `distance > 0.8`)
  6. `test_networkx_and_plotly_and_sklearn` — PASSED (`networkx==3.7` directed edge check, `plotly==7.2.0`, `scikit-learn==1.9.1`)
  7. `test_langchain_text_splitter` — PASSED (`langchain-core==1.9.1` + `langchain-text-splitters==1.2.0` split `Document`)
  8. `test_streamlit_and_settings_c_drive` — PASSED (`streamlit==1.68.0`, `config.settings` paths on `C:`, CPU device defaults)

### 4.2 Streamlit Headless Startup
- **Command:** `streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false`
- **Result:** **PASSED** — `http://127.0.0.1:8501/_stcore/health` returned `200 ok`.

### 4.3 Ollama Local LLM (`llama3.2:3b`, `num_ctx=4096`)
- **Local Binding:** `TCP 127.0.0.1:11434` (`LISTENING`, localhost-only)
- **Local Model List (`client.list()`):** `['llama3.2:3b']`
- **Cold Load + 50-Token Generation:** `88.59 s` (`prompt_eval_count=44`, `eval_count=50`)
- **Reload from Disk Cache (`"Say OK"`):** `10.03 s`
- **Warm Inference (`"Say OK"`):** `0.07 s`
- **Unload Check:** `keep_alive=0` completed cleanly.

### 4.4 Embedding Model (`BAAI/bge-small-en-v1.5`, CPU)
- **Embedding Dimensions:** `384`
- **Initial Load Time:** `17.09 s`
- **Encode Latency (3 sentences):** `0.1442 s`
- **Cosine Similarity:** Related policy sentences = `0.8310`; Unrelated sentence = `0.4483`
- **Offline Reload (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`):** `0.49 s`, output shape `(1, 384)`

### 4.5 NLI Contradiction Model (`cross-encoder/nli-deberta-v3-small`, CPU)
- **Config `id2label`:** `{0: 'contradiction', 1: 'entailment', 2: 'neutral'}`
- **Initial Load Time:** `34.42 s`
- **Inference Latency (3 pairs):** `0.1603 s`
- **Predictions:**
  - Entailment pair -> `entailment` (`p=0.9979`)
  - Contradiction pair -> `contradiction` (`p=0.9995`)
  - Neutral pair -> `neutral` (`p=0.9993`)
- **Offline Reload (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`):** `1.38 s`, predicted `contradiction`

---

## 5. Measured RAM & GPU Usage

Tests were executed individually to keep memory usage bounded:

| Component Tested | System RAM Before / After | Process / Runtime Memory | GPU / VRAM (`nvidia-smi` & `ollama ps`) |
| :--- | :--- | :--- | :--- |
| **`llama3.2:3b` (`num_ctx=4096`)** | Used: `10,068.7 MB` -> `10,795.7 MB` (`+727.0 MB`)<br>Avail: `1,927.2 MB` -> `1,200.2 MB` | Ollama `ps` size: `2.9 GB` (`20% CPU / 80% GPU`) | `2,425 MiB / 4,096 MiB` VRAM, `66%` GPU utilization |
| **`BAAI/bge-small-en-v1.5` (CPU)** | Avail: `1,846.7 MB` -> `1,672.7 MB` | Process RSS: `442.6 MB` -> `618.4 MB` (`+175.8 MB`) | `0 MiB` (CPU-only) |
| **`nli-deberta-v3-small` (CPU)** | Avail: `1,663.9 MB` -> `996.8 MB` | Process RSS: `422.0 MB` -> `1,138.7 MB` (`+716.6 MB`) | `0 MiB` (CPU-only) |

---

## 6. Actual Component-Wise Disk Storage Consumption

| Component | Exact Path on C Drive | Measured Size |
| :--- | :--- | :--- |
| Workspace total | `<PROJECT_ROOT>` (C drive) | `1,376.52 MB` |
| — Project `.venv` (subset of workspace) | `<PROJECT_ROOT>\.venv` | `1,376.28 MB` |
| Ollama application & runners | `%LOCALAPPDATA%\Programs\Ollama` (C drive) | `3,442.06 MB` |
| Ollama model store (`llama3.2:3b`) | `%USERPROFILE%\.ollama` (C drive) | `1,925.85 MB` |
| Hugging Face cache total | `%USERPROFILE%\.cache\huggingface` (C drive) | `680.33 MB` |
| — `BAAI/bge-small-en-v1.5` | `%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-small-en-v1.5` | `128.27 MB` |
| — `cross-encoder/nli-deberta-v3-small` | `%USERPROFILE%\.cache\huggingface\hub\models--cross-encoder--nli-deberta-v3-small` | `551.92 MB` |
| `uv` Python `3.12.14` runtime | `%APPDATA%\uv\python` (C drive) | `62.47 MB` |
| `uv` download cache | `%LOCALAPPDATA%\uv\cache` (C drive) | `1,291.72 MB` |

---

## 7. C-Drive-Only & Offline Verification

- **C Drive Storage Delta:** `288.13 GB` used / `86.58 GB` free (Phase 1 baseline) -> `296.96 GB` used / `77.75 GB` free (post-Phase 2) = **`+8.83 GB` net usage** (`77.75 GB` remaining free).
- **D Drive Verification:** `41.09 GB` used / `58.91 GB` free (unchanged from Phase 1). Confirmed `D:\.ollama` = `False`, `D:\huggingface` = `False`, `D:\KnowledgeDecay-AI` = `False`.
- **Offline Verification Scope:**
  - **Verified (Application Level):** Hugging Face models reloaded and executed with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `local_files_only=True`. Ollama served `llama3.2:3b` locally on `127.0.0.1:11434`.
  - **Untested:** Full OS-level air-gapped network disconnection (Wi-Fi/Ethernet adapters disabled) was not performed.

---

## 8. Errors Encountered & Solutions

1. **`_swigfaiss` DLL Load Failure (`0xc0000008`) in Restricted Sandbox:** Running `pytest` inside the agent's sandbox failed at collection with `ImportError: DLL load failed while importing _swigfaiss`. **Solution:** Verified execution directly in the host Windows environment, where all 8 tests passed.
2. **PyMuPDF `fitz` Deprecation Warning:** Importing `fitz` emitted a `FutureWarning`. **Solution:** Updated `tests/test_smoke_phase2.py` to `import pymupdf`, reducing warnings to `0`.

---

## 9. Remaining Issues & Limitations

- **Limited Free System RAM (`~1.0–1.9 GB` available during desktop activity):** Because Windows + desktop apps consume ~10 GB of the 12 GB installed RAM, `llama3.2:3b` at `num_ctx=4096` split `20% CPU / 80% GPU` with an `88.59 s` cold load. Future phases should strictly lazy-load one heavy model at a time, unload models after batch operations, and allow reducing `num_ctx` (e.g., `2048`) if RAM is constrained.
- **Hugging Face Windows Symlink Warning:** Windows Developer Mode is disabled, so Hugging Face Hub copies files rather than symlinking (space already included in the `680.33 MB` measurement).
- **Ollama Daemon State:** The temporary `ollama serve` process started during testing was stopped at the end of Phase 2; Ollama must be running locally (`127.0.0.1:11434`) before Phase 11+ LLM tests.
- **Unimplemented / Untested Application Features:** Document ingestion, SQLite schema/CRUD, FAISS indexing, duplicate/outdated/NLI pipelines, NetworkX graph analysis, Temporal RAG, human approval workflow, Streamlit dashboard pages, and accuracy benchmarks are scheduled for Phases 3–15.

---

## 10. Readiness for Phase 3

All Phase 2 environment setup, foundation files, model downloads, and smoke tests are verified and recorded in `TEST_RESULTS.md` and `PROGRESS.md`. The project is ready to proceed to **Phase 3 (Core Configuration, SQLite Schema & Repository CRUD Layer)** upon explicit user approval.
