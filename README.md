# KnowledgeDecay AI

A privacy-focused, 100% local AI application that detects outdated, contradictory, and duplicate information in company documents using Generative AI, Temporal RAG, NLI, and graph-based impact analysis.

## Key Capabilities (Planned Across 15 Phases)

- **Document Ingestion & Preservation:** PDF (PyMuPDF) and TXT parsing with SHA-256 immutable raw storage and version/date/authority/scope metadata.
- **Duplicate & Semantic Similarity Detection:** Local CPU embeddings (`BAAI/bge-small-en-v1.5`) + FAISS CPU indexing.
- **NLI Contradiction Detection:** Candidate pair filtering + `cross-encoder/nli-deberta-v3-small` with temporal, authority, and scope guards.
- **Outdated Information Detection:** Effective/expiry date tracking, supersession chains, and approval status rules.
- **Basic RAG vs. Temporal RAG:** Local `llama3.2:3b` (via Ollama) comparing standard vector retrieval against date-, authority-, and scope-aware retrieval.
- **Graph-Based Change Impact Analysis:** `NetworkX` dependency/conflict graphs with Plotly visualizations.
- **Citation-Grounded Corrections & Human Approval:** Evidence-backed fix suggestions with strict citation validation, uncertainty acknowledgment, and a human review queue in SQLite.
- **Evaluation & Benchmarking:** `scikit-learn` precision/recall/F1 metrics on synthetic ground truth and `pytest` automated tests.

## Quick Setup (Phase 2 — C Drive Only)

1. Provision isolated Python 3.12 `.venv` and dependencies via `uv`.
2. Install Ollama (localhost-only) and pull `llama3.2:3b`.
3. Download local Hugging Face models (`BAAI/bge-small-en-v1.5`, `cross-encoder/nli-deberta-v3-small`).
4. Run smoke tests via `uv run pytest`.
5. Launch Streamlit UI via `uv run streamlit run app.py`.

See [PROJECT_SPEC.md](PROJECT_SPEC.md), [ARCHITECTURE.md](ARCHITECTURE.md), [PROGRESS.md](PROGRESS.md), and [TEST_RESULTS.md](TEST_RESULTS.md) for full details.
