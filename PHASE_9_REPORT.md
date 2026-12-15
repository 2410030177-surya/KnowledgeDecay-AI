# KnowledgeDecay AI — Phase 9 Completion Report

**Date:** 2026-12-15  
**Status:** Phase 9 Complete (Final Pre-Commit Verification & GitHub Upload)  
**Policy:** Every answer, citation, latency, RAM/VRAM measurement, storage figure, and limitation below was directly observed. Manual browser testing and full OS-level offline verification remain pending.

---

## 1. Completed Features

1. **Temporal Query & Scope Resolution (`parse_temporal_query` in `src/rag/temporal_rag.py`):**
   - Extracts explicit ISO dates (`YYYY-MM-DD`), full written dates (`Month DD, YYYY`), month-year ranges (`December 2025` -> `2025-12-01..2025-12-31`), and year-with-preposition expressions (`in 2024`).
   - Requests explicit clarification (`status="clarification_needed"`) for vague relative phrasing (`"old policy previously"` without a reference date) or conflicting multiple dates inside one question.
   - Supports configurable precedence modes (`prefer_question`, `clarify`, `prefer_selected`) when a question date conflicts with a selected Reference Date.
2. **Temporal Retrieval with Bounded Candidate Expansion & Authority Rules (`TemporalRAGPipeline`):**
   - Retrieves `temporal_candidate_pool_size=20` (expanding up to `50`) FAISS candidates before temporal/scope filtering so applicable historical or current evidence ranked outside small `top_k` is recovered.
   - Enforces effective start/end boundaries, blocks unapproved drafts (`Draft`, `Under Review`) and future-effective documents (`start > window_end`), applies `superseded_doc_id` only after the replacement becomes active, validates `Archived`/`Deprecated` records only when an established effective period covers the requested window, and handles cycles (`CYC-1 <-> CYC-2`) and dangling supersession IDs safely.
   - Reuses Phase 8 `compute_authority_rank` + CPU `LocalNLIClassifier` (`cross-encoder/nli-deberta-v3-small`) to exclude conflicting lower-authority Tier-1 FAQs/Wiki Notes while preserving separate valid scopes and flagging equal-authority conflicts (`has_unresolved_conflict=True`) so both sources are cited.
3. **Grounded Generation, Safeguards & Basic vs. Temporal UI (`ui/pages_temporal_rag.py`):**
   - Reuses Phase 6 `sanitize_passage_for_prompt`, `validate_citations`, `estimate_tokens`, and conservative `2048`-token context budgeting (`rag_max_context_tokens=1200`), plus a shared `disambiguate_mixed_insufficiency` helper so cited answers containing an insufficient-evidence phrase are never marked `success` without retry resolution. Unloads `LocalEmbedder` and `LocalNLIClassifier` before calling local `llama3.2:3b`.
   - Added the 8th Streamlit tab (`Advanced Temporal RAG`) with Reference Date override, conflict precedence selector, scope selector, excluded-candidate explanations, and optional side-by-side Basic RAG baseline comparison, keeping `Ask Your Documents (Basic RAG)` intact.

---

## 2. Files Created and Modified

| File | Action | Measured Size | Purpose |
| :--- | :--- | ---: | :--- |
| `.env.example` | Modified | `1,538 B` | Added `TEMPORAL_*` settings |
| `config/settings.py` | Modified | `3,493 B` | Added `temporal_top_k`, `temporal_min_similarity`, pool & NLI settings |
| `src/db/repository.py` | Modified | `35,404 B` | Joined `d.superseded_doc_id` and `d.category` in `get_chunks_by_faiss_ids` |
| `evaluation/compare_basic_vs_temporal.py` | Created | `7,231 B` | Public-safe reproducible Basic RAG vs. Temporal RAG comparison script |
| `src/rag/basic_rag.py` | Modified | `21,558 B` | Added shared `disambiguate_mixed_insufficiency` safeguard (never suppresses insufficient-evidence phrases solely for `[S#]` presence) |
| `src/rag/temporal_rag.py` | Created | `57,715 B` | Temporal query/scope parser, bounded candidate expansion, mid-period & multi-scope context notes, NLI/authority resolution, Ollama generation |
| `ui/pages_temporal_rag.py` | Created | `9,611 B` | Streamlit `Advanced Temporal RAG` tab with Basic RAG comparison |
| `ui/pages_ingestion.py` | Modified | `10,456 B` | Wired 8-tab Streamlit layout |
| `app.py` | Modified | `658 B` | Updated Phase 9 docstring |
| `tests/test_phase8_duplicates_outdated.py` | Modified | `29,313 B` | Updated tab count assertion to `len(app.tabs) >= 7` |
| `tests/test_phase9_temporal_rag.py` | Created | `33,899 B` | Unit, mocked, safeguard, mid-year transition, live refund/conflict/injection, and UI tests |
| `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`, `PHASE_9_REPORT.md` | Updated / Created | — | Phase 9 documentation and verified benchmark results |

---

## 3. Beginner-Friendly Explanation of Temporal RAG

- **Why Basic RAG fails on policy history:** Basic RAG sorts chunks strictly by cosine similarity. If `Policy 2025` (`30 days`), `Policy 2026` (`7 days`), a `Draft` (`14 days`), and an outdated `FAQ` (`30 days`) all use the same refund wording, Basic RAG sends conflicting rules to the LLM together, causing either mixed answers or abstention.
- **How Temporal RAG fixes retrieval:** Temporal RAG expands the candidate search pool (`20–50`), resolves a clear `reference_date` window, filters out unapproved drafts, future policies, and expired/superseded records, resolves same-scope Tier-1 FAQ conflicts against authoritative policies using CPU NLI, and hands the LLM only pre-verified evidence tagged with `effective_period`, `status`, `scope`, and `authority`.
- **Safeguards:** Untrusted document text goes through `sanitize_passage_for_prompt` before prompting (keeping SQLite originals intact), and `[S#]` citation checks verify cited labels exist (retrying once and abstaining safely otherwise). Note: syntactic citation validation does not prove semantic entailment.

---

## 4. Actual Test Results & Basic vs. Temporal Comparison

- **Full Automated Suite (`.venv\Scripts\python.exe -m pytest -v`):** All **`61` automated tests across Phases 2–9** verified (`52` Phase 2–8 regression tests + `9` Phase 9 tests; see [TEST_RESULTS.md](TEST_RESULTS.md)).
- **Reproducible Comparison ([evaluation/compare_basic_vs_temporal.py](evaluation/compare_basic_vs_temporal.py) on 7-doc refund/stipend corpus):**
  - **Dec 2025 Refund (`Q1`):** Basic RAG returned `status=success` (`12.47 s` gen), **but** leaked/confused the 2026 policy (`[S1]` & `[S3]` vs `[S2]` `"7 days"`); Temporal RAG returned **`30 days`** (`ref=2025-12-31`, `1.98 s` gen) citing `DOC-REF-2025` `[S1]` & `DOC-REF-FAQ` `[S2]` and excluding `DOC-REF-2026` and `DOC-REF-DRAFT`.
  - **Feb 2026 Refund (`Q2`):** Basic RAG abstained (`insufficient_evidence`, `cited=[]`, `0.62 s`); Temporal RAG returned **`7 days`** (`ref=2026-02-28`, `2.36 s` gen) citing `DOC-REF-2026` `[S1]` while excluding expired `DOC-REF-2025`, `DOC-REF-DRAFT`, and outdated `DOC-REF-FAQ` (with a minor 3B-LLM extrapolation on day-counting wording).
  - **Enterprise Hardware (`Q3`):** Basic RAG cited `DOC-REF-ENT` (`30 days` `[S1]`) alongside 2025/2026 Standard Retail rules (`2.30 s` gen); Temporal RAG auto-detected the `Enterprise Hardware` scope (`428.1 ms` ret / `1.23 s` gen), excluded `Standard Retail`, `Draft`, and stipend documents, and returned **`30 days`** citing `DOC-REF-ENT` `[S1]` directly.
  - **Equal-Authority Stipend Conflict (`Q4`):** Basic RAG abstained silently (`cited=[]`, `0.56 s`); Temporal RAG flagged `conflict=True`, cited both `DOC-STIP-A` `[S1]` and `DOC-STIP-B` `[S2]`, and stated both `500 USD` and `900 USD` (`4.43 s` gen).

---

## 5. Observed Limitations, Memory, Latency & Storage

- **Honest Model Limitations Observed:** Small 3B local generation (`llama3.2:3b`) can still append cautious uncertainty remarks when a query date string (`"February 2026"`) does not appear verbatim inside an `"ongoing"` policy or make minor extrapolations (such as day-counting in `Q2`), and syntactic `[S#]` citation checks do not prove semantic entailment (an unsupported claim carrying an existing `[S1]` without an abstention cue would not be caught semantically until Phase 11/13 NLI claim verification). Static `source_authority` keyword tiers and regex date/scope extraction also have heuristic limits compared to structured schemas.
- **Memory & Latency (`evaluation/compare_basic_vs_temporal.py`):**
  - Process RSS: `510.2 MB` baseline -> `557.8 MB` across sequential BGE/NLI/Ollama queries; Available System RAM: `2,983.8 MB` -> `2,384.7 MB` after unload.
  - Temporal retrieval latency: **`428.1 ms`** when auto-scoped to a single eligible document (`Q3`), or **`1.70 s – 2.46 s`** when cross-document CPU NLI runs (`Q1`, `Q2`, `Q4`), vs Basic retrieval **`220.8 ms – 259.4 ms`**; GPU VRAM `0 MiB / 4,096 MiB` after `llm.unload_model()`.
- **Storage & Privacy:** Remaining C-drive free space **`71.06 GB`** (`303.66 GB` used); zero external AI APIs (`openai`, `anthropic`, `gemini`, `groq`) or model downloads; Ollama bound to `127.0.0.1:11434` and stopped after testing (`Get-Process *ollama*` empty); GPU VRAM `0 MiB / 4,096 MiB`; D drive untouched.

---

## 6. Readiness for Phase 10

Phase 9 Temporal RAG, metadata/authority/supersession resolution, Basic vs. Temporal comparison, UI tab, and automated tests are complete and ready for user review prior to GitHub upload or **Phase 10 (NetworkX Change Impact Graph)**.
