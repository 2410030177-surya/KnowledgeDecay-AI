# KnowledgeDecay AI — Phase 10 Completion Report

**Date:** 2026-12-16  
**Status:** Phase 10 Verified & Ready for GitHub Upload  
**Policy:** Every node/edge count, provenance count, latency, RAM figure, path, and test output below was directly observed after the final code edit. Manual browser testing and full OS-level offline verification remain pending.

---

## 1. Completed Features

1. **Document Knowledge Graph with Explicit Provenance (`src/graph/knowledge_graph.py`):**
   - Rebuilds an in-memory `networkx.MultiDiGraph` directly from SQLite (`documents`, `document_pages`, `contradiction_findings`, `duplicate_findings`, `outdated_findings`) and existing FAISS `IndexIDMap2` vectors without introducing a separate graph database or loading LLM/NLI models during graph construction or traversal.
   - Represents every document as a node with `doc_id`, `title`, `category`, `version`, `applicable_scope`, `approval_status`, `effective_period`, `source_authority`, `authority_tier`, and `lifecycle_status` evaluated at `reference_date`.
   - Clearly classifies relationship edges by provenance (zero machine findings are ever mislabeled as human-confirmed):
     - **`explicit_metadata`:** `supersedes` from user-entered `superseded_doc_id` metadata.
     - **`machine_detected`:** auto-extracted text `references` (`unreviewed_auto_reference`, regex `DOC-...` ID / multi-word title matching — requires human check to verify dependency), `outdated_against` (filtered strictly to `reference_date`, retaining original `finding_type` & `review_status`), `contradicts` (NLI classification retaining `conflict_category`, `P(contradiction)`, and `review_status`), and `duplicates` (non-causal duplicate match preserving `finding_type` & `review_status`).
     - **`inferred_similarity`:** bounded FAISS `related_to` (`graph_related_min_similarity=0.72`, `graph_max_related_per_doc=3`), strictly separated as non-causal semantic similarity.
     - **`human_confirmed`:** counted strictly as `0` unless SQLite `review_status` is explicitly marked human-confirmed (`"human_confirmed"`, `"confirmed"`, `"resolved_by_human"`).
2. **Shortest-Path-First Level-Order BFS Change Impact Analysis (`analyze_impact` in `src/graph/knowledge_graph.py`):**
   - Runs level-order BFS up to `max_depth` (`graph_default_max_depth=2`) using a `visited` set. **Shortest BFS depth always wins:** all nodes reachable at depth `d` are finalized before depth `d + 1` begins, and edge-type priority (`references` -> `outdated_against` -> `supersedes` -> `duplicates` -> `contradicts`) only breaks ties among edges at equal depth. Thus a shorter depth-1 path is never replaced by a longer depth-2 higher-priority path.
   - Respects directed dependency semantics (`U --[references]--> X` propagates from `X` to `U`, not backwards from `U` to `X`), limits `related_to` similarity edges strictly to depth-1 inferred reviews (`potential_inferred`), preserves historical documents and valid scope exceptions without marking them erroneous, flags indirect depth-2+ candidates as advisory potential impacts, and warns on draft, future-effective, or missing/ambiguous-metadata documents.
3. **Interactive Plotly Knowledge Graph Tab (`ui/pages_knowledge_graph.py`, `ui/pages_ingestion.py`, `app.py`):**
   - Added Tab 8 (`Knowledge Graph & Change Impact`) in the 9-tab Streamlit app displaying Explicit / Machine / Inferred edge metrics alongside Human-confirmed counts (`0` until reviewed), lazy-loaded `plotly.graph_objects` directed chart, provenance & review status badges (`[ADVISORY]` / `[REVIEW | machine_detected]`), and separated Direct / Indirect / Potential Similarity / Preserved sections.

---

## 2. Files Created and Modified

| File | Action | Measured Size | Purpose |
| :--- | :--- | ---: | :--- |
| `.env.example` | Modified | `1,696 B` | Added `GRAPH_*` settings |
| `config/settings.py` | Modified | `3,712 B` | Added `graph_related_min_similarity`, `graph_max_related_per_doc`, `graph_default_max_depth`, `graph_max_visual_nodes` |
| `src/graph/knowledge_graph.py` | Created | `39,057 B` | NetworkX `MultiDiGraph` builder, provenance classifier, reference extractor, stale-date guard, and shortest-depth-first level-order BFS |
| `ui/pages_knowledge_graph.py` | Created | `13,806 B` | Interactive Plotly graph visualization (lazy-imported) and provenance-aware BFS impact UI tab |
| `ui/pages_ingestion.py` | Modified | `10,669 B` | Wired 9-tab Streamlit layout |
| `app.py` | Modified | `671 B` | Updated Phase 10 docstring |
| `evaluation/benchmark_phase10_graph.py` | Created | `12,349 B` | Reproducible public-safe 11-document synthetic benchmark measuring counts, latency, and RAM |
| `tests/test_phase9_temporal_rag.py` | Modified | `33,899 B` | Updated tab count assertion to `len(app.tabs) >= 8` |
| `tests/test_phase10_graph_impact.py` | Created | `23,750 B` | Graph safety, cycle/diamond, shortest-depth BFS priority, provenance, 11-doc refund corpus, consistency, and UI tests |
| `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`, `PHASE_10_REPORT.md` | Updated / Created | — | Phase 10 specifications, benchmark results, and completion report |

---

## 3. Beginner-Friendly Explanation: Knowledge Graph & BFS Time Complexity

- **Provenance Separation:** Not every graph edge has the same certainty. `supersedes` comes directly from explicit metadata (`explicit_metadata`), regex citations and NLI/duplicate/outdated findings come from automated rules/models and await human confirmation (`machine_detected`), and `related_to` edges only reflect FAISS cosine similarity (`inferred_similarity`). None of the `38` non-metadata edges in our benchmark are human-confirmed (`human_confirmed = 0`).
- **Direction Matters:** If `Employee Training Guide` mentions `"Retail Refund Policy 2026"`, we store `DOC-TRAIN --[references]--> DOC-REPL-7`. When `DOC-REPL-7` changes, BFS traverses **incoming** `references` edges to find `DOC-TRAIN` (Depth 1) and `DOC-ONBOARD` (Depth 2, marked indirect advisory), without traversing backwards from leaf guides to flag upstream core policies.
- **BFS Time Complexity:** With adjacency exploration bounded by `visited`, core BFS graph traversal runs in **`O(V + E)`** time, plus **`O(E log E)`** worst-case sorting overhead for prioritizing candidate edges within each depth frontier level (total observed BFS traversal latency: **`0.654 ms`** on `11` nodes and `39` edges).

---

## 4. Reproducible Benchmark Results (`evaluation/benchmark_phase10_graph.py`)

Observed on the 11-document synthetic corpus at `reference_date = 2026-02-15` (`max_depth = 2`, CPU BGE & DeBERTa unloaded prior to graph build):

- **Graph Counts:** **`11` nodes**, **`39` edges**:
  - Provenance breakdown: **`1` `explicit_metadata`** (`supersedes`), **`25` `machine_detected`** (`4` `references`, `4` `outdated_against`, `15` `contradicts`, `2` `duplicates`), **`13` `inferred_similarity`** (`related_to`), **`0` `human_confirmed`**.
- **Measured Latencies & Memory:**
  - Graph construction: **`87.63 ms`** | Level-order BFS traversal (`DOC-REPL-7`, `max_depth=2`): **`0.654 ms`**
  - Process RSS RAM: `590.2 MB` (after pre-scan unload) -> **`590.8 MB`** (after graph build & BFS, **`+0.6 MB`**)
  - GPU VRAM after test/benchmark cleanup: **`0 MiB / 4,096 MiB`** (Ollama stopped, zero AI models loaded by graph engine)
- **Observed Impact Paths for `DOC-REPL-7` (`Retail Refund Policy 2026`):**
  - **Direct (`Depth 1`, 4 items):**
    - `DOC-TRAIN` (`provenance=machine_detected`, `review_status=unreviewed_auto_reference`, `edges=['references']`, `advisory=False`)
    - `DOC-TRAIN-DUP` (`provenance=machine_detected`, `review_status=unreviewed_auto_reference`, `edges=['references']`, `advisory=False`)
    - `DOC-FAQ-OLD` (`provenance=machine_detected`, `review_status=pending_review`, `edges=['outdated_against']`, `advisory=False`)
    - `DOC-FUTURE-10` (`provenance=machine_detected`, `review_status=pending_review`, `edges=['contradicts']`, `advisory=True`)
  - **Indirect (`Depth 2`, 2 items, advisory review candidates):**
    - `DOC-MANUAL` via `['DOC-REPL-7', 'DOC-FAQ-OLD', 'DOC-MANUAL']` (`['outdated_against', 'references']`, `advisory=True`)
    - `DOC-ONBOARD` via `['DOC-REPL-7', 'DOC-TRAIN', 'DOC-ONBOARD']` (`['references', 'references']`, `advisory=True`)
  - **Potential Similarity Inferred (`related_to`, depth 1, advisory):** `DOC-DRAFT-14` (`unreviewed_similarity`, `advisory=True`)
  - **Preserved Safely:** `DOC-HIST-30` (`2025-01-01 .. 2025-12-31`, 2 preservation notices, not flagged erroneous), `DOC-EXCEP-ENT` (`Enterprise Hardware` scope exception preserved), and `DOC-IT-SEC` (zero edges to `DOC-REPL-7`).

---

## 5. Full Automated Test Results & Remaining Limitations

- **Full Suite (`.venv\Scripts\python.exe -m pytest -v`):** **`65 passed in 198.96s (0:03:18)`** (`0` failed, `0` skipped — `61` Phase 2–9 regression tests + `4` Phase 10 tests in `tests/test_phase10_graph_impact.py`).
- **Remaining C-Drive Free Space:** **`71.87 GB`** free (zero files/models on D drive).
- **Honest Limitations & Preserved Evaluation Cases (for Phase 14):**
  - Exact ID/title `references` matching misses informal shorthand (e.g., `"the travel policy"` when the title is `"Travel Meal Policy 2025"`), and auto-extracted `references` can occasionally produce false positives on generic wording, so they remain flagged `unreviewed_auto_reference`.
  - MNLI cross-encoders over-predict `contradicts` across adjacent refund rules (`15` `contradicts` edges in the benchmark); equal-depth edge-priority ordering mitigates noisy shortcuts without breaking shortest-depth guarantees.
  - Preserved Phase 6–9 model evaluation cases remain documented and unmodified (`two-factor vs multi-factor` Phase 7 NLI failure, Phase 8 paraphrase false negative / NLI false positive, and Phase 9 Q2 `llama3.2:3b` unsupported day-counting extrapolation `"implies that the refund period starts from the day after delivery..."`).
  - Manual browser testing and full OS-level offline network-disconnect verification remain pending.

---

## 6. Readiness for Phase 11

Phase 10 is verified, benchmarked, privacy-scanned, and ready to commit before proceeding to **Phase 11 (AI-Generated Corrections & Human Approval Workflow)**.
