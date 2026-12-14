# KnowledgeDecay AI — Phase 7 Completion Report

**Date:** 2026-12-14  
**Status:** Phase 7 Complete (Awaiting explicit user approval before Git commit or Phase 8)  
**Policy:** Every latency, RAM, probability, storage, and test result below was directly observed. Manual browser testing remains deferred, and full OS-level offline testing has not been performed.

---

## 1. Completed Features

1. **Offline CPU NLI Module (`src/analysis/nli_classifier.py`):**
   - Lazy-loads `cross-encoder/nli-deberta-v3-small` strictly from the local C-drive Hugging Face cache on CPU (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`).
   - Reads `id2label` dynamically from `model.config.id2label` (verified `{0: 'contradiction', 1: 'entailment', 2: 'neutral'}`).
   - Supports batched `(premise, hypothesis)` inference (`nli_batch_size=8`), numerically stable softmax probabilities, `predict_bidirectional()` combining `A->B` and `B->A` with `bidirectional_agreement` tracking, empty-input/load-error handling, and `unload()` to release CPU RAM.
2. **Candidate Selection & Metadata-Aware Contradiction Detector (`src/analysis/contradiction_detector.py`):**
   - Stage 1 reconstructs normalized embeddings directly from FAISS `IndexIDMap2` (`reconstruct(faiss_id)`) without reloading `BAAI/bge-small-en-v1.5`, selecting up to `3` cross-document neighbors per chunk with cosine similarity `>= 0.65`, skipping short fragments, same-document hits, self-comparisons, and already-scanned `pair_key`s.
   - Stage 2 unloads Ollama LLM and CPU embedder (if loaded), runs bidirectional CPU NLI, unloads NLI in `finally`, and classifies findings with metadata guards:
     - `historical_or_non_current` (`needs_review_historical`): superseded links, non-Approved statuses, or disjoint effective date windows.
     - `scope_difference` (`needs_review_scope`): different `applicable_scope` values (e.g., `India` vs `US`).
     - `potential_contradiction` (`pending_review`): matching scope, active approved status, bidirectional agreement, and `contradiction_prob >= 0.70`.
     - `ambiguous_conflict` (`needs_review_ambiguous`): `contradiction_prob` in `[0.45, 0.70)` or directional disagreement between `A->B` and `B->A`.
3. **SQLite Persistence & Stale-Finding Cleanup (`src/db/schema.py`, `src/db/repository.py`):**
   - Added `contradiction_findings` table with unique canonical `pair_key` (`chunk_id_a < chunk_id_b`) to prevent duplicate findings on repeated scans, and `ON DELETE CASCADE` foreign keys to `documents(doc_id)` and `document_chunks(chunk_id)`.
   - Added `scan_state` table and automatic stale-finding invalidation whenever conflict-relevant metadata (`effective_start_date`, `effective_end_date`, `approval_status`, `applicable_scope`, `superseded_doc_id`) or scan thresholds change.
4. **Streamlit Contradiction Detection Tab (`ui/pages_contradictions.py`, `ui/pages_ingestion.py`, `app.py`):**
   - Added Tab 5 (`Contradiction Detection`) with configurable similarity and contradiction thresholds, `Scan Documents` / `Force full rescan` controls, scan metrics (documents scanned, candidate pairs analyzed, findings stored, processing time), and side-by-side source cards clearly labeled as **Potential Contradictions Requiring Human Review**.

---

## 2. Files Created and Modified

| File | Action | Measured Size | Purpose |
| :--- | :--- | ---: | :--- |
| `.env.example` | Modified | `1,136 B` | Added `NLI_BATCH_SIZE`, `NLI_CANDIDATE_MIN_SIMILARITY`, `NLI_MAX_CANDIDATES_PER_CHUNK`, `NLI_CONTRADICTION_THRESHOLD`, `NLI_AMBIGUOUS_THRESHOLD` |
| `config/settings.py` | Modified | `2,941 B` | Added configurable Phase 7 NLI and threshold settings |
| `src/db/schema.py` | Modified | `4,664 B` | Added `contradiction_findings` table and indexes |
| `src/db/repository.py` | Modified | `21,572 B` | Added `ContradictionFindingRecord` and findings CRUD / join queries |
| `src/analysis/nli_classifier.py` | Created | `7,964 B` | Offline CPU `LocalNLIClassifier` with dynamic `id2label` and bidirectional helper |
| `src/analysis/contradiction_detector.py` | Created | `16,436 B` | `ContradictionDetector` (FAISS cross-doc candidates + metadata/NLI classification) |
| `ui/pages_contradictions.py` | Created | `6,221 B` | Streamlit `Contradiction Detection` tab with side-by-side comparison |
| `ui/pages_ingestion.py` | Modified | `9,996 B` | Wired 6-tab layout (`Contradiction Detection` before `Local AI Testing`) |
| `app.py` | Modified | `664 B` | Updated Phase 7 docstring |
| `tests/test_phase6_rag.py` | Modified | `16,158 B` | Updated UI tab assertion (`len(app.tabs) >= 5`) for 6-tab layout |
| `tests/test_phase7_nli_contradictions.py` | Created | `15,930 B` | Mocked error/ambiguous tests, live NLI pair checks, 11-doc scan, and UI test |
| `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`, `PHASE_7_REPORT.md` | Updated / Created | — | Phase 7 specifications, architecture notes, and verified measurements |

---

## 3. Beginner-Friendly Explanation of NLI & Contradiction Pipeline

1. **What is NLI?** Natural Language Inference (NLI) is a classification task that takes two texts — a **premise** and a **hypothesis** — and predicts whether the hypothesis is **entailment** (supported/consistent), **contradiction** (mutually incompatible), or **neutral** (unrelated/neither).
2. **Why two stages (FAISS + DeBERTa NLI)?** Comparing every chunk with every other chunk takes `O(N^2)` NLI passes, and NLI cross-encoders frequently misclassify completely unrelated topics as contradictions. Stage 1 uses FAISS cosine similarity (`>= 0.65`) across *different* documents to select only top-3 semantically related pairs (`O(N * k)`), then Stage 2 runs bidirectional NLI (`A->B` and `B->A`).
3. **Why metadata guards matter:** Even when NLI predicts `contradiction` (`0.99+`), `"India workweek is 40 hours"` vs `"US workweek is 35 hours"` or a `2022` policy superseded by a `2025` policy are legitimate scope differences or historical updates—not active policy errors. Metadata rules separate those cleanly for human review.

---

## 4. Threshold Selection & Limitations

- **`nli_candidate_min_similarity = 0.65`:** Calibrated for `BAAI/bge-small-en-v1.5` (which clusters unrelated pairs around `0.40–0.58` and related topics above `0.65`). **Limitation:** Pairs using completely different phrasing with lower cosine similarity (`< 0.65`) will not be checked by NLI.
- **`nli_contradiction_threshold = 0.70` & `nli_ambiguous_threshold = 0.45`:** Strong bidirectional contradictions typically score `> 0.95`, while `[0.45, 0.70)` or directional disagreements are flagged as `ambiguous_conflict`. **Limitation:** High probability is a model confidence score on training distribution, **not** proof of factual error or verified business policy conflict.

---

## 5. SQLite Schema Changes

Added `contradiction_findings` and `scan_state` to `data/processed/knowledgedecay.db`:
- `finding_id` (`TEXT PRIMARY KEY`), `pair_key` (`TEXT UNIQUE` canonical `<chunk_a>::<chunk_b>`)
- `doc_id_a`, `doc_id_b` (FK `documents(doc_id) ON DELETE CASCADE`)
- `chunk_id_a`, `chunk_id_b` (FK `document_chunks(chunk_id) ON DELETE CASCADE`)
- `page_number_a`, `page_number_b`, `section_a`, `section_b`, `passage_a`, `passage_b`
- `nli_label`, `contradiction_prob`, `entailment_prob`, `neutral_prob`, `similarity_score`
- `conflict_category`, `review_reason`, `review_status`, `detected_at`

---

## 6. Actual Test Results & Sample Statement Pairs

### Automated Tests
- **Phase 7 Tests (`tests/test_phase7_nli_contradictions.py`):** **6 passed in 19.82s**
- **Full Regression + Phase 7 Suite (`.venv\Scripts\python.exe -m pytest`):** **44 passed** *(verified after final doc edits)*

### Observed Correct & Incorrect Model Predictions

| Pair / Scenario | Observed NLI Output | Pipeline Outcome |
| :--- | :--- | :--- |
| **Correct (Numerical):** *"15 days annual leave"* vs *"22 days annual leave"* (`sim=0.9928`) | `contradiction` (`0.9976`) | `potential_contradiction` (`pending_review`) |
| **Correct (Negation):** *"must encrypt USB drives"* vs *"not required to encrypt USB drives"* (`sim=0.8849`) | `contradiction` (`0.9997`) | `potential_contradiction` (`pending_review`) |
| **Correct (Entailment):** *"complete annual data privacy training"* vs *"finish data privacy training once a year"* | `entailment` (`0.9966` / `0.9985`) | Not stored as contradiction |
| **Correct (Neutral):** *"20 days annual paid leave"* vs *"office is located in Bengaluru"* | `neutral` (`0.9993` / `0.9991`) | Not stored as contradiction |
| **Correct (Scope Guard):** `DOC-SCOPE-IN` (`40 hrs`, India) vs `DOC-SCOPE-US` (`35 hrs`, US) | `contradiction` (`0.9962`) | `scope_difference` (`needs_review_scope`) |
| **Correct (Historical Guard):** `DOC-MEALS-OLD` (`2022`, `$30`) vs `DOC-MEALS-NEW` (`2025`, `$55`) | `contradiction` (`0.9994`) | `historical_or_non_current` (`needs_review_historical`) |
| **Incorrect Raw NLI (Quantifier False Positive):** *"two-factor authentication"* vs *"multi-factor authentication"* | `contradiction` (`0.886` / `0.907`) | Preserved in `test_live_nli_pair_classifications` as a documented DeBERTa quantifier false-positive evaluation case |
| **Incorrect Raw NLI (Topic Shift):** *"Annual leave requests..."* vs *"data center cooling 20°C"* | `contradiction` (`0.958` / `0.980`) | Filtered out by Stage 1 FAISS similarity `< 0.65` in full pipeline (`DOC-COOLING` had `0` findings) |
| **Asymmetric Similar Wording:** *"travel expense receipts within 7 business days"* vs *"annual leave requests 7 business days in advance"* | `neutral` (`0.681` FWD) vs `contradiction` (`0.932` BWD) | `bidirectional_agreement=False` -> flagged ambiguous rather than high-confidence |

---

## 7. RAM, Latency, Storage & Privacy Verification

- **Scan Performance (`11` docs, `9` candidate pairs = `18` NLI pairs):** `1.00 s` NLI load + `0.55 s` scan time.
- **Process RSS Memory:** `507.2 MB` (baseline) -> `1,163.1 MB` (after DeBERTa load, `+655.9 MB`) -> `1,193.9 MB` (after scan) -> **`543.5 MB`** after `nli.unload()`.
- **System RAM:** `9,991.6 MB` -> `10,629.6 MB` -> `9,998.7 MB` (`1,997.1 MB` free after unload).
- **GPU VRAM:** `0 MiB / 4,096 MiB` (CPU-only PyTorch; Ollama LLM and DeBERTa never ran simultaneously).
- **Storage (C Drive Only):** Phase 7 code/tests total `103,682 B` (`101.25 KB`); remaining C-drive space `68.24 GB` free (`306.48 GB` used); no packages or models installed; D drive untouched.
- **Privacy:** Strictly offline CPU NLI (`local_files_only=True`), zero external AI APIs, original documents preserved unmodified.

---

## 8. Errors, Limitations & Readiness for Phase 8

- **Limitations:** Domain jargon (`two-factor` vs `multi-factor`) and unrelated pairs passed directly to NLI can cause false-positive contradictions; manual browser testing and full OS-level offline testing remain pending; full duplicate detection, outdated decay scoring, Temporal RAG, and knowledge graphs arrive in Phases 8+.
- **Readiness for Phase 8:** All Phase 7 NLI integration, candidate selection, metadata-aware filtering, SQLite findings storage, Streamlit UI, and automated tests are complete and ready for your review before committing to GitHub or proceeding to **Phase 8**.
