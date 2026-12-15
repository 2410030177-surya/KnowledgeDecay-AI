# KnowledgeDecay AI — Phase 8 Completion Report

**Date:** 2026-12-14  
**Status:** Phase 8 Complete (Final Pre-Commit Verification & GitHub Upload)  
**Policy:** Every latency, RAM, similarity score, probability, storage, and test result below was directly observed. Manual browser testing and full OS-level offline verification remain pending.

---

## 1. Completed Features

1. **Exact & Semantic Duplicate Detection (`src/analysis/duplicate_detector.py`):**
   - Preserves existing raw-file SHA-256 rejection in `IngestionService.ingest_bytes()` (`status="duplicate"`).
   - **Exact Detection:** Detects identical normalized full-document text across differently formatted files (`exact_document_duplicate`), cross-document identical chunks (`document_chunks.chunk_hash`) and normalized paragraphs/sentences (`exact_passage_duplicate`), and repeated paragraphs/sentences within the same document (`within_document_repeat`) using preserved `document_pages`. Explicitly accounts for `DocumentChunker` collapsing identical chunks within a document.
   - **Semantic Detection:** Selects cross-document FAISS candidates (`duplicate_semantic_threshold = 0.85`), rejects numeric mismatches (`extract_numeric_tokens`) and negation polarity flips (`has_negation_mismatch`), evaluates bidirectional CPU NLI (`cross-encoder/nli-deberta-v3-small`), distinguishes different valid scopes (`needs_review_scope`) and non-bidirectional matches (`needs_review_uncertain`) as `uncertain_semantic_duplicate`, and prevents duplicate findings across rescans.
2. **Metadata- & Authority-Aware Outdated Detection (`src/analysis/outdated_detector.py`):**
   - Evaluates documents relative to an explicit `reference_date` using effective start/end dates, approval status, explicit `superseded_doc_id` links, applicable scope, and a non-version-based authority hierarchy (`compute_authority_rank`).
   - Preserves historical documents (`approval_status` in `Deprecated`/`Archived` or `effective_end_date < reference_date`), blocks unapproved drafts and future-effective policies from overriding active approved policies, and excludes different valid scopes as legitimate exceptions prior to NLI.
   - Leaves equal-authority conflicting policies unresolved (`unresolved_equal_authority` / `needs_review_equal_authority`) rather than picking winners by version number or start date alone, and routes missing-date conflicts to human review (`uncertain_missing_metadata` / `needs_review_uncertain`).
   - Also flags approved documents still marked active despite explicit active supersession (`superseded_still_active`).
3. **SQLite Persistence & Stale-Finding Invalidation (`src/db/schema.py`, `src/db/repository.py`):**
   - Added `duplicate_findings` and `outdated_findings` tables with unique canonical `pair_key`s and `ON DELETE CASCADE` foreign keys.
   - Wrapped `get_connection` in a `@contextmanager` that commits/rolls back and explicitly closes SQLite handles.
   - Automatically clears stale findings on document deletion, chunk replacement/reindexing, metadata updates, threshold changes, and `reference_date` changes (`scan_state`).
4. **Streamlit Interface (`ui/pages_duplicates_outdated.py`, `ui/pages_ingestion.py`, `app.py`):**
   - Added Tab 6 (`Duplicate & Outdated Information`) in the 7-tab app with configurable thresholds, `Reference Date` picker, `Scan Documents` / `Force full rescan` controls, summary metrics, skipped-category counters, and side-by-side citations labeled for human review.

---

## 2. Files Created and Modified

| File | Action | Measured Size | Purpose |
| :--- | :--- | ---: | :--- |
| `.env.example` | Modified | `1,367 B` | Added Phase 8 configurable thresholds |
| `config/settings.py` | Modified | `3,249 B` | Added `duplicate_*` and `outdated_*` settings |
| `src/db/schema.py` | Modified | `7,894 B` | Added `duplicate_findings`, `outdated_findings`, and `@contextmanager` `get_connection` |
| `src/db/repository.py` | Modified | `35,348 B` | Added `DuplicateFindingRecord`, `OutdatedFindingRecord`, CRUD, and stale invalidation |
| `src/analysis/duplicate_detector.py` | Created | `37,055 B` | Exact SHA-256 + NLI/numeric/negation/scope-guarded semantic duplicate detection |
| `src/analysis/outdated_detector.py` | Created | `28,701 B` | Lifecycle, authority, supersession, and NLI outdated detection |
| `ui/pages_duplicates_outdated.py` | Created | `9,940 B` | Streamlit `Duplicate & Outdated Information` tab |
| `ui/pages_ingestion.py` | Modified | `10,242 B` | Wired 7-tab Streamlit layout |
| `app.py` | Modified | `667 B` | Updated Phase 8 docstring |
| `tests/test_phase7_nli_contradictions.py` | Modified | — | Updated tab count assertion to `len(app.tabs) >= 6` |
| `tests/test_phase8_duplicates_outdated.py` | Created | `29,313 B` | Phase 8 unit, live model, SQLite rollback/cleanup, limitation evaluation, and UI tests |
| `PROJECT_SPEC.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `TEST_RESULTS.md`, `PHASE_8_REPORT.md` | Updated / Created | — | Phase 8 specifications, test measurements, and report |

---

## 3. Beginner-Friendly Explanation

1. **Exact vs. Semantic Duplicate Detection:**
   - *Exact duplicates* compare SHA-256 fingerprints of normalized text. Because `IngestionService` already rejects byte-for-byte identical files and `DocumentChunker` drops identical chunks inside a single document, `DuplicateDetector` checks `document_chunks` across documents and `document_pages` for repeated paragraphs/sentences inside or across documents.
   - *Semantic duplicates* search normalized BGE embeddings in FAISS (`>= 0.85`). Because sentences with `15 days` vs `22 days` or `must` vs `not required` still have very high cosine similarity, numeric-token checks, negation polarity checks, scope checks, and CPU DeBERTa NLI (`entailment`) act as filters before marking a semantic duplicate.
2. **Outdated Information Detection & Authority Rules:**
   - First, each document's lifecycle at `reference_date` is evaluated (`historical_preserved`, `unapproved_draft`, `future_effective`, `active_but_superseded`, `active_dated`, or `active_undated`).
   - Only currently active, approved, same-scope pairs advance to CPU NLI. Higher authority (`Executive/Legal Tier 4 > Official Policy Tier 3 > SOP Tier 2 > Support FAQ/Notes Tier 1`) combined with newer/replacement effective dates or explicit `superseded_doc_id` flags outdated lower-tier copies (such as an active 30-day FAQ contradicted by an active 7-day Policy). Equal-authority policies stay `unresolved_equal_authority` regardless of version numbers (`v2.0` vs `v1.0`), and missing dates stay `needs_review_uncertain`.

---

## 4. Candidate Selection & Threshold Evaluation

- **`duplicate_semantic_threshold = 0.85`:** Pairs like *"All employees must complete annual data privacy training every year."* vs *"All staff members must finish data privacy training annually."* scored **`0.9400`** cosine and passed (`entailment`), while a more heavily reworded paraphrase (*"Workers need to send security incident notifications right away."* vs *"Employees must report suspected cyber breaches immediately to IT."*) scored **`0.8243`** and was missed (documented false negative at `0.85`).
- **`outdated_candidate_min_similarity = 0.60` & `outdated_nli_contradiction_threshold = 0.65`:** Catches policy vs FAQ phrasing differences (e.g., `0.9041` cosine / `0.9735` contradiction for 30-day FAQ vs 7-day Policy), while borderline `~0.61–0.62` unrelated active pairs can trigger false-positive DeBERTa contradictions (`0.8808` contradiction between incident notification and privacy training at `0.6218` cosine).

---

## 5. SQLite Schema Changes

Added two tables (`src/db/schema.py`):
- `duplicate_findings`: `finding_id`, unique `pair_key`, `finding_type`, `doc_id_a`, `doc_id_b`, nullable `chunk_id_a`/`chunk_id_b`, pages, sections, passages, `similarity_score`, NLI fields, `metadata_summary`, `detection_reason`, `review_status`, `detected_at`.
- `outdated_findings`: `finding_id`, unique `pair_key`, `finding_type`, `outdated_doc_id`, `authoritative_doc_id`, nullable `outdated_chunk_id`/`authoritative_chunk_id`, pages, sections, passages, `similarity_score`, `contradiction_prob`, `nli_label`, `metadata_summary`, `detection_reason`, `reference_date`, `review_status`, `detected_at`.

---

## 6. Actual Test Results, Memory & Storage

- **Phase 8 Tests (`.venv\Scripts\python.exe -m pytest tests/test_phase8_duplicates_outdated.py -v`):** **`8 passed in 22.76s`** (`0` failed, `0` skipped — including SQLite `@contextmanager` transaction rollback/cleanup and preserved Phase 14 heavy-paraphrase & NLI borderline evaluation cases).
- **Full Automated Suite (`.venv\Scripts\python.exe -m pytest -v`):** All **`52` tests across Phases 2–8** verified passing (`44` existing regression tests + `8` Phase 8 tests).
- **13-Document Benchmark (`measure_phase8.py`):**
  - Process RSS: `471.9 MB` (start) -> `1,188.8 MB` (peak CPU NLI) -> **`542.7 MB`** (after `nli.unload()`)
  - Available System RAM: `2,291.3 MB` -> `2,242.7 MB`
  - GPU VRAM: `0 MiB / 4,096 MiB`
  - Duplicate Scan: **`1.259 s`** (`13` numeric-mismatch false positives rejected); Outdated Scan: **`0.726 s`** (`26` FAISS pairs pre-filtered to `9` active same-scope NLI pairs; `6` historical, `5` draft, `4` future, `2` scope-exception skips)
- **Storage & Privacy:** Remaining C-drive free space **`67.66 GB`** (`307.06 GB` used); zero packages or models downloaded; zero external AI APIs (`openai`, `anthropic`, `gemini`, `groq`) or `.pull(` calls; Ollama unloaded and stopped after testing; D drive untouched.

---

## 7. Errors, Limitations & Readiness for Phase 9

- **Limitations:** Static authority-tier keywords (`source_authority`) and regex numeric/negation checks are transparent heuristics, not full legal reasoning; heavily reworded paraphrases below `0.85` cosine (`0.8243` observed) can be missed; borderline unrelated active pairs around `0.61–0.62` cosine can cause NLI false-positive flags; manual browser UI testing and full OS-level offline testing remain pending.
- **Readiness for Phase 9:** All Phase 8 duplicate detection, outdated detection, metadata/authority/scope protection rules, SQLite stale-finding cleanup, Streamlit 7-tab UI, and 52 automated tests are verified and ready for **Phase 9 (Temporal RAG)** upon explicit user approval.
