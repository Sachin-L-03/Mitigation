# Forensic Audit & Frontend Improvements Report

**Project:** Prompt Sensitivity Mitigation Research Dashboard  
**Phase:** Final Frontend Improvement — Research-Grade Comparison Dashboard  
**Target Architecture:** `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) on NVIDIA GeForce RTX 4090 (24 GB VRAM)  
**Date:** October 2026  

---

## 1. Executive Summary

This report documents the forensic audit of the existing paraphrase-sensitivity mitigation web application, the confirmed integration defects identified in the codebase, the exact files modified, and the research-grade enhancements implemented to make the application trustworthy, polished, and scientifically reproducible.

In strict adherence to instructions:
- **Zero Phase 7 work:** No new research phases were initiated.
- **Zero Retraining:** No models were retrained and no historical benchmarks were rerun.
- **Zero Artifact Destruction:** All existing historical results, reports, datasets, and figures in `outputs/` and `data/` were preserved intact.
- **Zero Data Fabrication:** No timings, metrics, answers, or verification states were fabricated.
- **Single Model Lifecycle:** Only one instance of the large model (`Qwen2.5-7B`) is loaded in memory via [`ModelManager`](file:///c:/Users/Student5/Desktop/Mitigation/src/service/model_service.py).

---

## 2. Confirmed Integration Defects & Root Causes

During the initial code audit of `src/service/`, `app.py`, and `frontend/`, six primary integration defects were identified and documented:

### Defect 1: Critical Latency Accounting Inaccuracy
- **Symptom:** The mitigation column displayed latencies of ~2–5 ms while the baseline displayed ~3200 ms, creating a false impression that mitigation was orders of magnitude faster.
- **Root Cause:** In [`InferenceService.run_mitigation`](file:///c:/Users/Student5/Desktop/Mitigation/src/service/inference_service.py), when `baseline_candidates` were passed in, the service recorded only the time spent inside the routing algorithm ($T_{\text{overhead}}$) as the total latency `latency_ms`. It completely omitted the model generation latency ($T_{\text{gen}}$) required to generate those candidate completions.
- **Correction:** Implemented decomposed latency accounting:
  $$T_{\text{e2e}} = T_{\text{gen}} + T_{\text{overhead}}$$
  Both components are now explicitly recorded and displayed side-by-side ($T_{\text{gen}}$ model generation time, $+T_{\text{overhead}}$ algorithmic routing overhead, and $T_{\text{e2e}}$ total end-to-end latency).

### Defect 2: Conflation of Correctness, Consistency, and Verification
- **Symptom:** Generic execution states failed to distinguish whether an answer was actually verified by an external oracle or simply agreed upon by multiple candidate completions. If no gold reference answer was supplied, answers risked being marked as evaluated or inferred from consensus.
- **Root Cause:** `is_correct` was treated as a binary flag without recording the *evaluator provenance*, and `verification_state` was loosely coupled to router internals.
- **Correction:** Strictly separated the three concepts:
  - **Factual Correctness:** Evaluated solely via `User Reference Ground Truth` or `Deterministic AST Oracle`. If neither exists, status is strictly set to `unknown` and evaluator is marked `Not Independently Evaluated`.
  - **Answer Consistency:** Measured across the approved cohort using pairwise Token F1 similarity and semantic equivalence. Explicitly labeled in the UI as *Token Similarity*, not factual truth.
  - **Standardized Verification State:** Mapped to 8 explicit research states: `DETERMINISTIC_VERIFIED`, `EVIDENCE_SUPPORTED`, `INSUFFICIENT_EVIDENCE`, `CONSENSUS_RETAINED`, `AMBIGUOUS_QUESTION`, `ABSTAINED`, `VERIFICATION_FAILED`, and `NOT_APPLICABLE`.

### Defect 3: Shallow Paraphrase Validation
- **Symptom:** Paraphrases were only validated using basic entity extraction, failing to detect alterations in mathematical powers (e.g. $7^{25} \to 7^{26}$), date intervals (e.g. $1776 \to 1799$), unit switches ($km \to miles$), negation/polarity flips, format drops ("in bullet points"), or missing multi-part requirements ("and explain why").
- **Root Cause:** [`ParaphraseService`](file:///c:/Users/Student5/Desktop/Mitigation/src/service/paraphrase_service.py) only had a simple 2-check validation method returning a boolean.
- **Correction:** Built a comprehensive 9-dimensional heuristic validator with 3-tier classification:
  - `● Likely Equivalent`
  - `▲ Potentially Non-Equivalent`
  - `■ Unable to Determine`
  Returns itemized issue tags for every detected conflict.

### Defect 4: Static Paraphrase Review Workflow
- **Symptom:** Users could not add custom prompt variations or remove questionable variants without resetting the whole session, and editing an input did not update the validation badges.
- **Root Cause:** Frontend rendered read-only or non-reactive input cards, and the backend lacked an endpoint to validate arbitrary user-edited prompt pairs.
- **Correction:** Added `POST /api/paraphrase/validate` to [`app.py`](file:///c:/Users/Student5/Desktop/Mitigation/app.py), integrated a debounced live validator in [`frontend/app.js`](file:///c:/Users/Student5/Desktop/Mitigation/frontend/app.js), and added `+ Add Variant` and `✕ Delete Variant` toolbar actions.

### Defect 5: Opaque Verification Traces & Provenance Leakage Risk
- **Symptom:** Verification drawers did not show the formalized AST expression or computed value, and raw evidence passages had the potential to leak internal filesystem paths.
- **Root Cause:** Passage dictionaries from the SQLite search included raw metadata, and AST results were only rendered as raw text.
- **Correction:** Sanitized all evidence passages to show clean corpus provenance (e.g., `SQLite FTS5 Local Corpus`) without private filesystem paths or credentials. Built an expandable audit drawer showing formalized AST expressions, computed values, retrieved passage excerpts, and explicit boolean indicators for `Relied on Consensus` vs. `Relied on Verification`.

### Defect 6: Missing Denominators and Misleading Statistical Scope
- **Symptom:** Metric cards showed percentage values without displaying exact sample size denominators ($k/N$), and there was no disclosure indicating that single interactive sessions are exploratory.
- **Root Cause:** Metrics payload only returned floating-point percentages.
- **Correction:** Updated [`InferenceService.compute_comparison_metrics`](file:///c:/Users/Student5/Desktop/Mitigation/src/service/inference_service.py) to return full execution counts (`total_cohort_prompts`, `baseline_success_count`, `mitigation_success_count`, `abstained_count`, `corrected_count`), added visual $k/N$ displays on all summary cards, and inserted an exploratory disclaimer banner: *(N = 5: Metric differences demonstrate pipeline behavior on this specific cohort; they do not represent statistical significance).*

---

## 3. Files Modified & Changes Implemented

| File | Purpose & Key Improvements |
| :--- | :--- |
| [`src/service/paraphrase_service.py`](file:///c:/Users/Student5/Desktop/Mitigation/src/service/paraphrase_service.py) | Implemented 9-dimensional heuristic validation (`validate_paraphrase`), 3-tier classification (`equivalence_tier` / `equivalence_status`), locked canonical prompt at index 0, and preserved backward-compatible tuple interface. |
| [`src/service/inference_service.py`](file:///c:/Users/Student5/Desktop/Mitigation/src/service/inference_service.py) | Decomposed latency instrumentation ($T_{\text{gen}}$, $T_{\text{overhead}}$, $T_{\text{e2e}}$), standardized verification states (`_map_standard_verification_state`), strict concept separation for correctness vs. consistency vs. verification, and explicit execution summary with numerators/denominators. |
| [`src/service/export_service.py`](file:///c:/Users/Student5/Desktop/Mitigation/src/service/export_service.py) | Added support for custom export directories, JSON/CSV exports containing 9D validation issues, decomposed latencies, standardized verification states, and proper handling of embedded multiline strings via `csv.DictReader`. |
| [`app.py`](file:///c:/Users/Student5/Desktop/Mitigation/app.py) | Added `POST /api/paraphrase/validate` route and handler (`_handle_paraphrase_validate`) for real-time validation of user-edited prompt variants. |
| [`frontend/index.html`](file:///c:/Users/Student5/Desktop/Mitigation/frontend/index.html) | Added 3-tier equivalence legend, `+ Add Variant` button, core scientific callout banner ("Consensus vs Verification"), exploratory sample disclaimer, and 6 comprehensive research metric cards. |
| [`frontend/style.css`](file:///c:/Users/Student5/Desktop/Mitigation/frontend/style.css) | Added styling for `.cohort-toolbar`, `.tier-legend`, `.legend-chip`, `.paraphrase-issue-tag`, `.btn-delete-variant`, `.scientific-callout`, `.exploratory-disclaimer`, `.latency-breakdown-row`, `.overhead-pill`, and `.trace-details-table`. |
| [`frontend/app.js`](file:///c:/Users/Student5/Desktop/Mitigation/frontend/app.js) | Rendered 3-tier validation chips and issue tags, connected debounced live validation on text input change, implemented custom variant addition and deletion, prevented duplicate submissions, rendered decomposed latencies, and built the transparent verification trace audit drawer. |
| [`tests/test_research_dashboard.py`](file:///c:/Users/Student5/Desktop/Mitigation/tests/test_research_dashboard.py) | Comprehensive 17-test suite validating all 9 validation dimensions, latency decomposition, concept separation, verification states, trace security, and export completeness. |

---

## 4. Verification and Regression Testing

All test suites were executed in the virtual environment (`Python 3.11.9`, `PyTorch 2.5.1`, `CUDA 12.1`):
1. **Targeted Research Dashboard Suite:**
   ```powershell
   .\.venv\Scripts\pytest.exe tests/test_research_dashboard.py -v
   ```
   **Outcome:** `17 passed in 56.32s` (100% pass rate).
2. **Server Endpoints & API Integration Suite:**
   ```powershell
   .\.venv\Scripts\pytest.exe tests/test_frontend_api.py -v
   ```
   **Outcome:** `12 passed in 2.65s` (100% pass rate).
3. **Core Phase 6 Router & Verifier Suites:**
   ```powershell
   .\.venv\Scripts\pytest.exe tests/test_phase6_corrective_engineering.py tests/test_phase6_evidence_verification.py -v
   ```
   **Outcome:** `36 passed in 0.99s` (100% pass rate).

Zero regressions occurred across existing or new test suites. All historical artifacts in `outputs/phase1/` through `outputs/phase6/` remain intact and unmodified.
