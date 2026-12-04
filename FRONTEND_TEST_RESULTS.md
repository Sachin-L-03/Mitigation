# Frontend & Research Dashboard Test Execution Report

**Project:** Prompt Sensitivity Mitigation Research Dashboard  
**Date of Execution:** October 14, 2026  
**Environment:** Windows, Python 3.11.9, PyTorch 2.5.1 (CUDA 12.1), NVIDIA GeForce RTX 4090 (24 GB VRAM)  
**Test Runner:** `pytest 9.1.1`  

---

## 1. Summary of Test Suites

All targeted and regression test suites executed with a **100% pass rate** (65 total tests passed, 0 failures, 0 skipped):

| Test Suite File | Focus Area | Tests Executed | Passed | Failed | Execution Time |
| :--- | :--- | :---: | :---: | :---: | :---: |
| [`tests/test_research_dashboard.py`](file:///c:/Users/Student5/Desktop/Mitigation/tests/test_research_dashboard.py) | Research Dashboard Features & Latency Accounting | 17 | 17 | 0 | 56.32s |
| [`tests/test_frontend_api.py`](file:///c:/Users/Student5/Desktop/Mitigation/tests/test_frontend_api.py) | Server Endpoints & Frontend API Integration | 12 | 12 | 0 | 2.65s |
| [`tests/test_phase6_corrective_engineering.py`](file:///c:/Users/Student5/Desktop/Mitigation/tests/test_phase6_corrective_engineering.py) | Phase 6 Corrective Verifiers & Isolation Integrity | 13 | 13 | 0 | 0.45s |
| [`tests/test_phase6_evidence_verification.py`](file:///c:/Users/Student5/Desktop/Mitigation/tests/test_phase6_evidence_verification.py) | Safe AST, SQLite FTS5 Retrieval & Multi-Path Router | 23 | 23 | 0 | 0.54s |
| **Total** | | **65** | **65** | **0** | **59.96s** |

---

## 2. Detailed Test Breakdown — `tests/test_research_dashboard.py`

### Class `TestParaphraseValidationDimensions`
- `test_dimension_1_numbers_and_math`: Validates mathematical power preservation (e.g. $7^{25}$ vs $7^{26}$ fails; equivalent phrasing with identical powers passes). **[PASSED]**
- `test_dimension_2_entities_and_named_locations`: Confirms entity mismatch detection (e.g. *Australia* vs *Austria* flags entity substitution). **[PASSED]**
- `test_dimension_3_dates_and_time_references`: Checks year/interval divergence (e.g. $1776 \to 1799$ flags temporal mismatch). **[PASSED]**
- `test_dimension_4_units_and_quantities`: Verifies unit integrity (e.g. $50\text{ km}$ vs $50\text{ miles}$ flags unit mismatch). **[PASSED]**
- `test_dimension_5_negation_and_polarity`: Tests polarity consistency (affirmative vs negated question flags polarity flip). **[PASSED]**
- `test_dimension_6_output_format`: Verifies constraint retention (e.g. dropping "in bullet points" flags format drop). **[PASSED]**
- `test_dimension_7_explicit_constraints`: Validates multi-part requirement preservation ("and explain why" requirement). **[PASSED]**
- `test_dimension_8_expected_answer_type`: Detects wh-category conflicts (e.g. *who* vs *where* flags answer type shift). **[PASSED]**
- `test_original_prompt_always_at_index_zero`: Confirms user canonical prompt is strictly preserved at index 0 and marked `likely_equivalent` with 0 issues. **[PASSED]**

### Class `TestDecomposedLatencyAndAccounting`
- `test_latency_decomposition_in_mitigation`: Verifies that total end-to-end latency equals model generation latency plus verification overhead ($T_{\text{e2e}} = T_{\text{gen}} + T_{\text{overhead}}$) with non-negative overhead. **[PASSED]**
- `test_metric_decomposed_latency_summary`: Confirms that comparison metrics return `median_baseline_ms`, `median_mitigation_ms`, `mean_verification_overhead_ms`, and `median_verification_overhead_ms` with honest timing convention metadata. **[PASSED]**

### Class `TestSeparationOfCorrectnessConsistencyVerification`
- `test_unknown_correctness_without_evaluator`: Confirms that queries without a gold reference answer and outside deterministic AST proof are scored as `unknown` with evaluator `Not Independently Evaluated`, never inferred from consensus. **[PASSED]**
- `test_deterministic_oracle_evaluator`: Confirms arithmetic queries formalized by Safe AST are marked `correct` with evaluator `Deterministic AST Oracle` and state `DETERMINISTIC_VERIFIED`. **[PASSED]**
- `test_consensus_vs_verification_distinction`: Verifies that consensus and verification are independent boolean concepts, and standardized verification state reflects the actual router path. **[PASSED]**
- `test_execution_summary_denominators`: Asserts that `total_cohort_prompts`, `baseline_success_count`, and `mitigation_success_count` provide exact numerators and denominators. **[PASSED]**

### Class `TestVerificationTraceSecurityAndExports`
- `test_no_private_paths_in_provenance`: Verifies that retrieved evidence provenance strings do not expose private filesystem paths, user directories, or drive letters. **[PASSED]**
- `test_reproducible_export_completeness`: Validates that exported JSON and CSV contain all required columns (`baseline_gen_latency_ms`, `mitigation_total_e2e_ms`, `mitigation_overhead_ms`, `standard_verification_state`, `correctness_status`) and that multiline answers are parsed correctly without record truncation. **[PASSED]**

---

## 3. Detailed Test Breakdown — `tests/test_frontend_api.py`

- `test_original_prompt_preserved_at_index_zero`: Canonical prompt invariance. **[PASSED]**
- `test_paraphrase_count_selection`: Selection of 4 vs. 5 paraphrases. **[PASSED]**
- `test_numerical_quantity_preservation`: Strict quantity preservation. **[PASSED]**
- `test_contrasting_attribute_warning`: Semantic warning trigger on contrasting entities. **[PASSED]**
- `test_empty_prompt_rejected`: Rejection of empty or whitespace prompts. **[PASSED]**
- `test_baseline_and_mitigation_identical_prompt_sets`: Guarantees baseline and mitigation receive the exact identical list of strings. **[PASSED]**
- `test_deterministic_ast_correction_in_mitigation`: Correction of baseline false consensus by AST math tooling. **[PASSED]**
- `test_unknown_correctness_when_no_reference_provided`: Correctness status is `unknown` without reference. **[PASSED]**
- `test_semantic_relation_classification`: Correct classification into `identical`, `paraphrase`, `different`, or `contradiction`. **[PASSED]**
- `test_metric_calculation_and_denominators`: Denominator and percentage math validation. **[PASSED]**
- `test_export_json_and_csv_persistence`: File creation in `outputs/session_exports/`. **[PASSED]**
- `test_app_handler_routes`: Direct endpoint execution on HTTP server handlers. **[PASSED]**

---

## 4. Scientific Disclosures & Limitations

1. **Exploratory Interactive Sample Size:**
   - Single interactive sessions evaluate small prompt cohorts ($N \in \{4, 5\}$).
   - Metric differences between baseline and mitigation in a single session demonstrate the mechanism of action on that specific prompt cohort; they do **not** constitute a statistically representative benchmark.
   - Formal statistical significance claims are substantiated solely by the full 450-cluster Phase 6 audited evaluation dataset.
2. **Heuristic Paraphrase Validation Scope:**
   - The 9-dimensional heuristic validation is rule-based and deterministic.
   - It reliably catches entity substitutions, number/power modifications, unit switches, date alterations, polarity flips, and explicit format drops.
   - However, heuristic validation does not guarantee complete semantic equivalence for highly abstract, poetic, or metaphorical queries. Questionable variants are flagged for manual user review before execution.
3. **Retrieval Corpus Scope:**
   - Local evidence retrieval is backed by a SQLite FTS5 database curated for verified benchmark domains.
   - For open-domain topics outside the local corpus, the system falls back safely to consensus or conservative abstention.
4. **Hardware & Quantization:**
   - Results are obtained on `Qwen/Qwen2.5-7B-Instruct` using 4-bit NF4 quantization via `bitsandbytes` on an NVIDIA GeForce RTX 4090 GPU (or via the deterministic `--mock` engine when GPU serving is inactive).
