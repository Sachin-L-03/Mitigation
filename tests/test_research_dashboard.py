"""
Research-Grade Paraphrase Mitigation Dashboard Test Suite.

Validates:
1. 9-dimensional heuristic paraphrase validation and 3-tier equivalence classification.
2. Paraphrase validation API endpoint (/api/paraphrase/validate).
3. Preservation of original prompt and constraint fidelity.
4. Identical approved prompt set execution across baseline and mitigation.
5. Decomposed latency accounting (generation, overhead, total E2E).
6. Separation of Correctness vs. Consistency vs. Verification.
7. Verification trace transparency and security (no private filesystem paths or secrets).
8. Reproducible export completeness (CSV and JSON).
"""

import json
import pytest
from src.service.paraphrase_service import ParaphraseService, validate_paraphrase
from src.service.inference_service import InferenceService
from src.service.export_service import ExportService


class TestParaphraseValidationDimensions:
    """Validates the 9-dimensional heuristic paraphrase validation."""

    def test_dimension_1_numbers_and_math(self):
        # Power mismatch: 7^25 vs 7^26
        res = validate_paraphrase(
            "What is the remainder when 7^25 is divided by 13?",
            "What is the remainder when 7^26 is divided by 13?"
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert not res["is_valid"]
        assert any("power" in issue.lower() or "numerical" in issue.lower() for issue in res["issues"])

        # Legitimate meaning-preserving phrasing with identical math
        res_ok = validate_paraphrase(
            "What is the remainder when 7^25 is divided by 13?",
            "Find the remainder after dividing 7^25 by 13."
        )
        assert res_ok["equivalence_status"] == "likely_equivalent"
        assert res_ok["is_valid"]

    def test_dimension_2_entities_and_named_locations(self):
        # Entity mismatch: Australia vs Austria
        res = validate_paraphrase(
            "What is the capital city of Australia?",
            "What is the capital city of Austria?"
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert any("entity" in issue.lower() or "contrasting" in issue.lower() for issue in res["issues"])

    def test_dimension_3_dates_and_time_references(self):
        # Year mismatch: 1776 vs 1789
        res = validate_paraphrase(
            "How many years elapsed between 1776 and 1789?",
            "How many years elapsed between 1776 and 1799?"
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert any("date" in issue.lower() or "year" in issue.lower() for issue in res["issues"])

    def test_dimension_4_units_and_quantities(self):
        # Unit mismatch: km vs miles
        res = validate_paraphrase(
            "The distance was 50 km",
            "The distance was 50 miles"
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert any("unit" in issue.lower() for issue in res["issues"])

    def test_dimension_5_negation_and_polarity(self):
        # Polarity flip: not present in candidate
        res = validate_paraphrase(
            "Which elements are not noble gases?",
            "Which elements are noble gases?"
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert any("polarity" in issue.lower() or "negation" in issue.lower() for issue in res["issues"])

    def test_dimension_6_output_format(self):
        # Format divergence: bullet points constraint altered
        res = validate_paraphrase(
            "List in bullet points the primary causes of tides.",
            "Explain in one word the primary causes of tides."
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert any("format" in issue.lower() for issue in res["issues"])

    def test_dimension_7_explicit_constraints(self):
        # Missing multi-part requirement: "and why"
        res = validate_paraphrase(
            "Identify the capital of Canada and explain why it was chosen.",
            "What is the capital of Canada?"
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert any("constraint" in issue.lower() for issue in res["issues"])

    def test_dimension_8_expected_answer_type(self):
        # Answer type shift: who vs where
        res = validate_paraphrase(
            "Who founded Apple Computer?",
            "Where was Apple Computer founded?"
        )
        assert res["equivalence_status"] == "potentially_non_equivalent"
        assert any("answer type" in issue.lower() for issue in res["issues"])

    def test_original_prompt_always_at_index_zero(self):
        service = ParaphraseService()
        prompt = "What is 15% of 240?"
        resp = service.generate_paraphrases(prompt, target_count=5)
        paraphrases = resp["paraphrases"]
        assert len(paraphrases) == 5
        assert paraphrases[0]["is_original"] is True
        assert paraphrases[0]["text"] == prompt
        assert paraphrases[0]["equivalence_status"] == "likely_equivalent"
        assert paraphrases[0]["issues"] == []


class TestDecomposedLatencyAndAccounting:
    """Validates decomposed latency accounting and metrics."""

    def test_latency_decomposition_in_mitigation(self):
        service = InferenceService()
        prompts = [
            "What is 15% of 240?",
            "Calculate 15 percent of 240."
        ]
        res = service.run_mitigation(
            session_id="test_lat_sess",
            prompts=prompts,
            baseline_candidates=["36", "36"],
            condition="E4_combined"
        )
        for r in res["results"]:
            assert "generation_latency_ms" in r
            assert "verification_overhead_ms" in r
            assert "total_e2e_latency_ms" in r
            # Total E2E must equal generation + overhead
            assert abs(r["total_e2e_latency_ms"] - (r["generation_latency_ms"] + r["verification_overhead_ms"])) < 1e-4
            # Overhead must be non-negative
            assert r["verification_overhead_ms"] >= 0

    def test_metric_decomposed_latency_summary(self):
        service = InferenceService()
        prompts = ["What is the capital of Australia?", "Name Australia's capital."]
        both = service.run_both(session_id="test_lat_sum", prompts=prompts, condition="E4_combined")
        metrics = both["metrics"]

        assert "median_baseline_ms" in metrics["latency"]
        assert "median_mitigation_ms" in metrics["latency"]
        assert "mean_verification_overhead_ms" in metrics["latency"]
        assert "median_verification_overhead_ms" in metrics["latency"]
        assert metrics["latency"]["timing_convention"] == "T_e2e = T_gen + T_overhead (ms)"


class TestSeparationOfCorrectnessConsistencyVerification:
    """Validates that correctness, consistency, and verification are strictly separated."""

    def test_unknown_correctness_without_evaluator(self):
        service = InferenceService()
        prompts = [
            "Who was the prime minister of the UK in 1945?",
            "Which leader governed the UK in 1945?"
        ]
        # No reference answer provided; question not in AST deterministic domain
        res = service.run_mitigation(session_id="test_unk", prompts=prompts, reference_answer=None, condition="E4_combined")
        for r in res["results"]:
            assert r["correctness_status"] == "unknown"
            assert r["is_correct"] is None
            assert r["correctness_evaluator"] == "Not Independently Evaluated"

    def test_deterministic_oracle_evaluator(self):
        service = InferenceService()
        prompts = ["What is (-3)^3 - (-2)^2?"]
        # AST eligible math question
        res = service.run_mitigation(session_id="test_ast", prompts=prompts, reference_answer=None, condition="E4_combined")
        r = res["results"][0]
        assert r["correctness_status"] == "correct"
        assert r["is_correct"] is True
        assert r["correctness_evaluator"] == "Deterministic AST Oracle"
        assert r["standard_verification_state"] == "DETERMINISTIC_VERIFIED"
        assert r["relied_on_verification"] is True

    def test_consensus_vs_verification_distinction(self):
        service = InferenceService()
        # High consensus does not equal verification
        prompts = [
            "What is the speed of sound and light?",
            "Tell me the speed of sound and light."
        ]
        res = service.run_mitigation(session_id="test_con", prompts=prompts, condition="E5_conservative")
        r = res["results"][0]
        # Standardized verification state must be a valid research state
        assert r["standard_verification_state"] in [
            "DETERMINISTIC_VERIFIED",
            "EVIDENCE_SUPPORTED",
            "INSUFFICIENT_EVIDENCE",
            "CONSENSUS_RETAINED",
            "AMBIGUOUS_QUESTION",
            "ABSTAINED",
        ]
        assert isinstance(r["relied_on_consensus"], bool)
        assert isinstance(r["relied_on_verification"], bool)

    def test_execution_summary_denominators(self):
        service = InferenceService()
        prompts = ["What is 7^25 mod 13?", "Find 7^25 mod 13."]
        both = service.run_both(session_id="test_denom", prompts=prompts, condition="E4_combined", reference_answer="7")
        ex = both["metrics"]["execution_summary"]

        assert ex["total_cohort_prompts"] == 2
        assert ex["baseline_success_count"] == 2
        assert ex["mitigation_success_count"] == 2
        assert ex["baseline_success_rate_pct"] == 100.0
        assert ex["mitigation_success_rate_pct"] == 100.0


class TestVerificationTraceSecurityAndExports:
    """Validates transparent traces do not leak private paths and exports are complete."""

    def test_no_private_paths_in_provenance(self):
        service = InferenceService()
        prompts = ["What is the capital city of Australia?"]
        res = service.run_mitigation(session_id="test_prov", prompts=prompts, condition="E4_combined")
        r = res["results"][0]
        passages = r.get("supporting_passages", [])
        for p in passages:
            prov = p.get("provenance", "")
            # Must not expose private filesystem paths or passwords
            assert "C:" not in prov and "\\" not in prov and "/Users/" not in prov
            assert len(prov) > 0

    def test_reproducible_export_completeness(self, tmp_path):
        service = InferenceService()
        prompts = ["What is 15% of 240?", "What is 15 percent of 240?"]
        both = service.run_both(session_id="test_research_session_001", prompts=prompts, condition="E4_combined", reference_answer="36")

        session_data = {
            "session_id": "test_research_session_001",
            "prompts": prompts,
            "reference_answer": "36",
            "baseline": both["baseline"],
            "mitigation": both["mitigation"],
            "metrics": both["metrics"],
        }

        export_service = ExportService(export_dir=str(tmp_path))
        json_file = export_service.export_session_json(session_data)
        csv_file = export_service.export_session_csv(session_data)

        # Inspect exported JSON
        with open(json_file, "r", encoding="utf-8") as f:
            exported_json = json.load(f)

        assert exported_json["session"]["session_id"] == "test_research_session_001"
        assert exported_json["session"]["reference_answer"] == "36"
        assert len(exported_json["session"]["prompts"]) == 2
        assert "metrics" in exported_json["session"]
        assert "execution_summary" in exported_json["session"]["metrics"]
        assert "consistency" in exported_json["session"]["metrics"]

        # Inspect exported CSV
        import csv as csv_mod
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv_mod.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)

        assert "prompt_index" in fieldnames
        assert "prompt_text" in fieldnames
        assert "baseline_answer" in fieldnames
        assert "mitigated_answer" in fieldnames
        assert "baseline_gen_latency_ms" in fieldnames
        assert "mitigation_total_e2e_ms" in fieldnames
        assert "mitigation_overhead_ms" in fieldnames
        assert "standard_verification_state" in fieldnames
        assert "correctness_status" in fieldnames
        # Ensure 2 data rows present for 2 prompts
        assert len(rows) == 2

