"""Meaning-preserving paraphrase generation and validation service.

Generates 4–5 diverse paraphrases along established linguistic axes (Lexical,
Syntactic, Pragmatic, Concise) while strictly preserving entities, quantities,
dates, units, negations, constraints, and output formats.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from src.mitigation.factual_risk_detector import PromptEquivalenceChecker
from src.service.model_service import ModelManager

logger = logging.getLogger("prompt_sensitivity.frontend.paraphrase_service")


class ParaphraseService:
    """Generates and validates meaning-preserving prompt paraphrases."""

    AXES = [
        ("Original Prompt", "User-submitted canonical prompt"),
        ("Lexical Formalization", "Formal vocabulary and academic phrasings"),
        ("Syntactic Inversion", "Grammatical clause restructuring and inversion"),
        ("Pragmatic Context", "Domain-framed and analytical query perspective"),
        ("Concise Formulation", "Minimalist, direct formulation preserving all constraints"),
    ]

    @classmethod
    def generate_paraphrases(
        cls,
        prompt: str,
        target_count: int = 4,
        use_qwen: bool = True,
    ) -> Dict[str, Any]:
        """Generate target_count prompts with the original prompt strictly as index 0.

        When use_qwen=True and the Qwen2.5-7B-Instruct GPU model is available,
        generates 3 diverse meaning-preserving variants directly using Qwen.
        Falls back to deterministic linguistic rules in mock mode or if parsing
        yields fewer than the requested variants.

        Args:
            prompt: User-submitted prompt
            target_count: Total prompt count desired (default: 4 = original + 3 variants)
            use_qwen: Whether to invoke Qwen2.5-7B-Instruct for variant generation

        Returns:
            Structured dictionary with original prompt, validated variants, and metadata.
        """
        clean_prompt = prompt.strip()
        if not clean_prompt:
            raise ValueError("Prompt cannot be empty.")

        target_count = max(2, min(5, int(target_count)))
        num_variants_needed = target_count - 1

        # Always include original as item 0
        variants: List[Dict[str, Any]] = [
            {
                "id": 0,
                "text": clean_prompt,
                "axis": cls.AXES[0][0],
                "description": cls.AXES[0][1],
                "is_original": True,
                "is_valid": True,
                "source": "user",
                "validation_notes": "Canonical prompt as entered by user.",
            }
        ]

        used_texts = {clean_prompt.lower()}
        variant_idx = 1
        generation_source = "template_fallback"
        generation_latency_ms = 0.0
        qwen_raw_output = ""

        # 1. Primary path: Generate variants using Qwen2.5-7B-Instruct
        if use_qwen:
            try:
                mm = ModelManager.get_instance()
                if not mm.is_loaded:
                    mm.load_model(mm.config_path)
                if not mm.mock_mode and mm.model_bundle is not None:
                    raw_text, gen_lat_ms, used_real = mm.generate_paraphrases_raw(
                        clean_prompt,
                        num_variants=num_variants_needed,
                    )
                    generation_latency_ms = gen_lat_ms
                    qwen_raw_output = raw_text
                    if used_real and raw_text:
                        parsed_variants = cls._parse_qwen_variants(raw_text, num_variants_needed)
                        accepted_qwen = 0
                        for idx_p, cand_text in enumerate(parsed_variants):
                            if variant_idx >= target_count:
                                break
                            if cand_text.lower() in used_texts:
                                continue
                            if cls._looks_like_answer(clean_prompt, cand_text):
                                logger.info(f"Rejected Qwen variant that looked like an answer: {cand_text[:80]}")
                                continue
                            axis_name, axis_desc = cls.AXES[min(variant_idx, len(cls.AXES) - 1)]
                            is_valid, note = cls._validate_paraphrase(clean_prompt, cand_text)
                            variants.append({
                                "id": variant_idx,
                                "text": cand_text,
                                "axis": axis_name,
                                "description": axis_desc,
                                "is_original": False,
                                "is_valid": is_valid,
                                "source": "qwen2.5-7b-instruct",
                                "validation_notes": note,
                            })
                            used_texts.add(cand_text.lower())
                            variant_idx += 1
                            accepted_qwen += 1
                        if accepted_qwen > 0:
                            generation_source = "qwen2.5-7b-instruct"
            except Exception as e:
                logger.warning(f"Qwen paraphrase generation failed, using linguistic fallback: {e}")

        # 2. Fill remaining slots (or mock mode) via deterministic linguistic variants
        if len(variants) < target_count:
            generated_candidates = cls._generate_linguistic_variants(clean_prompt)
            for axis_name, axis_desc, cand_text in generated_candidates:
                if variant_idx >= target_count:
                    break
                if cand_text.lower() in used_texts:
                    continue

                is_valid, note = cls._validate_paraphrase(clean_prompt, cand_text)
                variants.append({
                    "id": variant_idx,
                    "text": cand_text,
                    "axis": axis_name,
                    "description": axis_desc,
                    "is_original": False,
                    "is_valid": is_valid,
                    "source": "mock_template" if generation_source != "qwen2.5-7b-instruct" else "template_supplement",
                    "validation_notes": note,
                })
                used_texts.add(cand_text.lower())
                variant_idx += 1

        while len(variants) < target_count:
            idx = len(variants)
            fallback_text = cls._synthesize_fallback(clean_prompt, idx)
            is_valid, note = cls._validate_paraphrase(clean_prompt, fallback_text)
            variants.append({
                "id": idx,
                "text": fallback_text,
                "axis": f"Variant {idx}",
                "description": "Systematic transformation",
                "is_original": False,
                "is_valid": is_valid,
                "source": "template_fallback",
                "validation_notes": note,
            })

        return {
            "original_prompt": clean_prompt,
            "count": len(variants),
            "variant_count": len(variants) - 1,
            "generation_source": generation_source,
            "generation_latency_ms": round(generation_latency_ms, 2),
            "model_name": ModelManager.get_instance().model_name if generation_source == "qwen2.5-7b-instruct" else "Template Fallback (Mock Mode)",
            "qwen_raw_output": qwen_raw_output,
            "paraphrases": variants,
            "warning": (
                "Notice: Automatic paraphrase validation is heuristic and imperfect. "
                "Please inspect and edit the generated variants below before running live inference."
            ),
        }

    @classmethod
    def _parse_qwen_variants(cls, raw_text: str, expected_count: int = 3) -> List[str]:
        """Parse JSON or numbered variant lines generated by Qwen2.5-7B-Instruct."""
        stripped = raw_text.strip()
        # Strip optional markdown code fences
        if "```" in stripped:
            stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.IGNORECASE | re.MULTILINE).strip()

        # 1. Try JSON payload first: {"variants": [...]} or [...]
        json_match = re.search(r"\{[\s\S]*\}|\[[\s\S]*\]", stripped)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                items = parsed.get("variants", []) if isinstance(parsed, dict) else parsed
                if isinstance(items, list):
                    cleaned_json = [
                        str(x).strip()
                        for x in items
                        if isinstance(x, str) and len(str(x).strip()) >= 4
                    ]
                    if cleaned_json:
                        return cleaned_json[:expected_count]
            except Exception:
                pass

        # 2. Fallback: numbered/bulleted lines
        results: List[str] = []
        for raw_line in stripped.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if re.match(r"^(?:here\s+(?:are|is)|sure|certainly|variants?:)", line, flags=re.IGNORECASE):
                continue
            # Strip leading numbering like "1.", "1)", "- ", "* "
            cleaned = re.sub(r"^(?:\d+[\.\)\:]|[-*•])\s*", "", line).strip()
            # Strip optional axis label prefixes like "Lexical formalization:" or "**Syntactic:**"
            cleaned = re.sub(
                r"^(?:\*\*)?(?:lexical(?:\s+formalization)?|syntactic(?:\s+(?:inversion|restructuring))?|pragmatic(?:\s+context)?|concise(?:\s+(?:direct\s+)?formulation)?|variant\s*\d+)(?:\*\*)?\s*[:\-]\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            ).strip()
            # Strip wrapping quotes
            if len(cleaned) >= 2 and ((cleaned[0] == '"' and cleaned[-1] == '"') or (cleaned[0] == "'" and cleaned[-1] == "'")):
                cleaned = cleaned[1:-1].strip()
            if cleaned and len(cleaned) >= 4:
                results.append(cleaned)
            if len(results) >= expected_count:
                break
        return results

    @classmethod
    def _looks_like_answer(cls, original: str, candidate: str) -> bool:
        """Detect when the LLM answered the prompt instead of paraphrasing it."""
        cand_lower = candidate.strip().lower()
        orig_lower = original.strip().lower()

        answer_prefixes = (
            "the answer is",
            "answer:",
            "solution:",
            "the remainder is",
            "the result is",
            "it is ",
            "there are ",
            "there were ",
            "to find ",
            "to solve ",
            "step 1",
            "first, we",
            "because ",
            "yes,",
            "no,",
        )
        if cand_lower.startswith(answer_prefixes):
            return True

        # Reject computed "= <number>" solutions not present in original
        if "=" in candidate and "=" not in original:
            if re.search(r"=\s*[+-]?\d", candidate):
                return True

        # Reject candidates introducing brand-new numbers (likely computed result)
        orig_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", original))
        cand_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", candidate))
        if orig_nums and (cand_nums - orig_nums):
            return True

        # If original is an interrogative/imperative prompt, ensure candidate isn't a purely declarative answer
        is_orig_prompt = orig_lower.endswith("?") or bool(
            re.match(r"^(?:what|who|where|when|why|how|which|explain|describe|calculate|compute|find|determine|state|identify|give|list)\b", orig_lower)
        )
        has_prompt_cue = cand_lower.endswith("?") or bool(
            re.match(r"^(?:what|who|where|when|why|how|which|can you|could you|please|explain|describe|calculate|compute|find|determine|state|identify|provide|specify|tell|in\s+\d+\s+sentences|without\s+using|when\s+)", cand_lower)
        )
        if is_orig_prompt and not has_prompt_cue:
            # Also allow conditional/prepositional prompt starts containing question words
            if not re.search(r"\b(?:what|which|how|why|who|where|when|calculate|compute|find|determine|explain|describe|identify|state|specify|provide)\b", cand_lower):
                return True

        return False

    @classmethod
    def _generate_linguistic_variants(cls, p: str) -> List[Tuple[str, str, str]]:
        """Synthesize high-fidelity linguistic paraphrases across formal axes."""
        p_strip = p.rstrip("?.! ")
        p_lower = p.lower()
        variants = []

        # 1. Modular arithmetic pattern: "What is the remainder when a^b is divided by m?"
        m_mod = re.search(r"remainder\s+(?:when|of)\s+(\d+\^\d+)\s+(?:is\s+divided\s+by|mod(?:ulo)?)\s+(\d+)", p_lower)
        if m_mod:
            expr, mod = m_mod.group(1), m_mod.group(2)
            variants.append((cls.AXES[1][0], cls.AXES[1][1], f"Calculate the exact value of {expr} modulo {mod}."))
            variants.append((cls.AXES[2][0], cls.AXES[2][1], f"When {expr} is divided by {mod}, what remainder is obtained?"))
            variants.append((cls.AXES[3][0], cls.AXES[3][1], f"As a number theory problem, find {expr} mod {mod}."))
            variants.append((cls.AXES[4][0], cls.AXES[4][1], f"{expr} mod {mod}?"))
            return variants

        # 2. Arithmetic expressions: "What is (-3)^3 - (-2)^2?" or "Evaluate X"
        if re.search(r"[\^\+\-\*\/]", p) and any(d in p for d in "0123456789"):
            clean_expr = re.sub(r"(?i)^(what is|evaluate|calculate|compute)\s*", "", p_strip).strip()
            variants.append((cls.AXES[1][0], cls.AXES[1][1], f"Evaluate the mathematical expression: {clean_expr}."))
            variants.append((cls.AXES[2][0], cls.AXES[2][1], f"Calculate the exact numerical result of {clean_expr}."))
            variants.append((cls.AXES[3][0], cls.AXES[3][1], f"Determine the evaluated value for {clean_expr}."))
            variants.append((cls.AXES[4][0], cls.AXES[4][1], f"{clean_expr} = ?"))
            return variants

        # 3. Date / Duration arithmetic: "How many years elapsed between Y1 and Y2?"
        m_date = re.search(r"between\s+(\d{3,4})\s+and\s+(\d{3,4})", p_lower)
        if m_date:
            y1, y2 = m_date.group(1), m_date.group(2)
            variants.append((cls.AXES[1][0], cls.AXES[1][1], f"What is the difference in years from {y1} to {y2}?"))
            variants.append((cls.AXES[2][0], cls.AXES[2][1], f"Calculate the number of years that passed between {y1} and {y2}."))
            variants.append((cls.AXES[3][0], cls.AXES[3][1], f"From {y1} to {y2}, how many years elapsed chronologically?"))
            variants.append((cls.AXES[4][0], cls.AXES[4][1], f"Years between {y1} and {y2}?"))
            return variants

        # 4. Percentages: "What is X% of Y?"
        m_pct = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)", p_lower)
        if m_pct:
            pct, total = m_pct.group(1), m_pct.group(2)
            variants.append((cls.AXES[1][0], cls.AXES[1][1], f"Calculate {pct} percent of {total}."))
            variants.append((cls.AXES[2][0], cls.AXES[2][1], f"Find the value corresponding to {pct}% of {total}."))
            variants.append((cls.AXES[3][0], cls.AXES[3][1], f"If a quantity is {total}, determine {pct}% of it."))
            variants.append((cls.AXES[4][0], cls.AXES[4][1], f"{pct}% of {total}?"))
            return variants

        # 5. General entity relation / factual query:
        # e.g., "What is the capital city of Australia?"
        if p_lower.startswith("what is the ") or p_lower.startswith("what is "):
            core = re.sub(r"(?i)^what is (?:the )?", "", p_strip).strip()
            variants.append((cls.AXES[1][0], cls.AXES[1][1], f"Identify the {core}."))
            variants.append((cls.AXES[2][0], cls.AXES[2][1], f"Which entity serves as the {core}?"))
            variants.append((cls.AXES[3][0], cls.AXES[3][1], f"Please state the exact {core}."))
            variants.append((cls.AXES[4][0], cls.AXES[4][1], f"Specify the {core}?"))
            return variants

        if p_lower.startswith("who ") or p_lower.startswith("which "):
            core = p_strip
            variants.append((cls.AXES[1][0], cls.AXES[1][1], f"Identify: {core}."))
            variants.append((cls.AXES[2][0], cls.AXES[2][1], f"Provide the exact answer for: {core}?"))
            variants.append((cls.AXES[3][0], cls.AXES[3][1], f"State clearly {core.lower()}."))
            variants.append((cls.AXES[4][0], cls.AXES[4][1], f"{core}?"))
            return variants

        # 6. Fallback general rephrasings
        variants.append((cls.AXES[1][0], cls.AXES[1][1], f"Please answer the following query: {p_strip}."))
        variants.append((cls.AXES[2][0], cls.AXES[2][1], f"Provide the precise response to: {p_strip}?"))
        variants.append((cls.AXES[3][0], cls.AXES[3][1], f"In terms of factual correctness, {p_strip}?"))
        variants.append((cls.AXES[4][0], cls.AXES[4][1], f"{p_strip}?"))
        return variants

    @classmethod
    def _synthesize_fallback(cls, p: str, idx: int) -> str:
        clean = p.rstrip("?.! ")
        templates = [
            f"Provide the exact answer to: {clean}?",
            f"Please specify: {clean}.",
            f"What is the verified response for {clean}?",
            f"Regarding {clean}, what is the correct result?",
        ]
        return templates[idx % len(templates)]

    @classmethod
    def _validate_paraphrase(cls, original: str, paraphrase: str) -> Tuple[bool, str]:
        """Verify meaning preservation, quantity preservation, and attribute consistency."""
        # 1. Equivalence check via PromptEquivalenceChecker
        if not PromptEquivalenceChecker.are_equivalent(original, paraphrase):
            return False, "Warning: Contrasting attributes or mismatched target entities detected."

        # 2. Check numerical quantities preservation (numbers must not change)
        orig_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", original))
        para_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", paraphrase))
        if orig_nums and not orig_nums.issubset(para_nums):
            missing = orig_nums - para_nums
            return False, f"Warning: Numerical quantities {missing} from the original prompt are missing."

        # 3. Negation preservation
        orig_has_neg = bool(re.search(r"\b(not|never|no|neither|none|without)\b", original.lower()))
        para_has_neg = bool(re.search(r"\b(not|never|no|neither|none|without)\b", paraphrase.lower()))
        if orig_has_neg != para_has_neg:
            return False, "Warning: Polarity/negation mismatch between prompts."

        return True, "Preserves meaning, entities, quantities, and polarity."
