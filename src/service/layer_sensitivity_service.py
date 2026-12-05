"""Layer-level prompt sensitivity profiling and causal edit-layer attribution service.

Extracts live residual-stream activations across candidate transformer layers
([4, 8, 12, 16, 20, 24]) for the user's question and its Qwen-generated variants,
combines them with the audited causal patching ranking and CREME LoRA / steering
selection artifacts, and identifies the most sensitive layer and selected edit layers.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.mitigation.metrics import compute_token_f1
from src.service.model_service import ModelManager
from utils import load_and_validate_config

logger = logging.getLogger("prompt_sensitivity.frontend.layer_sensitivity")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class LayerSensitivityService:
    """Computes live layer sensitivity and surfaces causal edit-layer selection."""

    DEFAULT_CANDIDATE_LAYERS = [4, 8, 12, 16, 20, 24]
    DEFAULT_EDIT_LAYERS = [16, 20, 24]
    DEFAULT_STEERING_LAYER = 16

    @classmethod
    def _load_audited_causal_data(cls) -> Dict[str, Any]:
        causal_path = PROJECT_ROOT / "outputs" / "causal" / "layer_causal_ranking.json"
        if causal_path.is_file():
            try:
                with open(causal_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to read causal ranking JSON: {e}")
        return {}

    @classmethod
    def _load_edit_config(cls) -> Dict[str, Any]:
        edit_cfg: Dict[str, Any] = {
            "method": "CREME Layer-Aware LoRA + Subspace Steering",
            "layers": list(cls.DEFAULT_EDIT_LAYERS),
            "rank": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "steering_layer": cls.DEFAULT_STEERING_LAYER,
            "steering_rank": 2,
            "steering_strength": 0.5,
        }

        adapter_cfg_path = PROJECT_ROOT / "outputs" / "parameter_editing" / "best_adapter" / "adapter_config.json"
        if adapter_cfg_path.is_file():
            try:
                with open(adapter_cfg_path, "r", encoding="utf-8") as f:
                    ac = json.load(f)
                if ac.get("layers_to_transform"):
                    edit_cfg["layers"] = sorted([int(x) for x in ac["layers_to_transform"]])
                if ac.get("r"):
                    edit_cfg["rank"] = int(ac["r"])
                if ac.get("lora_alpha"):
                    edit_cfg["lora_alpha"] = int(ac["lora_alpha"])
                if ac.get("target_modules"):
                    edit_cfg["target_modules"] = list(ac["target_modules"])
            except Exception as e:
                logger.warning(f"Could not read adapter_config.json: {e}")

        config_path = PROJECT_ROOT / "config.yaml"
        if config_path.is_file():
            try:
                cfg = load_and_validate_config(str(config_path))
                steer_cfg = cfg.get("representation_steering", {})
                edit_cfg["steering_layer"] = int(steer_cfg.get("target_layer", cls.DEFAULT_STEERING_LAYER))
                edit_cfg["steering_rank"] = int(steer_cfg.get("subspace_rank", 2))
                edit_cfg["steering_strength"] = float(steer_cfg.get("steering_strength", 0.5))
            except Exception as e:
                logger.warning(f"Could not read config.yaml steering settings: {e}")

        return edit_cfg

    @classmethod
    def analyze_cohort(cls, prompts: List[str]) -> Dict[str, Any]:
        """Profile representation sensitivity across candidate layers for a prompt cohort.

        Args:
            prompts: List where prompts[0] is the original question and prompts[1:] are variants.

        Returns:
            Dictionary containing live layer sensitivity metrics, audited causal ranking,
            most sensitive layer, and selected edit/steering layers.
        """
        causal_data = cls._load_audited_causal_data()
        edit_cfg = cls._load_edit_config()

        mm = ModelManager.get_instance()
        num_layers = mm.get_num_layers()
        candidate_layers = list(range(num_layers))
        causal_eval = causal_data.get("causal_evaluation", {})
        rep_div = causal_data.get("representation_divergences", {})
        top_recommended = [
            int(l) for l in causal_data.get("top_recommended_layers", [24, 20, 16])
        ]
        audited_sensitive_layer = top_recommended[0] if top_recommended else 24

        excluded_first_layer = candidate_layers[0] if len(candidate_layers) > 1 else None
        eligible_layers = candidate_layers[1:] if len(candidate_layers) > 1 else candidate_layers

        variant_prompts = prompts[1:] if len(prompts) > 1 else []
        variant_labels = [f"Variant {i}" for i in range(1, len(prompts))]
        prompt_labels = ["Original" if i == 0 else f"Variant {i}" for i in range(len(prompts))]

        # Attempt live activation extraction across ALL transformer layers (0..27)
        extracted = None
        extraction_latency_ms = 0.0
        if len(prompts) >= 2:
            extracted = mm.extract_layer_activations(
                prompts=prompts,
                target_layers=candidate_layers,
                token_position="last",
            )

        live_stats_by_layer: Dict[int, Dict[str, Any]] = {}
        if extracted is not None:
            cohort_acts, extraction_latency_ms = extracted
            analysis_mode = "live_gpu_activations"
            orig_acts = cohort_acts[0]
            n_prompts = len(cohort_acts)

            for lyr in candidate_layers:
                orig_vec = orig_acts.get(lyr)
                var_divs: List[float] = []
                if orig_vec is not None:
                    for v_acts in cohort_acts[1:]:
                        v_vec = v_acts.get(lyr)
                        if v_vec is not None:
                            cos_sim = float(
                                F.cosine_similarity(
                                    orig_vec.unsqueeze(0),
                                    v_vec.unsqueeze(0),
                                ).item()
                            )
                            div = max(0.0, 1.0 - cos_sim)
                            var_divs.append(round(div, 5))

                # Per-prompt mean cosine divergence against all other prompts in cohort (all 4 prompts)
                prompt_divs: List[float] = []
                for i in range(n_prompts):
                    vec_i = cohort_acts[i].get(lyr)
                    if vec_i is None or n_prompts < 2:
                        prompt_divs.append(0.0)
                        continue
                    others = []
                    for j in range(n_prompts):
                        if i == j:
                            continue
                        vec_j = cohort_acts[j].get(lyr)
                        if vec_j is not None:
                            cs = float(F.cosine_similarity(vec_i.unsqueeze(0), vec_j.unsqueeze(0)).item())
                            others.append(max(0.0, 1.0 - cs))
                    prompt_divs.append(round(float(np.mean(others)) if others else 0.0, 5))

                mean_div = float(np.mean(prompt_divs)) if prompt_divs else (float(np.mean(var_divs)) if var_divs else 0.0)
                max_div = float(np.max(prompt_divs)) if prompt_divs else (float(np.max(var_divs)) if var_divs else 0.0)
                live_stats_by_layer[lyr] = {
                    "live_divergence": round(mean_div, 5),
                    "live_similarity": round(max(0.0, 1.0 - mean_div), 5),
                    "live_max_divergence": round(max_div, 5),
                    "per_variant_divergence": var_divs,
                    "per_prompt_divergence": prompt_divs,
                }
        else:
            analysis_mode = "audited_causal_profile_mock"
            n_prompts = len(prompts)
            prompt_lex_divs: List[float] = []
            for i in range(n_prompts):
                if n_prompts < 2:
                    prompt_lex_divs.append(0.0)
                    continue
                others = [
                    max(0.02, 1.0 - compute_token_f1(prompts[i], prompts[j]))
                    for j in range(n_prompts) if j != i
                ]
                prompt_lex_divs.append(round(float(np.mean(others)), 4))

            orig_text = prompts[0] if prompts else ""
            lex_divs = [
                round(max(0.02, 1.0 - compute_token_f1(orig_text, vp)), 4)
                for vp in variant_prompts
            ]
            anchor_layers = sorted(int(k) for k in rep_div.keys()) if rep_div else [4, 8, 12, 16, 20, 24]
            anchor_vals = [
                float(rep_div.get(str(a), {}).get("within_cluster_divergence", 0.09))
                for a in anchor_layers
            ]
            for lyr in candidate_layers:
                if str(lyr) in rep_div:
                    base_div = float(rep_div[str(lyr)].get("within_cluster_divergence", 0.09))
                else:
                    base_div = float(np.interp(lyr, anchor_layers, anchor_vals))
                var_divs = [
                    round(base_div * (0.75 + 0.5 * ld), 5) for ld in lex_divs
                ]
                prompt_divs = [
                    round(base_div * (0.75 + 0.5 * pld), 5) for pld in prompt_lex_divs
                ]
                mean_div = float(np.mean(prompt_divs)) if prompt_divs else base_div
                max_div = float(np.max(prompt_divs)) if prompt_divs else base_div
                live_stats_by_layer[lyr] = {
                    "live_divergence": round(mean_div, 5),
                    "live_similarity": round(max(0.0, 1.0 - mean_div), 5),
                    "live_max_divergence": round(max_div, 5),
                    "per_variant_divergence": var_divs,
                    "per_prompt_divergence": prompt_divs,
                }

        # Determine live most sensitive layer OTHER than the first layer
        if eligible_layers:
            live_sensitive_layer = max(
                eligible_layers,
                key=lambda l: live_stats_by_layer[l]["live_divergence"],
            )
        else:
            live_sensitive_layer = audited_sensitive_layer

        selected_edit_layers = [live_sensitive_layer]
        selected_steering_layer = live_sensitive_layer
        edit_cfg["audited_layers"] = list(edit_cfg.get("layers", cls.DEFAULT_EDIT_LAYERS))
        edit_cfg["layers"] = selected_edit_layers
        edit_cfg["steering_layer"] = selected_steering_layer
        edit_cfg["method"] = f"Dynamic Layer-{live_sensitive_layer} Subspace Steering + Phase 6 Verification"

        layers_breakdown: List[Dict[str, Any]] = []
        for lyr in sorted(candidate_layers):
            c_info = causal_eval.get(str(lyr), {})
            d_info = rep_div.get(str(lyr), {})
            l_info = live_stats_by_layer.get(lyr, {})

            is_edit = lyr in selected_edit_layers
            is_steer = lyr == selected_steering_layer
            is_excluded = (excluded_first_layer is not None and lyr == excluded_first_layer)
            if is_edit and is_steer:
                role = "edit_and_steer"
            elif is_edit:
                role = "edit_lora"
            elif is_steer:
                role = "steer"
            elif is_excluded:
                role = "excluded_first"
            else:
                role = "monitored"

            has_causal = str(lyr) in causal_eval
            has_rep = str(lyr) in rep_div
            layers_breakdown.append({
                "layer": lyr,
                "live_divergence": l_info.get("live_divergence", 0.0),
                "live_similarity": l_info.get("live_similarity", 1.0),
                "live_max_divergence": l_info.get("live_max_divergence", 0.0),
                "per_variant_divergence": l_info.get("per_variant_divergence", []),
                "per_prompt_divergence": l_info.get("per_prompt_divergence", []),
                "causal_specificity": round(float(c_info.get("causal_specificity", 0.0)), 4) if has_causal else None,
                "mean_causal_restoration": round(float(c_info.get("mean_causal_restoration", 0.0)), 4) if has_causal else None,
                "sham_mean_restoration": round(float(c_info.get("sham_mean_restoration", 0.0)), 4) if has_causal else None,
                "separation_ratio": round(float(d_info.get("separation_ratio", 0.0)), 4) if has_rep else None,
                "audited_within_divergence": round(float(d_info.get("within_cluster_divergence", 0.0)), 5) if has_rep else None,
                "is_live_sensitive_peak": lyr == live_sensitive_layer,
                "is_excluded_first": is_excluded,
                "is_causal_sensitive_peak": lyr == audited_sensitive_layer,
                "is_selected_to_edit": is_edit,
                "is_selected_to_steer": is_steer,
                "role": role,
            })

        return {
            "analysis_mode": analysis_mode,
            "extraction_latency_ms": extraction_latency_ms,
            "total_model_layers": num_layers,
            "candidate_layers": sorted(candidate_layers),
            "excluded_first_layer": excluded_first_layer,
            "sensitive_layer": live_sensitive_layer,
            "sensitive_layer_divergence": live_stats_by_layer.get(live_sensitive_layer, {}).get("live_divergence", 0.0),
            "audited_sensitive_layer": audited_sensitive_layer,
            "audited_causal_specificity": round(
                float(causal_eval.get(str(audited_sensitive_layer), {}).get("causal_specificity", 0.0)), 4
            ),
            "top_recommended_layers": top_recommended,
            "selected_edit_layers": selected_edit_layers,
            "selected_steering_layer": selected_steering_layer,
            "edit_config": edit_cfg,
            "variant_labels": variant_labels,
            "prompt_labels": prompt_labels,
            "layers": layers_breakdown,
        }
