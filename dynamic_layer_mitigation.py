"""Standalone Dynamic Sensitive-Layer Mitigation Experiment.

Demonstrates:
  1. Taking a question and generating 3 semantically equivalent variants via Qwen2.5-7B-Instruct.
  2. Running Baseline inference (greedy decoding) on Original + 3 variants.
  3. Profiling hidden-state cosine divergence across candidate layers [4, 8, 12, 16, 20, 24]
     and dynamically selecting the most sensitive layer OTHER than the first layer (L4).
  4. Mitigating ONLY that dynamically recommended layer L* (instead of static [16, 20, 24]):
       a) Dynamic Subspace Suppression at L* (SVD nuisance subspace from train activations)
       b) Dynamic Prefill Centroid Alignment at L* (aligning variant hidden states at L*)
  5. Reporting all generated answers, consistency (Token F1), and consistency gain without
     modifying any existing project files.

Usage:
  .\.venv\Scripts\python.exe dynamic_layer_mitigation.py --prompt "What is the remainder when 7^25 is divided by 13?"
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from activations import ActivationCacheManager, get_transformer_layers
from dataset import PromptDataset
from representation_steering import SubspaceSuppressionHook, estimate_sensitivity_subspace
from src.mitigation.metrics import compute_token_f1
from src.service.layer_sensitivity_service import LayerSensitivityService
from src.service.model_service import ModelManager
from src.service.paraphrase_service import ParaphraseService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("dynamic_layer_mitigation")


class PrefillCentroidAlignmentHook:
    """Aligns the prompt's last-token hidden state at target_layer toward a target vector.

    Applied strictly once per generation (on the prompt prefill forward pass),
    leaving autoregressive decoding steps untouched.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: int,
        anchor_vector: torch.Tensor,
        alpha: float = 0.75,
    ):
        self.model = model
        self.target_layer = target_layer
        self.anchor_vector = anchor_vector.detach().float()
        self.alpha = float(alpha)
        self.layers = get_transformer_layers(model)
        self.hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self.applied_prefill = False

    def reset(self) -> None:
        self.applied_prefill = False

    def _hook_fn(self, module: nn.Module, inp: Any, out: Any) -> Any:
        if self.applied_prefill or self.alpha <= 0.0:
            return out

        self.applied_prefill = True
        hs = out[0] if isinstance(out, tuple) else out
        hs_clone = hs.clone()
        orig_dtype = hs_clone.dtype

        cur_last = hs_clone[0, -1, :].float()
        anchor = self.anchor_vector.to(device=cur_last.device, dtype=torch.float32)
        blended = ((1.0 - self.alpha) * cur_last + self.alpha * anchor).to(dtype=orig_dtype)
        hs_clone[0, -1, :] = blended

        if isinstance(out, tuple):
            return (hs_clone,) + out[1:]
        return hs_clone

    def attach(self) -> None:
        if self.hook_handle is None:
            self.applied_prefill = False
            self.hook_handle = self.layers[self.target_layer].register_forward_hook(self._hook_fn)

    def remove(self) -> None:
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.remove()


def compute_pairwise_token_f1(answers: List[str]) -> float:
    """Compute mean pairwise Token F1 (%) across a list of answers."""
    if len(answers) < 2:
        return 100.0
    scores = [
        compute_token_f1(a, b)
        for a, b in itertools.combinations(answers, 2)
    ]
    return round(float(np.mean(scores)) * 100.0, 2) if scores else 100.0


def load_train_activations_for_layer(target_layer: int) -> List[Dict[str, Any]]:
    """Load cached training-split activations (zero val/test leakage) for SVD subspace."""
    train_file = PROJECT_ROOT / "data" / "splits" / "train.jsonl"
    cache_mgr = ActivationCacheManager(
        cache_dir=PROJECT_ROOT / "outputs" / "activations",
        model_name="Qwen/Qwen2.5-7B-Instruct",
    )

    train_records: List[Dict[str, Any]] = []
    if not train_file.is_file():
        return train_records

    ds = PromptDataset.load_jsonl(train_file)
    for rec in ds.records:
        act_data = cache_mgr.load_prompt_activations(rec.prompt_id)
        if act_data and target_layer in act_data.get("layers", {}):
            train_records.append(act_data)
    return train_records


def select_sensitive_layer_excluding_first(layer_analysis: Dict[str, Any]) -> Tuple[int, float]:
    """Select the highest-divergence layer strictly excluding the earliest candidate layer."""
    layers = sorted(layer_analysis.get("layers", []), key=lambda x: x["layer"])
    if len(layers) <= 1:
        lyr = layers[0]["layer"] if layers else 16
        div = layers[0]["live_divergence"] if layers else 0.0
        return lyr, div

    # Exclude the first (earliest) layer (e.g., Layer 4)
    non_first_layers = layers[1:]
    best = max(non_first_layers, key=lambda x: x["live_divergence"])
    return int(best["layer"]), float(best["live_divergence"])


def run_dynamic_experiment(
    question: str,
    alpha_align: float = 0.75,
    steering_strength: float = 0.5,
    subspace_rank: int = 2,
    use_mock: bool = False,
) -> Dict[str, Any]:
    """Execute full standalone dynamic sensitive-layer mitigation experiment."""
    mm = ModelManager.get_instance()
    mm.load_model(force_mock=use_mock)

    # 1. Generate 3 variants via Qwen
    para_res = ParaphraseService.generate_paraphrases(
        prompt=question,
        target_count=4,
        use_qwen=not use_mock,
    )
    prompts = [p["text"] for p in para_res["paraphrases"]]

    # 2. Baseline answers
    baseline_answers: List[str] = []
    baseline_latencies: List[float] = []
    for p in prompts:
        ans, lat_ms = mm.generate(p, max_new_tokens=384)
        baseline_answers.append(ans)
        baseline_latencies.append(lat_ms)

    # 3. Profile layer sensitivity & select most sensitive layer OTHER than first layer
    layer_analysis = LayerSensitivityService.analyze_cohort(prompts)
    first_layer = layer_analysis["candidate_layers"][0]
    rec_layer, rec_div = select_sensitive_layer_excluding_first(layer_analysis)

    # 4. Mitigate dynamically selected layer L*
    subspace_answers: List[str] = []
    centroid_answers: List[str] = []
    subspace_source = "unavailable"

    if not mm.mock_mode and mm.model_bundle is not None:
        model = mm.model_bundle["model"]

        # 4a. Subspace Suppression at L* using cached train activations
        train_acts = load_train_activations_for_layer(rec_layer)
        if train_acts:
            proj_matrix, singular_vals = estimate_sensitivity_subspace(
                train_records=train_acts,
                target_layer=rec_layer,
                rank=subspace_rank,
            )
            subspace_source = f"svd_train_activations_({len(train_acts)}_records)"
            steer_hook = SubspaceSuppressionHook(
                model=model,
                target_layer=rec_layer,
                projection_matrix=proj_matrix,
                steering_strength=steering_strength,
                token_position="last",
            )
            with steer_hook:
                for p in prompts:
                    ans, _ = mm.generate(p, max_new_tokens=384)
                    subspace_answers.append(ans)
        else:
            subspace_answers = list(baseline_answers)

        # 4b. Prefill Centroid Alignment at L* (pull variants toward cohort centroid at L*)
        extracted = mm.extract_layer_activations(
            prompts=prompts,
            target_layers=[rec_layer],
            token_position="last",
        )
        if extracted is not None:
            cohort_acts, _ = extracted
            vecs = [a[rec_layer] for a in cohort_acts]
            centroid_vec = torch.stack(vecs, dim=0).mean(dim=0)

            align_hook = PrefillCentroidAlignmentHook(
                model=model,
                target_layer=rec_layer,
                anchor_vector=centroid_vec,
                alpha=alpha_align,
            )
            with align_hook:
                for p in prompts:
                    align_hook.reset()
                    ans, _ = mm.generate(p, max_new_tokens=384)
                    centroid_answers.append(ans)
        else:
            centroid_answers = list(baseline_answers)
    else:
        subspace_answers = list(baseline_answers)
        centroid_answers = list(baseline_answers)

    base_f1 = compute_pairwise_token_f1(baseline_answers)
    subspace_f1 = compute_pairwise_token_f1(subspace_answers)
    centroid_f1 = compute_pairwise_token_f1(centroid_answers)

    return {
        "question": question,
        "paraphrase_source": para_res["generation_source"],
        "prompts": prompts,
        "excluded_first_layer": first_layer,
        "recommended_sensitive_layer": rec_layer,
        "recommended_layer_divergence": rec_div,
        "layer_divergences": {
            row["layer"]: row["live_divergence"]
            for row in layer_analysis["layers"]
        },
        "subspace_source": subspace_source,
        "steering_strength": steering_strength,
        "centroid_alpha": alpha_align,
        "baseline": {
            "answers": baseline_answers,
            "consistency_token_f1_pct": base_f1,
        },
        "dynamic_subspace_mitigation": {
            "target_layer": rec_layer,
            "answers": subspace_answers,
            "consistency_token_f1_pct": subspace_f1,
            "consistency_gain_pp": round(subspace_f1 - base_f1, 2),
        },
        "dynamic_centroid_alignment": {
            "target_layer": rec_layer,
            "answers": centroid_answers,
            "consistency_token_f1_pct": centroid_f1,
            "consistency_gain_pp": round(centroid_f1 - base_f1, 2),
        },
    }


def print_report(res: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("  DYNAMIC SENSITIVE-LAYER MITIGATION EXPERIMENT (NO STATIC [16, 20, 24])")
    print("=" * 78)
    print(f"Question:                  {res['question']}")
    print(f"Variant Generator:         {res['paraphrase_source']}")
    print(f"Excluded First Layer:      Layer {res['excluded_first_layer']}")
    print(f"Selected Layer to Mitigate:Layer {res['recommended_sensitive_layer']} (div={res['recommended_layer_divergence']:.5f})")
    print(f"Layer Divergences:         {res['layer_divergences']}")
    print("-" * 78)

    labels = ["Original", "Variant 1", "Variant 2", "Variant 3"]
    for i, prompt in enumerate(res["prompts"]):
        lbl = labels[i] if i < len(labels) else f"Variant {i}"
        print(f"\n[{lbl}] {prompt}")
        print(f"  * Baseline:                  {res['baseline']['answers'][i]}")
        print(f"  * Subspace Steer (L{res['recommended_sensitive_layer']}):     {res['dynamic_subspace_mitigation']['answers'][i]}")
        print(f"  * Centroid Align (L{res['recommended_sensitive_layer']}):     {res['dynamic_centroid_alignment']['answers'][i]}")

    print("\n" + "-" * 78)
    print(f"Baseline Consistency (Token F1):            {res['baseline']['consistency_token_f1_pct']}%")
    print(
        f"Dynamic Subspace Steer (L{res['recommended_sensitive_layer']}) Consistency: "
        f"{res['dynamic_subspace_mitigation']['consistency_token_f1_pct']}% "
        f"(Gain: {res['dynamic_subspace_mitigation']['consistency_gain_pp']:+.2f} pp)"
    )
    print(
        f"Dynamic Centroid Align (L{res['recommended_sensitive_layer']}) Consistency: "
        f"{res['dynamic_centroid_alignment']['consistency_token_f1_pct']}% "
        f"(Gain: {res['dynamic_centroid_alignment']['consistency_gain_pp']:+.2f} pp)"
    )
    print("=" * 78 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic Sensitive-Layer Mitigation Experiment")
    parser.add_argument(
        "--prompt",
        type=str,
        default="What is the remainder when 7^25 is divided by 13?",
        help="Input question to evaluate",
    )
    parser.add_argument("--alpha", type=float, default=0.75, help="Centroid alignment blend factor (0-1)")
    parser.add_argument("--strength", type=float, default=0.5, help="Subspace suppression strength")
    parser.add_argument("--rank", type=int, default=2, help="SVD subspace rank")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode without GPU")
    args = parser.parse_args()

    result = run_dynamic_experiment(
        question=args.prompt,
        alpha_align=args.alpha,
        steering_strength=args.strength,
        subspace_rank=args.rank,
        use_mock=args.mock,
    )
    print_report(result)


if __name__ == "__main__":
    main()
