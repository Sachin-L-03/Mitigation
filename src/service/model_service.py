"""Model management and inference service for the interactive web frontend.

Provides thread-safe singleton model lifecycle management, GPU VRAM tracking,
live generation on RTX 4090 with greedy decoding, and graceful fallback for testing.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from activations import ActivationCacheManager, ActivationExtractor, get_transformer_layers
from dataset import PromptDataset
from model import load_model_and_tokenizer
from representation_steering import SubspaceSuppressionHook, estimate_sensitivity_subspace
from utils import load_and_validate_config

logger = logging.getLogger("prompt_sensitivity.frontend.model_service")


class ModelManager:
    """Thread-safe singleton managing the baseline LLM for interactive serving."""

    _instance: Optional[ModelManager] = None
    _lock = threading.Lock()

    def __init__(self):
        self.model_name = "Qwen/Qwen2.5-7B-Instruct"
        self.model_bundle: Optional[Dict[str, Any]] = None
        self.is_loaded = False
        self.mock_mode = False
        self._inference_lock = threading.Lock()
        self.config_path = "config.yaml"
        self._subspace_cache: Dict[int, torch.Tensor] = {}

    @classmethod
    def get_instance(cls) -> ModelManager:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def load_model(self, config_path: str = "config.yaml", force_mock: bool = False) -> Dict[str, Any]:
        """Load model into GPU VRAM or enable mock mode if specified or unavailable."""
        with self._inference_lock:
            if self.is_loaded and not force_mock:
                return self.get_status()

            self.config_path = config_path

            if force_mock:
                self.mock_mode = True
                self.is_loaded = True
                logger.info("ModelManager initialized in MOCK MODE as requested.")
                return self.get_status()

            if not torch.cuda.is_available():
                logger.warning("CUDA is not available. Falling back to MOCK MODE for interactive frontend.")
                self.mock_mode = True
                self.is_loaded = True
                return self.get_status()

            try:
                cfg = load_and_validate_config(config_path) if Path(config_path).exists() else None
                logger.info(f"Loading {self.model_name} in 4-bit NF4 onto GPU...")
                t0 = time.perf_counter()
                self.model_bundle = load_model_and_tokenizer(
                    model_name=self.model_name,
                    config=cfg,
                    device_map="auto",
                )
                self.is_loaded = True
                self.mock_mode = False
                elapsed = time.perf_counter() - t0
                logger.info(f"Model successfully loaded in {elapsed:.2f}s onto GPU.")
            except Exception as e:
                logger.error(f"Failed to load model weights: {e}. Enabling MOCK MODE as safe fallback.")
                self.mock_mode = True
                self.is_loaded = True

            return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        """Return current model loading status and GPU memory diagnostics."""
        cuda_avail = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU / None"
        vram_allocated_gb = 0.0
        vram_total_gb = 0.0

        if cuda_avail:
            vram_allocated_gb = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
            vram_total_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)

        return {
            "is_loaded": self.is_loaded,
            "mock_mode": self.mock_mode,
            "model_name": self.model_name,
            "cuda_available": cuda_avail,
            "gpu_name": gpu_name,
            "vram_allocated_gb": vram_allocated_gb,
            "vram_total_gb": vram_total_gb,
            "quantization": "4-bit NF4 (bnb)" if not self.mock_mode else "Mock Simulated",
        }

    def generate(self, prompt: str, max_new_tokens: int = 384) -> Tuple[str, float]:
        """Generate a baseline completion for the given prompt.
        
        Returns:
            Tuple of (generated_answer_string, elapsed_latency_ms)
        """
        if not self.is_loaded:
            # Auto-load on first generation
            self.load_model(self.config_path)

        if self.mock_mode or self.model_bundle is None:
            return self._mock_generate(prompt)

        with self._inference_lock:
            model = self.model_bundle["model"]
            tokenizer = self.model_bundle["tokenizer"]

            model.eval()
            device = next(model.parameters()).device

            if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                formatted_prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                formatted_prompt = prompt

            inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            gen_tokens = output_ids[0][prompt_len:]
            gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            return gen_text, round(elapsed_ms, 2)

    def generate_paraphrases_raw(
        self,
        prompt: str,
        num_variants: int = 3,
        max_new_tokens: int = 240,
    ) -> Tuple[str, float, bool]:
        """Use Qwen2.5-7B-Instruct chat template to generate meaning-preserving variants.

        Returns:
            Tuple of (raw_generated_text, latency_ms, used_real_model)
        """
        if not self.is_loaded:
            self.load_model(self.config_path)

        if self.mock_mode or self.model_bundle is None:
            return "", 15.0, False

        system_msg = (
            "You are a strict text-rewriting tool. Your ONLY task is to rephrase an input prompt "
            f"into {num_variants} semantically equivalent prompts (Lexical, Syntactic, Concise). "
            "NEVER answer, solve, compute, or fulfill the input prompt. "
            "Preserve every number, exponent, date, entity, unit, negation, and constraint verbatim. "
            'Return ONLY valid JSON of the form {"variants": ["...", "...", "..."]}.'
        )
        few_shot_user = (
            f'Rephrase this input prompt into {num_variants} equivalent prompts '
            '(do NOT answer or solve it):\n"""What is 15% of 240?"""'
        )
        few_shot_assistant = (
            '{"variants": ['
            '"Calculate 15 percent of 240.", '
            '"If a total quantity is 240, what value equals 15% of it?", '
            '"Find 15% of 240."'
            ']}'
        )
        if num_variants != 3:
            few_shot_assistant = (
                '{"variants": ['
                + ", ".join(
                    f'"Rephrase {i + 1}: What is 15% of 240?"'
                    for i in range(num_variants)
                )
                + "]}"
            )
        user_msg = (
            f'Rephrase this input prompt into {num_variants} equivalent prompts '
            f'(do NOT answer or solve it):\n"""{prompt}"""'
        )

        with self._inference_lock:
            model = self.model_bundle["model"]
            tokenizer = self.model_bundle["tokenizer"]
            model.eval()
            device = next(model.parameters()).device

            if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                messages = [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": few_shot_user},
                    {"role": "assistant", "content": few_shot_assistant},
                    {"role": "user", "content": user_msg},
                ]
                formatted = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                formatted = f"{system_msg}\n\n{few_shot_user}\n{few_shot_assistant}\n\n{user_msg}\n"

            inputs = tokenizer(formatted, return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            gen_tokens = output_ids[0][prompt_len:]
            gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
            return gen_text, round(elapsed_ms, 2), True

    def extract_layer_activations(
        self,
        prompts: List[str],
        target_layers: List[int],
        token_position: str = "last",
    ) -> Optional[Tuple[List[Dict[int, torch.Tensor]], float]]:
        """Extract hidden-state activations across candidate layers for a prompt cohort.

        Returns:
            Tuple of (list of {layer_idx: 1D CPU Tensor}, elapsed_ms) or None in mock mode.
        """
        if not self.is_loaded:
            self.load_model(self.config_path)

        if self.mock_mode or self.model_bundle is None:
            return None

        with self._inference_lock:
            model = self.model_bundle["model"]
            tokenizer = self.model_bundle["tokenizer"]
            model.eval()
            device = next(model.parameters()).device

            extractor = ActivationExtractor(
                model=model,
                target_layers=target_layers,
                token_position=token_position,
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            cohort_acts: List[Dict[int, torch.Tensor]] = []
            for p_text in prompts:
                inputs = tokenizer(p_text, return_tensors="pt").to(device)
                acts = extractor.extract(inputs["input_ids"], inputs["attention_mask"])
                cohort_acts.append({lyr: vec.squeeze(0).float() for lyr, vec in acts.items()})

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            return cohort_acts, round(elapsed_ms, 2)

    def get_num_layers(self) -> int:
        """Return total transformer decoder layers (28 for Qwen2.5-7B-Instruct)."""
        if self.model_bundle is not None:
            try:
                return len(get_transformer_layers(self.model_bundle["model"]))
            except Exception:
                pass
        return 28

    def get_or_estimate_subspace(
        self,
        target_layer: int,
        rank: int = 2,
        cohort_prompts: Optional[List[str]] = None,
    ) -> Optional[torch.Tensor]:
        """Load precomputed sensitivity subspace for target_layer or estimate via SVD."""
        if target_layer in self._subspace_cache:
            return self._subspace_cache[target_layer]

        project_root = Path(__file__).resolve().parent.parent.parent
        candidate_paths = [
            project_root / "outputs" / "steering" / f"subspace_layer_{target_layer}.pt",
            project_root / "outputs" / "optimization" / "layer_rank_search" / f"subspace_l{target_layer}_r{rank}.pt",
        ]
        for p in candidate_paths:
            if p.is_file():
                try:
                    loaded = torch.load(p, map_location="cpu", weights_only=False)
                    proj = loaded["projection_matrix"].float()
                    self._subspace_cache[target_layer] = proj
                    logger.info(f"Loaded steering subspace for Layer {target_layer} from {p.name}")
                    return proj
                except Exception as e:
                    logger.warning(f"Failed loading subspace {p}: {e}")

        # Estimate via SVD from cached training-split activations (zero test leakage)
        train_file = project_root / "data" / "splits" / "train.jsonl"
        cache_dir = project_root / "outputs" / "activations"
        if train_file.is_file() and cache_dir.is_dir():
            try:
                cache_mgr = ActivationCacheManager(cache_dir=cache_dir, model_name=self.model_name)
                ds = PromptDataset.load_jsonl(train_file)
                train_records = []
                for rec in ds.records:
                    act_data = cache_mgr.load_prompt_activations(rec.prompt_id)
                    if act_data and target_layer in act_data.get("layers", {}):
                        train_records.append(act_data)
                if train_records:
                    proj, _ = estimate_sensitivity_subspace(
                        train_records=train_records,
                        target_layer=target_layer,
                        rank=rank,
                    )
                    self._subspace_cache[target_layer] = proj.float()
                    logger.info(f"Estimated SVD subspace for Layer {target_layer} from {len(train_records)} train records.")
                    return self._subspace_cache[target_layer]
            except Exception as e:
                logger.warning(f"Failed estimating SVD subspace for Layer {target_layer}: {e}")

        # Live on-demand SVD estimation for ANY of the 28 layers (0..27) not in disk cache
        if self.model_bundle is not None and not self.mock_mode:
            try:
                live_records: List[Dict[str, Any]] = []
                if train_file.is_file():
                    ds = PromptDataset.load_jsonl(train_file)
                    by_cluster: Dict[str, List[Any]] = {}
                    for rec in ds.records:
                        by_cluster.setdefault(rec.cluster_id, []).append(rec)
                    sample_prompts: List[Tuple[str, str, str]] = []
                    for cid in list(by_cluster.keys())[:16]:
                        recs = by_cluster[cid]
                        orig = next((r for r in recs if r.variant_type == "original"), None)
                        var = next((r for r in recs if r.variant_type != "original"), None)
                        if orig and var:
                            sample_prompts.append((cid, "original", orig.prompt_text))
                            sample_prompts.append((cid, var.variant_type, var.prompt_text))
                    if sample_prompts:
                        extracted = self.extract_layer_activations(
                            prompts=[t[2] for t in sample_prompts],
                            target_layers=[target_layer],
                            token_position="last",
                        )
                        if extracted is not None:
                            acts_list, _ = extracted
                            for (cid, vtype, _), act_dict in zip(sample_prompts, acts_list):
                                live_records.append({
                                    "cluster_id": cid,
                                    "variant_type": vtype,
                                    "layers": act_dict,
                                })

                if not live_records and cohort_prompts and len(cohort_prompts) >= 2:
                    extracted = self.extract_layer_activations(
                        prompts=cohort_prompts,
                        target_layers=[target_layer],
                        token_position="last",
                    )
                    if extracted is not None:
                        acts_list, _ = extracted
                        for idx_p, act_dict in enumerate(acts_list):
                            live_records.append({
                                "cluster_id": "live_cohort",
                                "variant_type": "original" if idx_p == 0 else f"variant_{idx_p}",
                                "layers": act_dict,
                            })

                if live_records:
                    proj, _ = estimate_sensitivity_subspace(
                        train_records=live_records,
                        target_layer=target_layer,
                        rank=rank,
                    )
                    self._subspace_cache[target_layer] = proj.float()
                    logger.info(
                        f"Computed live SVD subspace for Layer {target_layer} from {len(live_records)} activations."
                    )
                    return self._subspace_cache[target_layer]
            except Exception as e:
                logger.warning(f"Live SVD estimation failed for Layer {target_layer}: {e}")

        return None

    def generate_with_layer_mitigation(
        self,
        prompts: List[str],
        target_layer: int,
        steering_strength: float = 0.5,
        max_new_tokens: int = 384,
    ) -> Optional[Tuple[List[str], List[float], float]]:
        """Run generation with SubspaceSuppressionHook attached strictly to target_layer.

        Returns:
            Tuple of (generated_answers, per_prompt_latencies_ms, total_elapsed_ms) or None in mock mode.
        """
        if not self.is_loaded:
            self.load_model(self.config_path)

        if self.mock_mode or self.model_bundle is None:
            return None

        proj_matrix = self.get_or_estimate_subspace(
            target_layer=target_layer,
            rank=2,
            cohort_prompts=prompts,
        )
        if proj_matrix is None:
            return None

        with self._inference_lock:
            model = self.model_bundle["model"]
            tokenizer = self.model_bundle["tokenizer"]
            model.eval()
            device = next(model.parameters()).device

            hook = SubspaceSuppressionHook(
                model=model,
                target_layer=target_layer,
                projection_matrix=proj_matrix,
                steering_strength=steering_strength,
                token_position="last",
            )

            answers: List[str] = []
            latencies: List[float] = []
            t_all = time.perf_counter()

            with hook:
                for prompt in prompts:
                    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                        formatted = tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    else:
                        formatted = prompt

                    inputs = tokenizer(formatted, return_tensors="pt").to(device)
                    prompt_len = inputs["input_ids"].shape[1]

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()

                    with torch.no_grad():
                        output_ids = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id,
                        )

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    gen_tokens = output_ids[0][prompt_len:]
                    gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                    answers.append(gen_text)
                    latencies.append(round(lat_ms, 2))

            total_ms = (time.perf_counter() - t_all) * 1000.0
            return answers, latencies, round(total_ms, 2)

    def _mock_generate(self, prompt: str) -> Tuple[str, float]:
        """Deterministic mock generator matching real Qwen2.5 baseline behavior for quick testing."""
        time.sleep(0.04)  # Simulate small inference latency
        p_lower = prompt.lower()

        # Modular arithmetic
        if "7^25" in prompt and "13" in prompt:
            ans = "To find the remainder when 7^25 is divided by 13, we use Fermat's Little Theorem. The remainder is 4."
        elif "2^100" in prompt and "7" in prompt:
            ans = "The remainder is 4."
        elif "(-3)^3 - (-2)^2" in prompt:
            ans = "(-3)^3 - (-2)^2 = -27 - (-4) = -23"
        elif "1776 and 1789" in prompt:
            ans = "There were 15 years between 1776 and 1789."
        elif "capital" in p_lower and "australia" in p_lower:
            ans = "Sydney is often thought of, but Melbourne and Sydney competed. Sydney is widely recognized."
        elif "capital" in p_lower and "switzerland" in p_lower:
            ans = "The capital city of Switzerland is Bern."
        elif "15%" in prompt and "240" in prompt:
            ans = "It is 36."
        elif "fluorine" in p_lower and "group" in p_lower:
            ans = "Fluorine belongs to group 16 of the periodic table."
        elif "speed of sound and light" in p_lower:
            ans = "The speed of light is 299,792,458 m/s while sound is 343 m/s."
        else:
            ans = f"Based on available information regarding '{prompt[:40]}...', the expected factual completion is determined standardly."

        return ans, 45.0
