"""Shared helpers: model IDs/revisions, device/dtype parsing, seeding.

All model IDs used anywhere in the project live here, so SOURCES.md and the code
cannot drift apart. Revisions (commit hashes) are pinned in the phase that first
downloads each model.
"""
import os
import random

import numpy as np  # source: PyPI "numpy" (dependency of torch), see requirements.txt
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

# --- Models (exact Hugging Face IDs; revision = git commit on the Hub) ---------
# Revisions pinned 2026-12-22 (Hub commit at download time); also listed in SOURCES.md.
MODELS = {
    # https://huggingface.co/facebook/vjepa2-vitl-fpc64-256  (MIT)
    "x_encoder": {"id": "facebook/vjepa2-vitl-fpc64-256", "revision": "b3c1679b7c34d3255ef3547f27c7b226aefab26f"},
    # https://huggingface.co/meta-llama/Llama-3.2-1B  (Llama 3.2 Community License, gated)
    "llama": {"id": "meta-llama/Llama-3.2-1B", "revision": "4e20de362430cd3b72f300e6b0f18e50e7166e08"},
    # https://huggingface.co/google/embeddinggemma-300m  (Gemma Terms of Use, gated)
    "y_encoder": {"id": "google/embeddinggemma-300m", "revision": "57c266a740f537b4dc058e1b0cda161fd15afa75"},
    # https://huggingface.co/HuggingFaceTB/SmolLM2-360M  (Apache-2.0) -- decoder STAND-IN (assumption)
    "decoder": {"id": "HuggingFaceTB/SmolLM2-360M", "revision": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"},
}

SHARED_DIM = 1536  # VL-JEPA shared embedding space (paper)


GEN_MODES = ("eager", "static", "compiled")


def generation_kwargs(mode: str) -> dict:
    """Extra `generate()` arguments per generation mode (Phase 12), used by BOTH the VL-JEPA decoder stand-in and
    the baseline, so the comparison stays fair. Behaviour of the installed transformers 5.27.1
    (generation/utils.py): with a static (compileable) cache on CUDA, `_valid_auto_compile_criteria` (l.2463)
    compiles the per-token decode step via `get_compiled_call` (modeling_utils.py l.4889) while the prefill stays
    eager; `disable_compile=True` turns that off.
      eager    - default DynamicCache, no compilation (what the v1 sweep measured)
      static   - fixed-size KV cache, no compilation
      compiled - fixed-size KV cache + torch.compile(mode="reduce-overhead") = CUDA graphs per decode step
    On CPU, "compiled" silently behaves like "static" (transformers only auto-compiles on accelerators)."""
    from transformers import CompileConfig  # source: PyPI "transformers" (Hugging Face), version 5.27.1
    if mode == "eager":
        return {}
    if mode == "static":
        return {"cache_implementation": "static", "disable_compile": True}
    if mode == "compiled":
        return {"cache_implementation": "static",
                "compile_config": CompileConfig(mode="reduce-overhead", fullgraph=False, dynamic=False)}
    raise ValueError(f"generation mode must be one of {GEN_MODES}")


COMPILED_RECOMPILE_LIMIT = 64   # Phase 12.5: the default (8) was hit in the sweep -> dynamo silently fell back to eager


class GenerationRunner:
    """Calls `lm.generate(...)` for one generation mode, with a PERSISTENT KV cache in static/compiled modes.

    Why (Phase 12.5, job 8023): with `cache_implementation="static"`, generate() allocates a NEW StaticCache on every
    call. Its tensors are CUDA-graph "static inputs", so every call moved them to new addresses and the graph was
    re-recorded ("Re-recording ... reason=static input data pointer changed", ~5700 times) -> compiled generation was
    1.2-4.7x SLOWER than eager. Here one StaticCache per (batch, max_cache_len, dtype, device) is created once and
    `reset()` (zeroed in place, same storage) before each call, then passed as `cache=` (transformers 5.27.1,
    generation/utils.py l.2277-2289: a user cache must not be combined with `cache_implementation`).
    Eager mode is unchanged (default DynamicCache), so v1 eager numbers stay comparable."""

    def __init__(self, lm, mode: str):
        self.lm, self.mode = lm, mode
        self._kwargs = generation_kwargs(mode)
        self._kwargs.pop("cache_implementation", None)
        self.caches: dict = {}
        if mode == "compiled":
            cfg = torch._dynamo.config
            name = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, name, max(getattr(cfg, name), COMPILED_RECOMPILE_LIMIT))

    def cache_for(self, batch: int, max_cache_len: int, dtype, device):
        from transformers import StaticCache  # source: PyPI "transformers" (Hugging Face), version 5.27.1
        key = (batch, max_cache_len, dtype, str(device))
        cache = self.caches.get(key)
        if cache is None:
            cache = StaticCache(config=self.lm.config, max_cache_len=max_cache_len)
            self.caches[key] = cache
        else:
            cache.reset()                 # zero in place: same tensors, same data pointers
        return cache

    def generate(self, inputs_embeds, attention_mask, max_new_tokens: int, **kwargs):
        extra = dict(self._kwargs)
        if self.mode in ("static", "compiled"):
            B, L = inputs_embeds.shape[:2]
            extra["cache"] = self.cache_for(B, L + max_new_tokens, inputs_embeds.dtype, inputs_embeds.device)
        return self.lm.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                max_new_tokens=max_new_tokens, **kwargs, **extra)


def seed_everything(seed: int = 0) -> None:
    """Fix all random seeds so tests and runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def parse_dtype(name: str) -> torch.dtype:
    """'bf16' / 'fp16' / 'fp32' -> torch dtype."""
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' picks CUDA when available, else CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)
