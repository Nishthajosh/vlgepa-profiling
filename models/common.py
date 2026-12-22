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
