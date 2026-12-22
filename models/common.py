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
# None means "not pinned yet"; each phase pins the revision it downloads.
MODELS = {
    "x_encoder": {"id": "facebook/vjepa2-vitl-fpc64-256", "revision": None},
    "llama": {"id": "meta-llama/Llama-3.2-1B", "revision": None},
    "y_encoder": {"id": "google/embeddinggemma-300m", "revision": None},
    "decoder": {"id": "HuggingFaceTB/SmolLM2-360M", "revision": None},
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
