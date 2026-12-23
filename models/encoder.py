"""X-encoder: frozen V-JEPA 2 ViT-L  (facebook/vjepa2-vitl-fpc64-256).

What it does
    video [B, T, 3, 256, 256]  ->  visual tokens [B, N, 1024]

How
    Uses `VJEPA2Model` from transformers 5.27.1
    (transformers/models/vjepa2/modeling_vjepa2.py). That checkpoint also contains
    V-JEPA 2's *own* predictor (used for V-JEPA 2 pre-training). VL-JEPA does not use
    it, so we keep only `model.encoder` and delete the predictor: this saves memory
    and makes sure our timings contain only the X-encoder.

Token count
    Patch embedding is a Conv3d with kernel = stride = (tubelet=2, 16, 16)
    (`VJEPA2PatchEmbeddings3D`), so
        N = (T // 2) * (256 // 16) * (256 // 16) = (T // 2) * 256.
    Position information is 3-D RoPE computed from the token index
    (`VJEPA2RopeAttention.get_position_ids`), so any T that is a multiple of 2 works,
    not only the 64 frames the checkpoint was trained with.
"""
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
from torch import nn  # source: same as torch
from transformers import VJEPA2Model  # source: PyPI "transformers" (Hugging Face), version 5.27.1

from models.common import MODELS
from models.rope_cache import enable_rope_cache


def expected_num_tokens(num_frames: int, crop_size: int = 256, patch_size: int = 16, tubelet_size: int = 2) -> int:
    """Analytical token count: (frames / tubelet) * (crop / patch)^2."""
    return (num_frames // tubelet_size) * (crop_size // patch_size) ** 2


ENCODER_MODES = ("eager", "rope_cache", "rope_cache+compile", "rope_cache+cudagraphs")


def apply_encoder_mode(encoder_module: nn.Module, mode: str):
    """Return the callable used to run the encoder for this mode (patches rope tables in place if requested)."""
    if mode == "eager":
        return encoder_module
    enable_rope_cache(encoder_module)
    if mode == "rope_cache":
        return encoder_module
    compiled = torch.compile(encoder_module, mode="reduce-overhead" if mode.endswith("cudagraphs") else None,
                             dynamic=False)
    seen_shapes = set()

    def run(**kwargs):
        # The RoPE tables must be built OUTSIDE the compiled graph: with CUDA graphs, a tensor created inside the
        # graph lives in the graph's private memory pool and is overwritten by the next replay (seen on the L40S,
        # job 8015: "accessing tensor output of CUDAGraphs that has been overwritten"). So the first call for each
        # new input shape runs the plain module once (fills models.rope_cache._TABLES in ordinary memory), then
        # the compiled module. This happens during warm-up only; it is never inside a timed call.
        shape = tuple(kwargs["pixel_values_videos"].shape)
        if shape not in seen_shapes:
            encoder_module(**kwargs)
            seen_shapes.add(shape)
        return compiled(**kwargs)

    run.compiled = compiled
    return run


class XEncoder(nn.Module):
    """Frozen V-JEPA 2 ViT-L video encoder (encoder only, no V-JEPA 2 predictor).

    mode (Phase 12 ablation, added one step at a time):
      eager                  - transformers as installed
      rope_cache             - precomputed rotary tables (models/rope_cache.py; bit-identical output)
      rope_cache+compile     - + torch.compile (default mode: kernel fusion)
      rope_cache+cudagraphs  - + torch.compile(mode="reduce-overhead"): CUDA graphs, one launch per call
    """

    hidden_size = 1024

    def __init__(self, dtype: torch.dtype = torch.bfloat16, device: torch.device | str = "cpu", mode: str = "eager"):
        super().__init__()
        if mode not in ENCODER_MODES:
            raise ValueError(f"encoder mode must be one of {ENCODER_MODES}")
        spec = MODELS["x_encoder"]
        full = VJEPA2Model.from_pretrained(spec["id"], revision=spec["revision"], dtype=dtype)
        self.config = full.config
        self.encoder = full.encoder          # keep the ViT-L encoder ...
        del full.predictor                   # ... and free V-JEPA 2's own predictor
        del full
        self.encoder.to(device).eval().requires_grad_(False)
        self.dtype = dtype
        self.mode = mode
        self._run = apply_encoder_mode(self.encoder, mode)

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters())

    @torch.inference_mode()
    def forward(self, video: torch.Tensor) -> torch.Tensor:
        """video: [B, T, 3, 256, 256] (T even) -> tokens [B, (T//2)*256, 1024]."""
        if video.dim() != 5 or video.shape[2] != 3:
            raise ValueError(f"expected [B, T, 3, H, W], got {tuple(video.shape)}")
        video = video.to(device=self.device, dtype=self.dtype)
        if self.mode.endswith("cudagraphs"):
            torch.compiler.cudagraph_mark_step_begin()   # new graph-replay step: earlier outputs may be overwritten
            return self._run(pixel_values_videos=video).last_hidden_state.clone()
        return self._run(pixel_values_videos=video).last_hidden_state


def random_video(batch: int, frames: int, size: int = 256, dtype=torch.float32, device="cpu") -> torch.Tensor:
    """Random normalised video tensor (speed does not depend on pixel content)."""
    return torch.randn(batch, frames, 3, size, size, dtype=dtype, device=device)
