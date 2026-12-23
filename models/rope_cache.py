"""Precomputed rotary tables for V-JEPA 2 attention (Phase 12, encoder mode "rope_cache").

Installed transformers 5.27.1, transformers/models/vjepa2/modeling_vjepa2.py:
  * rotate_queries_or_keys (l.180-204) rebuilds omega, freq, sin, cos and their repeats on EVERY call;
  * VJEPA2RopeAttention.forward (l.296+) calls get_position_ids, then apply_rotary_embeddings for keys and queries,
    each rotating 3 slices (frame / height / width) -> 6 rotations x ~15 small ops per layer x 24 layers per call.
The tables depend only on (token count N, head dim, dtype, device), never on the video. This module computes them
once (with the SAME operations, in the SAME dtype, so outputs are bit-identical - tested) and reuses them.

Applied per attention-module instance (no global monkey-patching of transformers):
    enable_rope_cache(xencoder.encoder)
"""
import types

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu (cluster: 2.14.1+cu126)

_TABLES: dict = {}   # shared by all layers: key -> (cos, sin) per slice


def _table(pos: torch.Tensor, D: int, dtype, device):
    """Exactly the table part of modeling_vjepa2.rotate_queries_or_keys (same ops, same dtype)."""
    omega = torch.arange(D // 2, dtype=dtype, device=device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega
    freq = pos.unsqueeze(-1) * omega
    return freq.cos().repeat(1, 1, 1, 2), freq.sin().repeat(1, 1, 1, 2)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exactly the application part of modeling_vjepa2.rotate_queries_or_keys."""
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * cos) + (y * sin)


def _cached_apply(self, qk: torch.Tensor, pos_ids):
    N = qk.shape[-2]
    key = (N, self.grid_size, self.d_dim, self.h_dim, self.w_dim, qk.dtype, qk.device)
    tabs = _TABLES.get(key)
    if tabs is None:
        if torch.compiler.is_compiling():
            raise RuntimeError("rope_cache: tables must be built before compiling (see models.encoder."
                               "apply_encoder_mode); building them inside a CUDA graph corrupts them on replay")
        d_mask, h_mask, w_mask = self._orig_get_position_ids(_dummy(N, qk.device))
        tabs = (_table(d_mask, self.d_dim, qk.dtype, qk.device),
                _table(h_mask, self.h_dim, qk.dtype, qk.device),
                _table(w_mask, self.w_dim, qk.dtype, qk.device))
        _TABLES[key] = tabs
        if qk.is_cuda:   # fixed address -> CUDA graphs read the tables in place instead of copying them each replay
            for t in (t for pair in tabs for t in pair):
                torch._dynamo.mark_static_address(t)
    s = 0
    parts = []
    for (cos, sin), dim in zip(tabs, (self.d_dim, self.h_dim, self.w_dim)):
        parts.append(_rotate(qk[..., s:s + dim], cos, sin))
        s += dim
    if s < self.attention_head_size:
        parts.append(qk[..., s:])
    return torch.cat(parts, dim=-1)


def _dummy(N: int, device):
    """get_position_ids only uses x.size(1) and x.device when masks is None."""
    return torch.empty(1, N, 0, device=device)


def _skip_position_ids(self, x, masks=None):
    if masks is not None:          # masked path (not used by VL-JEPA inference) -> original behaviour
        return self._orig_get_position_ids(x, masks)
    return None                    # cached apply ignores pos_ids


def enable_rope_cache(encoder_module: torch.nn.Module) -> int:
    """Patch every VJEPA2RopeAttention inside encoder_module. Returns the number of patched modules."""
    n = 0
    for mod in encoder_module.modules():
        if type(mod).__name__ == "VJEPA2RopeAttention" and not hasattr(mod, "_orig_get_position_ids"):
            mod._orig_get_position_ids = mod.get_position_ids
            mod.get_position_ids = types.MethodType(_skip_position_ids, mod)
            mod.apply_rotary_embeddings = types.MethodType(_cached_apply, mod)
            n += 1
    return n


def clear():
    _TABLES.clear()
