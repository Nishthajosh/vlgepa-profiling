"""Named regions for profilers (Phase 9). OFF by default -> zero effect on normal runs / the sweep.

Two kinds of labels, switched on by `enable(...)` (or env VLJEPA_NVTX=1 / VLJEPA_RECORD_FUNCTION=1):
  * NVTX ranges (torch.cuda.nvtx): show up as named bars on the Nsight Systems timeline and can be used as
    filters by Nsight Compute.
  * torch.profiler.record_function: show up as named rows in the PyTorch Profiler / Chrome trace.

`region(name)` is used for whole components (encoder, predictor, y_encoder, decoder, llm_generate) and for
sub-steps (predictor.tokenize ...). `annotate_submodules(model, prefix)` adds NVTX ranges around every
attention and MLP block via forward hooks, e.g. "encoder.attn" / "encoder.mlp", so the timeline shows where
time goes INSIDE each layer. Names use "." not "/" because Nsight's NVTX filter syntax uses "/" for nesting.
"""
import contextlib
import os

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu (cluster: 2.14.1+cu126)

_STATE = {"nvtx": os.environ.get("VLJEPA_NVTX") == "1",
          "record_function": os.environ.get("VLJEPA_RECORD_FUNCTION") == "1"}

SUBMODULE_KINDS = {"attention": "attn", "self_attn": "attn", "mlp": "mlp"}


def enable(nvtx: bool | None = None, record_function: bool | None = None) -> None:
    if nvtx is not None:
        _STATE["nvtx"] = nvtx
    if record_function is not None:
        _STATE["record_function"] = record_function


def is_enabled() -> dict:
    return dict(_STATE)


@contextlib.contextmanager
def region(name: str):
    """Label a code region for NVTX and/or the PyTorch profiler (no-op when both are off)."""
    with contextlib.ExitStack() as stack:
        if _STATE["nvtx"] and torch.cuda.is_available():
            torch.cuda.nvtx.range_push(name)
            stack.callback(torch.cuda.nvtx.range_pop)
        if _STATE["record_function"]:
            stack.enter_context(torch.profiler.record_function(name))
        yield


def annotate_submodules(model: torch.nn.Module, prefix: str) -> int:
    """NVTX range around every attention / MLP submodule (forward pre/post hooks). Returns #modules hooked.
    Only does something when NVTX is enabled and CUDA is available."""
    if not (_STATE["nvtx"] and torch.cuda.is_available()):
        return 0
    n = 0
    for name, mod in model.named_modules():
        kind = SUBMODULE_KINDS.get(name.rsplit(".", 1)[-1])
        if kind is None:
            continue
        label = f"{prefix}.{kind}"
        mod.register_forward_pre_hook(lambda m, args, _l=label: torch.cuda.nvtx.range_push(_l))
        mod.register_forward_hook(lambda m, args, out: torch.cuda.nvtx.range_pop())
        n += 1
    return n
