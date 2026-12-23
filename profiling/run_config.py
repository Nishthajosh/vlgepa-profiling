"""Profile ONE configuration and return one flat result row (used by profile_once.py and
run_experiment.py, so every measurement in the study goes through the same code path).

A configuration is a dict with:
    system          "vljepa" | "baseline"
    frames          input frames (even)
    batch           videos per call
    queries         queries per video
    decode_rate     VL-JEPA only: fraction of predictions decoded (0..1)
    max_new_tokens  tokens generated per decode (VL-JEPA decoder) / per answer (baseline)
    task            VL-JEPA only: "embed" (predict embedding) | "classify" (+ Y-encoder labels)
    num_labels      for task=classify
Inputs are random tensors: latency does not depend on pixel values (dense models, fixed lengths).
"""
import math
import time

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from models.encoder import expected_num_tokens, random_video
from profiling.energy import EnergyMeter, GpuSampler
from profiling.memory import PeakMemory
from profiling.timer import Timer

# Fixed-length query bank: every query has the same template, so query length is constant.
QUERY_TEMPLATE = "Question {i}: what is the person in the video doing right now?"
LABEL_TEMPLATE = "action class number {i}"


def make_queries(n: int) -> list[str]:
    return [QUERY_TEMPLATE.format(i=i) for i in range(n)]


def make_labels(n: int) -> list[str]:
    return [LABEL_TEMPLATE.format(i=i) for i in range(n)]


def choose_repeats(repeats, warm_ms: list[float]) -> int:
    """Fixed int -> that many. Dict {min, max, budget_s} -> as many as fit in budget_s, clamped to [min, max].

    The per-call cost is estimated from the LAST warm-up run (the first ones are slower: memory allocation,
    kernel selection, GPU clocks ramping up from idle).
    """
    if isinstance(repeats, int):
        return repeats
    lo, hi, budget_s = int(repeats["min"]), int(repeats["max"]), float(repeats["budget_s"])
    if not warm_ms:
        return hi
    per_call_s = max(warm_ms[-1], 1e-3) / 1000
    return max(lo, min(hi, math.ceil(budget_s / per_call_s)))


def measure_y_encoder(model, num_labels: int, timer, cold_runs: int = 5, warm_runs: int = 20) -> dict:
    """Y-encoder cost, measured AFTER (outside) the timed loop so it never changes end-to-end numbers.
    cold = embedding num_labels unseen labels (cache cleared each run); warm = the same labels from the cache."""
    import statistics
    labels = make_labels(num_labels)

    def timed(fn):
        timer.sync(); t0 = time.perf_counter(); fn(); timer.sync()
        return (time.perf_counter() - t0) * 1000

    model.label_embeddings(labels)                     # load the model + warm-up kernels
    cold = []
    for _ in range(cold_runs):
        model.y_encoder.clear_cache()
        cold.append(timed(lambda: model.label_embeddings(labels)))
    warm = [timed(lambda: model.label_embeddings(labels)) for _ in range(warm_runs)]
    return {"y_encoder_cold_ms": statistics.median(cold), "y_encoder_warm_ms": statistics.median(warm),
            "y_encoder_labels": num_labels}


def profile_config(cfg: dict, model, device, warmup: int, repeats) -> dict:
    """model: a VLJEPAPipeline (system=vljepa) or GenerativeBaseline (system=baseline).
    repeats: int (fixed) or {"min": .., "max": .., "budget_s": ..} (adaptive, see choose_repeats)."""
    device = torch.device(device)
    timer = Timer(device)
    model.timer = timer
    video = random_video(cfg["batch"], cfg["frames"], device=device)
    queries = make_queries(cfg["queries"])
    max_new = cfg.get("max_new_tokens", 16)

    if cfg["system"] == "vljepa":
        model.reset_decode_credit()
        if cfg.get("task", "embed") == "classify":
            labels = make_labels(cfg.get("num_labels", 16))
            model.y_encoder.clear_cache()
            # cold cost: embedding all labels once (cache miss), measured separately
            t0 = time.perf_counter(); model.label_embeddings(labels); timer.sync()
            y_cold_ms = (time.perf_counter() - t0) * 1000
            fn = lambda: model.classify(video, queries, labels)
        else:
            y_cold_ms = None
            fn = lambda: model(video, queries, decode_rate=cfg.get("decode_rate", 0.0), max_new_tokens=max_new)
    elif cfg["system"] == "baseline":
        y_cold_ms = None
        fn = lambda: model(video, queries, max_new_tokens=max_new)
    else:
        raise ValueError(cfg["system"])

    # warm-up here (timed) so the number of measured repeats can adapt to the cost of one call
    warm_ms = []
    for _ in range(warmup):
        timer.sync(); t0 = time.perf_counter(); fn(); timer.sync()
        warm_ms.append((time.perf_counter() - t0) * 1000)
    n_repeats = choose_repeats(repeats, warm_ms)

    mem, energy = PeakMemory(device), EnergyMeter(device.index or 0)
    sampler = GpuSampler(device.index or 0)                 # continuous clock / power / throttle sampling (v2)
    state_before = energy.gpu_state()
    stats = timer.measure(fn, warmup=0, repeats=n_repeats, around=(mem, energy, sampler))
    state_after = energy.gpu_state()
    model.timer = None

    row = dict(cfg)
    row.update({"status": "ok", "warmup": warmup, "repeats": n_repeats,
                "repeats_policy": str(repeats), "warmup_last_ms": warm_ms[-1] if warm_ms else None,
                # first call includes torch.compile / CUDA-graph capture for compiled modes (reported separately)
                "first_call_ms": warm_ms[0] if warm_ms else None,
                "visual_tokens": expected_num_tokens(cfg["frames"])})
    row.update({f"sampled_{k}": v for k, v in sampler.result.items()})
    if cfg["system"] == "vljepa" and cfg.get("measure_y_encoder"):
        row.update(measure_y_encoder(model, cfg.get("num_labels", 16), timer))
    row.update({f"{k}_before": v for k, v in state_before.items()})
    row.update({f"{k}_after": v for k, v in state_after.items()})
    for name, s in stats.items():
        row.update(s.as_dict(prefix=f"{name}__"))
    e2e_s = stats["end_to_end"].median_ms / 1000
    row["videos_per_s"] = cfg["batch"] / e2e_s
    row["queries_per_s"] = cfg["batch"] * cfg["queries"] / e2e_s
    if row.get("y_encoder_cold_ms") is None:              # do not overwrite the v2 measurement
        row["y_encoder_cold_ms"] = y_cold_ms
    row.update(mem.result)
    row.update(energy.result)
    if energy.result.get("energy_j") is not None:
        row["energy_j_per_call"] = energy.result["energy_j"] / n_repeats
    else:
        row["energy_j_per_call"] = None
    return row
