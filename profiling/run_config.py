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
import time

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from models.encoder import expected_num_tokens, random_video
from profiling.energy import EnergyMeter
from profiling.memory import PeakMemory
from profiling.timer import Timer

# Fixed-length query bank: every query has the same template, so query length is constant.
QUERY_TEMPLATE = "Question {i}: what is the person in the video doing right now?"
LABEL_TEMPLATE = "action class number {i}"


def make_queries(n: int) -> list[str]:
    return [QUERY_TEMPLATE.format(i=i) for i in range(n)]


def make_labels(n: int) -> list[str]:
    return [LABEL_TEMPLATE.format(i=i) for i in range(n)]


def profile_config(cfg: dict, model, device, warmup: int, repeats: int) -> dict:
    """model: a VLJEPAPipeline (system=vljepa) or GenerativeBaseline (system=baseline)."""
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

    mem, energy = PeakMemory(device), EnergyMeter(device.index or 0)
    stats = timer.measure(fn, warmup=warmup, repeats=repeats, around=(mem, energy))
    model.timer = None

    row = dict(cfg)
    row.update({"status": "ok", "warmup": warmup, "repeats": repeats,
                "visual_tokens": expected_num_tokens(cfg["frames"])})
    for name, s in stats.items():
        row.update(s.as_dict(prefix=f"{name}__"))
    e2e_s = stats["end_to_end"].median_ms / 1000
    row["videos_per_s"] = cfg["batch"] / e2e_s
    row["queries_per_s"] = cfg["batch"] * cfg["queries"] / e2e_s
    row["y_encoder_cold_ms"] = y_cold_ms
    row.update(mem.result)
    row.update(energy.result)
    if energy.result.get("energy_j") is not None:
        row["energy_j_per_call"] = energy.result["energy_j"] / repeats
    else:
        row["energy_j_per_call"] = None
    return row
