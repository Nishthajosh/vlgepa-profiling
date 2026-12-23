"""Phase 12.5: why is compiled generation slow? (diagnostic, not a measurement sweep)

Runs a few configurations in gen_mode=compiled under three strategies and reads PyTorch's own compile
statistics next to the latency:
    shared          ONE model per system for all configurations (like the v2 sweep). First runs 8 untimed
                    "filler" shapes (different effective batch B*Q) so the model sees as many shapes as it did
                    in the sweep, then the target configurations.
    fresh           torch._dynamo.reset() + a NEW model before EVERY configuration (candidate fix)
    shared_limit64  like shared, but torch._dynamo.config.recompile_limit = 64 (alternative fix)
plus an eager reference (one eager model per system).

Hypothesis: in the sweep one model saw many shapes; each new shape recompiles; after recompile_limit (8) dynamo
silently falls back to eager while the static KV cache overhead remains.

Usage:
    python scripts/diagnose_compile.py --device cuda --out results/raw/diag/compile_diag.csv
    python scripts/diagnose_compile.py --device cpu --smoke     # laptop correctness check (2 frames, 2 configs)
"""
import argparse
import gc
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import pandas as pd  # source: PyPI "pandas", version 3.1.2
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu (cluster: 2.14.1+cu126)

from models.common import parse_dtype, resolve_device, seed_everything  # noqa: E402
from profiling.env_info import env_info  # noqa: E402

STRATEGIES = ("eager_ref", "shared", "fresh", "shared_limit64")
TARGETS = [  # (system, frames, batch, queries, decode_rate)
    ("baseline", 8, 1, 1, None),
    ("baseline", 8, 32, 1, None),
    ("baseline", 8, 4, 8, None),
    ("vljepa", 8, 1, 1, 1.0),
    ("vljepa", 8, 4, 1, 1.0),
]
FILLER_QUERIES = (2, 3, 5, 6, 7, 9, 10, 12)  # frames 8, batch 1 -> 8 distinct effective batch sizes B*Q


class LimitHits(logging.Handler):
    """Counts dynamo log records saying the recompile limit was hit (dynamo then stops compiling that frame)."""
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.n = 0
        self.rerecords = 0          # CUDA-graph re-recordings (Phase 12.5b: should only happen during warm-up)

    def emit(self, record):
        msg = record.getMessage()
        if "recompile_limit" in msg or "cache_size_limit" in msg:
            self.n += 1
        if "Re-recording" in msg:
            self.rerecords += 1


def dynamo_counts(hits: LimitHits) -> dict:
    from torch._dynamo.utils import counters
    stats = counters.get("stats", {})
    return {"unique_graphs": stats.get("unique_graphs", 0),
            "graph_breaks": sum(counters.get("graph_break", {}).values()),
            "recompiles": sum(counters.get("recompiles", {}).values()) if "recompiles" in counters else 0,
            "cudagraph_skips": counters.get("inductor", {}).get("cudagraph_skips", 0),
            "limit_hits": hits.n, "rerecords": hits.rerecords}


def set_recompile_limit(n: int):
    cfg = torch._dynamo.config
    name = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
    setattr(cfg, name, n)
    return name


def make_cfg(system, frames, batch, queries, decode_rate):
    cfg = {"system": system, "frames": frames, "batch": batch, "queries": queries, "decode_rate": decode_rate,
           "max_new_tokens": 16, "task": "embed" if system == "vljepa" else "generate", "num_labels": 16,
           "visual_tokens_mode": "all", "dtype": "bf16", "measure_y_encoder": False}
    return cfg


def free(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(strategy, targets, fillers, device, dtype, warmup, repeats, hits, build, profile, reset):
    """Returns result rows for one strategy. build/profile/reset are injected (tests mock them)."""
    rows = []
    gen_mode = "eager" if strategy == "eager_ref" else "compiled"
    reset()
    limit_name = set_recompile_limit(64 if strategy == "shared_limit64" else 8)
    systems = list(dict.fromkeys(t[0] for t in targets))
    for system in systems:
        sys_targets = [t for t in targets if t[0] == system]
        model = None if strategy == "fresh" else build(system, dtype, device, gen_mode=gen_mode)
        if strategy in ("shared", "shared_limit64"):
            for q in fillers:                                    # untimed: only to expose the model to many shapes
                profile(make_cfg(system, sys_targets[0][1], 1, q, 1.0 if system == "vljepa" else None),
                        model, device, 1, 1)
        for t in sys_targets:
            if strategy == "fresh":
                reset()
                model = build(system, dtype, device, gen_mode=gen_mode)
            before = dynamo_counts(hits)
            cfg = make_cfg(*t)
            try:
                row = profile(cfg, model, device, warmup, repeats)
                row["status"] = "ok"
            except torch.OutOfMemoryError as e:                  # noqa: PERF203
                row = dict(cfg, status="OOM", error=str(e)[:300])
            after = dynamo_counts(hits)
            row.update({"strategy": strategy, "gen_mode": gen_mode, "recompile_limit_setting": f"{limit_name}="
                        f"{getattr(torch._dynamo.config, limit_name)}", "n_fillers_before": len(fillers)
                        if strategy in ("shared", "shared_limit64") else 0})
            row.update({f"d_{k}": after[k] - before[k] for k in after})
            rows.append(row)
            print(f"[{strategy:15s}] {system:8s} f{t[1]} b{t[2]} q{t[3]}  {row['status']:4s} "
                  f"e2e={row.get('end_to_end__median_ms', float('nan')):9.1f} ms  first={row.get('first_call_ms') or 0:9.0f} ms  "
                  + " ".join(f"{k}={row[f'd_{k}']}" for k in after), flush=True)
            if strategy == "fresh":
                free(model); model = None
        if model is not None:
            free(model)
        reset()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/raw/diag/compile_diag.csv")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--smoke", action="store_true", help="2 frames, 2 configs, 1 warm-up, 2 repeats, 2 fillers")
    a = ap.parse_args()

    from scripts.profile_once import build_model
    from profiling.run_config import profile_config

    seed_everything(0)
    device, dtype = resolve_device(a.device), parse_dtype("bf16")
    targets, fillers, warmup, repeats = TARGETS, FILLER_QUERIES, a.warmup, a.repeats
    if a.smoke:
        targets = [("baseline", 2, 1, 1, None), ("vljepa", 2, 1, 1, 1.0)]
        fillers, warmup, repeats = FILLER_QUERIES[:2], 1, 2
    if device.type == "cpu":
        print("*** CPU run - CORRECTNESS CHECK ONLY ('compiled' behaves like 'static' on CPU) ***")

    hits = LimitHits()
    logging.getLogger("torch").addHandler(hits)       # dynamo + inductor/cudagraph (TORCH_LOGS artifacts) records
    build = lambda system, dtype, device, gen_mode: build_model(system, dtype, device,
                                                                 {"visual_tokens": "all"}, gen_mode=gen_mode)
    rows = []
    for s in a.strategies.split(","):
        rows += run(s, targets, fillers, device, dtype, warmup, repeats, hits, build, profile_config,
                    torch._dynamo.reset)
    env = env_info(device)
    df = pd.DataFrame([dict(r, **env) for r in rows])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    cols = ["strategy", "system", "frames", "batch", "queries", "status", "end_to_end__median_ms",
            "first_call_ms", "d_unique_graphs", "d_graph_breaks", "d_recompiles", "d_cudagraph_skips", "d_limit_hits", "d_rerecords"]
    print("\n=== summary ===")
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print(f"\nwritten -> {a.out}")


if __name__ == "__main__":
    main()
