"""Phase 9 deep profiling of ONE configuration (presets P1-P6 or explicit flags).

  --mode torch : PyTorch Profiler. For every component separately (encoder, predictor, y_encoder, decoder |
                 encoder, llm_generate) it writes the top-25 operators by GPU time and a summary row with
                 GPU time per call, profiler-counted FLOPs per call and achieved TFLOP/s; plus a Chrome trace of
                 the whole end-to-end call (open locally at https://ui.perfetto.dev).
  --mode nsys  : workload for Nsight Systems. Warm-up, then cudaProfilerStart/Stop around `--iters` calls,
                 with NVTX labels on components and on every attention/MLP block. Run it under
                 `nsys profile --capture-range=cudaProfilerApi ...` (see cluster/profile.sbatch).

Timings under a profiler are inflated by profiler overhead: they explain WHERE time goes, they are never
used as latency results (those come from the Phase 8 sweep).

    python scripts/profile_deep.py --preset P1 --mode torch --device cuda
    python scripts/profile_deep.py --preset P3 --mode nsys  --device cuda
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import pandas as pd  # source: PyPI "pandas", version 3.1.2  # noqa: E402
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu (cluster: 2.14.1+cu126)  # noqa: E402

from models.common import parse_dtype, resolve_device, seed_everything  # noqa: E402
from models.encoder import random_video  # noqa: E402
from profiling import nvtx  # noqa: E402
from profiling.env_info import env_info  # noqa: E402
from profiling.run_config import make_labels, make_queries  # noqa: E402
from scripts.profile_once import build_model  # noqa: E402

# Each preset answers one question (see Phase 9 plan / LOG.md).
PRESETS = {
    "P1": dict(system="vljepa", frames=8, batch=1, queries=1, decode_rate=0.0),   # breakdown; slow encoder?
    "P2": dict(system="vljepa", frames=64, batch=1, queries=1, decode_rate=0.0),  # attention at long clips
    "P3": dict(system="vljepa", frames=8, batch=1, queries=1, decode_rate=1.0),   # decoder launch-bound?
    "P4": dict(system="vljepa", frames=8, batch=16, queries=1, decode_rate=0.0),  # batching -> compute-bound?
    "P5": dict(system="baseline", frames=8, batch=1, queries=1),                  # prefill vs decode
    "P6": dict(system="baseline", frames=8, batch=16, queries=1),                 # batched decode
}


def components(cfg, model, device):
    """Ordered {name: callable} — each component callable runs ONLY that component on fixed inputs."""
    video = random_video(cfg["batch"], cfg["frames"], device=device)
    queries = make_queries(cfg["queries"])
    max_new = cfg["max_new_tokens"]
    if cfg["system"] == "vljepa":
        with torch.inference_mode():
            visual = model.encode(video)
            emb = model.predict(visual, queries)
        labels = make_labels(cfg["num_labels"])
        comps = {"encoder": lambda: model.encode(video),
                 "predictor": lambda: model.predict(visual, queries),
                 "y_encoder_cold": lambda: model.y_encoder.encode(labels)}     # uncached label embedding
        if cfg["decode_rate"] > 0:
            n = max(1, round(cfg["decode_rate"] * emb.shape[0] * emb.shape[1]))
            comps["decoder"] = lambda: model.decode(emb.flatten(0, 1)[:n], max_new)
        rate = cfg["decode_rate"]
        e2e = lambda: model(video, queries, decode=rate > 0, decode_rate=rate, max_new_tokens=max_new)
    else:
        with torch.inference_mode():
            visual = model.encoder(video)
        comps = {"encoder": lambda: model.encoder(video),
                 "llm_generate": lambda: model.generate_from_visual(visual, queries, max_new)}
        e2e = lambda: model(video, queries, max_new_tokens=max_new)
    return comps, e2e


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _attr(evt, *names):
    for n in names:
        v = getattr(evt, n, None)
        if v is not None:
            return v
    return 0


def torch_profile(fn, device, iters, warmup):
    acts = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        acts.append(torch.profiler.ProfilerActivity.CUDA)
    for _ in range(warmup):
        fn()
    sync(device)
    with torch.profiler.profile(activities=acts, record_shapes=True, with_flops=True) as prof:
        for _ in range(iters):
            fn()
        sync(device)
    return prof


def op_table(prof, device, iters):
    """Per-operator rows (top by device time on GPU, by CPU time on CPU), times in ms PER CALL."""
    rows = []
    for e in prof.key_averages():
        dev_self = _attr(e, "self_device_time_total", "self_cuda_time_total") / 1000 / iters
        dev_tot = _attr(e, "device_time_total", "cuda_time_total") / 1000 / iters
        rows.append({"op": e.key, "calls_per_iter": e.count / iters,
                     "self_device_ms": dev_self, "device_total_ms": dev_tot,
                     "self_cpu_ms": e.self_cpu_time_total / 1000 / iters,
                     "gflops_per_iter": (e.flops or 0) / 1e9 / iters})
    df = pd.DataFrame(rows)
    key = "self_device_ms" if device.type == "cuda" else "self_cpu_ms"
    return df.sort_values(key, ascending=False).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--system", choices=["vljepa", "baseline"])
    ap.add_argument("--frames", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--queries", type=int)
    ap.add_argument("--decode-rate", type=float)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--num-labels", type=int, default=16)
    ap.add_argument("--mode", choices=["torch", "nsys"], required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", help="output dir (default results/profiles/<preset or 'custom'>)")
    a = ap.parse_args()

    cfg = dict(PRESETS[a.preset]) if a.preset else {}
    for k in ("system", "frames", "batch", "queries"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.decode_rate is not None:
        cfg["decode_rate"] = a.decode_rate
    cfg.setdefault("decode_rate", 0.0)
    cfg.update(max_new_tokens=a.max_new_tokens, num_labels=a.num_labels, dtype=a.dtype)
    missing = [k for k in ("system", "frames", "batch", "queries") if k not in cfg]
    if missing:
        ap.error(f"give --preset or all of {missing}")

    seed_everything(0)
    device, dtype = resolve_device(a.device), parse_dtype(a.dtype)
    out = a.out or os.path.join("results", "profiles", a.preset or "custom")
    os.makedirs(out, exist_ok=True)
    if device.type == "cpu":
        print("*** CPU run - CORRECTNESS CHECK ONLY ***")

    # labels: NVTX for nsys, record_function for the torch profiler
    nvtx.enable(nvtx=(a.mode == "nsys"), record_function=(a.mode == "torch"))
    model = build_model(cfg["system"], dtype, device)
    comps, e2e = components(cfg, model, device)
    hooked = 0
    if a.mode == "nsys":
        if cfg["system"] == "vljepa":
            hooked += nvtx.annotate_submodules(model.encoder, "encoder")
            hooked += nvtx.annotate_submodules(model.predictor, "predictor")
            if "decoder" in comps:
                hooked += nvtx.annotate_submodules(model.decoder, "decoder")
        else:
            hooked += nvtx.annotate_submodules(model.encoder, "encoder")
            hooked += nvtx.annotate_submodules(model.lm, "llm")

    # which attention kernel family each model uses ("sdpa", "eager", ...) - a key clue for kernel efficiency
    if cfg["system"] == "vljepa":
        attn_impl = {"encoder": model.encoder.config._attn_implementation,
                     "predictor": model.predictor.layers[0].self_attn.config._attn_implementation}
        if "decoder" in comps:
            attn_impl["decoder"] = model.decoder.lm.config._attn_implementation
    else:
        attn_impl = {"encoder": model.encoder.config._attn_implementation,
                     "llm": model.lm.config._attn_implementation}
    meta = {"cfg": cfg, "mode": a.mode, "warmup": a.warmup, "iters": a.iters, "nvtx_hooked_modules": hooked,
            "attn_implementation": attn_impl, **env_info(device)}
    with open(os.path.join(out, f"meta_{a.mode}.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"config {cfg} | mode {a.mode} | attention backends {attn_impl} | NVTX-hooked modules {hooked}")

    if a.mode == "nsys":
        with torch.inference_mode():
            for _ in range(a.warmup):
                e2e()
            sync(device)
            if device.type == "cuda":
                torch.cuda.profiler.start()          # nsys --capture-range=cudaProfilerApi starts here
            for _ in range(a.iters):
                with nvtx.region("iteration"):
                    e2e()
            sync(device)
            if device.type == "cuda":
                torch.cuda.profiler.stop()
        print(f"nsys workload done ({a.iters} captured iterations)")
        return

    # ---- torch mode: per component + end-to-end trace ----
    summary = []
    with torch.inference_mode():
        for name, fn in comps.items():
            prof = torch_profile(fn, device, a.iters, a.warmup)
            df = op_table(prof, device, a.iters)
            df.head(25).to_csv(os.path.join(out, f"top_ops_{name}.csv"), index=False)
            time_col = "self_device_ms" if device.type == "cuda" else "self_cpu_ms"
            total_ms, gflops = df[time_col].sum(), df["gflops_per_iter"].sum()
            summary.append({"component": name, f"{time_col}_per_call": total_ms, "profiler_gflops_per_call": gflops,
                            "achieved_tflops": gflops / total_ms if total_ms else None,
                            "top_op": df.loc[0, "op"], "top_op_share": df.loc[0, time_col] / total_ms if total_ms else None})
            print(f"\n=== {name}: {total_ms:.2f} ms/call ({time_col}), profiler FLOPs {gflops:.1f} GFLOP/call ===")
            print(df.head(10)[["op", "calls_per_iter", time_col, "gflops_per_iter"]].to_string(index=False))
        prof = torch_profile(e2e, device, a.iters, a.warmup)
        prof.export_chrome_trace(os.path.join(out, "trace_end_to_end.json"))
    pd.DataFrame(summary).to_csv(os.path.join(out, "component_summary.csv"), index=False)
    print("\n=== component summary (profiler time; NOT latency results) ===")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nwritten to {out}/ : component_summary.csv, top_ops_<component>.csv, trace_end_to_end.json, meta_torch.json")


if __name__ == "__main__":
    main()
