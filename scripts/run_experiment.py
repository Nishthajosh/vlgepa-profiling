"""Run the sweep defined in configs/experiments.yaml; append one CSV row per configuration.

    python scripts/run_experiment.py --config configs/experiments.yaml --pilot --device cpu
    python scripts/run_experiment.py --config configs/experiments.yaml --device cuda --resume
    python scripts/run_experiment.py ... --systems vljepa --max-configs 20

Behaviour
  * Each system's model is loaded once and reused for all its configurations.
  * Out-of-memory -> row with status=OOM (and the error message); the sweep continues.
  * Any other error -> row with status=error; the sweep continues (inspect these rows!).
  * Every row carries GPU name, driver, CUDA, torch and transformers versions (profiling/env_info.py).
  * --resume skips configurations already present with status ok/OOM in the output CSV.
"""
import argparse
import gc
import itertools
import os
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import pandas as pd  # source: PyPI "pandas", version 3.1.2  # noqa: E402
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu  # noqa: E402
import yaml  # source: PyPI "pyyaml", version 6.0.5  # noqa: E402

from models.common import parse_dtype, resolve_device, seed_everything  # noqa: E402
from profiling.env_info import env_info  # noqa: E402
from profiling.run_config import profile_config  # noqa: E402
from scripts.profile_once import build_model  # noqa: E402

KEY_COLS = ["system", "frames", "batch", "queries", "decode_rate", "max_new_tokens", "task",
            "num_labels", "visual_tokens_mode", "dtype", "device_type"]


def expand(cfg: dict, pilot: bool, systems: list[str] | None) -> tuple[list[dict], int, int]:
    d = cfg["defaults"]
    if pilot:
        p = cfg["pilot"]
        rows = [{**d, **c} for c in p["configs"]]
        warmup, repeats = p["warmup"], p["repeats"]
    else:
        rows = []
        for system, spec in cfg["sweep"].items():
            keys, values = zip(*spec["grid"].items())
            for combo in itertools.product(*values):
                rows.append({**d, "system": system, **dict(zip(keys, combo))})
        warmup, repeats = d["warmup"], d["repeats"]
    for r in rows:
        r.pop("warmup", None); r.pop("repeats", None)
        if r["system"] == "baseline":  # fields that do not apply to the baseline
            r["decode_rate"], r["task"] = None, "generate"
    if systems:
        rows = [r for r in rows if r["system"] in systems]
    # cheap configurations first (results arrive early; a killed job loses only the expensive tail)
    sys_order = {s: i for i, s in enumerate(dict.fromkeys(r["system"] for r in rows))}
    rows.sort(key=lambda r: (sys_order[r["system"]], r["frames"] * r["batch"] * r["queries"],
                             r["frames"], r["batch"], r["queries"], r.get("decode_rate") or 0))
    return rows, warmup, repeats


def gpu_warmup(device, seconds: float = 15.0) -> None:
    """Run large matmuls for `seconds` so the GPU leaves its idle clock (~210 MHz seen on the L40S)
    before the first measured configuration."""
    if device.type != "cuda":
        return
    a = torch.randn(8192, 8192, device=device, dtype=torch.bfloat16)
    t0 = time.time()
    while time.time() - t0 < seconds:
        for _ in range(10):
            a @ a
        torch.cuda.synchronize(device)
    del a
    torch.cuda.empty_cache()


def colocated_jobs() -> str | None:
    """Other SLURM jobs on this node right now ('jobid:user:name;...'), a possible noise source."""
    node = os.environ.get("SLURMD_NODENAME")
    if not node:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-w", node, "-o", "%i:%u:%j"], capture_output=True,
                             text=True, timeout=20).stdout.split()
        me = os.environ.get("SLURM_JOB_ID")
        return ";".join(j for j in out if not j.startswith(f"{me}:"))
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({type(e).__name__})"


def is_oom(e: BaseException) -> bool:
    return isinstance(e, (torch.cuda.OutOfMemoryError, MemoryError)) or "out of memory" in str(e).lower()


def append_row(path: str, row: dict) -> None:
    """Append one row; if new columns appear, the file is rewritten with the union of columns."""
    new = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        if set(new.columns) <= set(old.columns):
            new.reindex(columns=old.columns).to_csv(path, mode="a", header=False, index=False)
            return
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def already_done(path: str, row: dict) -> bool:
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path)
    df = df[df["status"].isin(["ok", "OOM"])]
    for k in KEY_COLS:
        if k not in df.columns:
            return False
        v = row.get(k)
        df = df[df[k].isna()] if v is None else df[df[k].astype(str) == str(v)]
    return len(df) > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/experiments.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--systems", nargs="*", help="subset of systems, e.g. vljepa")
    ap.add_argument("--max-configs", type=int)
    ap.add_argument("--out", help="CSV path (default results/raw/<pilot|sweep>_<device>.csv)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    device = resolve_device(a.device)
    rows, warmup, repeats = expand(cfg, a.pilot, a.systems)
    if a.max_configs:
        rows = rows[: a.max_configs]
    out = a.out or os.path.join("results", "raw", f"{'pilot' if a.pilot else 'sweep'}_{device.type}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env = env_info(device)
    if device.type == "cpu":
        print("*** CPU run - CORRECTNESS CHECK ONLY, not a valid measurement ***")
    print(f"{len(rows)} configurations, warmup={warmup}, repeats={repeats} -> {out}")
    gpu_warmup(device)

    for system in dict.fromkeys(r["system"] for r in rows):  # keep order, one model at a time
        todo = [r for r in rows if r["system"] == system]
        model = build_model(system, parse_dtype(todo[0]["dtype"]), device,
                            {"visual_tokens": todo[0]["visual_tokens_mode"]})
        for i, r in enumerate(todo, 1):
            r = {**r, "device_type": device.type}
            if a.resume and already_done(out, r):
                print(f"[{system} {i}/{len(todo)}] skip (done): {r}")
                continue
            seed_everything(0)
            t0 = time.time()
            try:
                row = profile_config(r, model, device, warmup, repeats)
            except Exception as e:  # noqa: BLE001 - recorded, not hidden
                row = {**r, "status": "OOM" if is_oom(e) else "error", "error": f"{type(e).__name__}: {e}"[:500]}
                if row["status"] == "error":
                    traceback.print_exc()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            row.update(env)
            row["wall_time_s"] = time.time() - t0
            row["colocated_jobs"] = colocated_jobs()
            row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            append_row(out, row)
            e2e = row.get("end_to_end__median_ms")
            print(f"[{system} {i}/{len(todo)}] {row['status']:<5} "
                  f"e2e median={e2e if e2e is None else round(e2e, 1)} ms  cfg={r}")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"done -> {out}")
    if os.path.exists(out):  # short summary for the log
        df = pd.read_csv(out)
        print("\n=== summary ===")
        print(df.groupby(["system", "status"]).size().to_string())
        if "repeats" in df.columns:
            print("repeats per ok config: min", df.loc[df.status == "ok", "repeats"].min(),
                  "max", df.loc[df.status == "ok", "repeats"].max())


if __name__ == "__main__":
    main()
