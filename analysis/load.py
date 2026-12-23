"""Load the sweep CSV, validate it, and add derived columns.

Statistics conventions (also stated on every figure):
  * latency: median; tail: P95 (P99 only meaningful when n = 100)
  * throughput / energy: MEAN latency (with fractional decode rates the latency is bimodal:
    some calls decode, some do not - the median hides the decode cost)
"""
import os

import numpy as np  # source: PyPI "numpy", see requirements.txt
import pandas as pd  # source: PyPI "pandas", version 3.1.2

from analysis import flops as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP = os.path.join(ROOT, "results", "raw", "sweep_cuda.csv")
TABLE_DIR = os.path.join(ROOT, "results", "tables")
REQUIRED = ["system", "frames", "batch", "queries", "decode_rate", "status", "repeats",
            "end_to_end__median_ms", "end_to_end__mean_ms", "end_to_end__p95_ms", "encoder__median_ms",
            "peak_allocated_mb", "energy_j_per_call", "gpu_name", "torch"]


def load(path: str = SWEEP) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df["decode_rate"] = df["decode_rate"].astype(float)          # NaN for the baseline
    df["predictions"] = df["batch"] * df["queries"]
    df["visual_tokens_n"] = df["frames"].map(F.visual_tokens)
    df["tokens_per_call"] = df["predictions"] * (df["visual_tokens_n"] + F.QUERY_TOKENS)
    df["ok"] = df["status"] == "ok"
    ok = df["ok"]
    df.loc[ok, "ms_per_prediction"] = df.loc[ok, "end_to_end__mean_ms"] / df.loc[ok, "predictions"]
    df.loc[ok, "j_per_prediction"] = df.loc[ok, "energy_j_per_call"] / df.loc[ok, "predictions"]
    df.loc[ok, "predictions_per_s"] = 1000 / df.loc[ok, "ms_per_prediction"]
    df["outlier"] = ok & (df["end_to_end__max_ms"] > 2 * df["end_to_end__median_ms"])
    return df


def split(df: pd.DataFrame):
    return df[df.system == "vljepa"].copy(), df[df.system == "baseline"].copy()


def crossover_rate(v_means: dict, base_mean: float):
    """Decode rate at which VL-JEPA mean latency equals the baseline's, by linear interpolation over the
    measured rates (e.g. {0: ms, 0.35: ms, 1.0: ms}).
    Returns (rate, kind): kind = 'interpolated' | 'always_faster' (still faster at rate 1.0) |
    'never_faster' (slower already at rate 0)."""
    rates = sorted(v_means)
    ys = [v_means[r] for r in rates]
    if ys[0] >= base_mean:
        return 0.0, "never_faster"
    if ys[-1] <= base_mean:
        return 1.0, "always_faster"
    for (r0, y0), (r1, y1) in zip(zip(rates, ys), zip(rates[1:], ys[1:])):
        if y0 <= base_mean <= y1:
            return r0 + (base_mean - y0) / (y1 - y0) * (r1 - r0), "interpolated"
    return float("nan"), "non_monotone"


def vs_baseline_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (frames, batch, queries) present for BOTH systems with status ok."""
    v, b = split(df[df.ok])
    rows = []
    for (fr, bs, q), g in v.groupby(["frames", "batch", "queries"]):
        bb = b[(b.frames == fr) & (b.batch == bs) & (b.queries == q)]
        if bb.empty or g.decode_rate.nunique() < 3:
            continue
        means = dict(zip(g.decode_rate, g.end_to_end__mean_ms))
        energy = dict(zip(g.decode_rate, g.energy_j_per_call))
        base_ms, base_j = float(bb.end_to_end__mean_ms.iloc[0]), float(bb.energy_j_per_call.iloc[0])
        rate, kind = crossover_rate(means, base_ms)
        rows.append({"frames": fr, "batch": bs, "queries": q, "predictions": bs * q,
                     "baseline_mean_ms": base_ms, **{f"vljepa_mean_ms_r{r}": m for r, m in means.items()},
                     "speedup_r0": base_ms / means[0.0], "speedup_r1": base_ms / means[1.0],
                     "energy_ratio_r0": base_j / energy[0.0], "crossover_decode_rate": rate,
                     "crossover_kind": kind})
    return pd.DataFrame(rows)


def save_table(df: pd.DataFrame, name: str) -> str:
    os.makedirs(TABLE_DIR, exist_ok=True)
    p = os.path.join(TABLE_DIR, f"{name}.csv")
    df.to_csv(p, index=False)
    return p


def achieved_tflops(row) -> dict:
    """Analytical FLOPs / measured median time, per component (TFLOP/s). NaN where not applicable."""
    out = {}
    fr, bs, q = int(row.frames), int(row.batch), int(row.queries)
    if pd.notna(row.get("encoder__median_ms")):
        out["encoder"] = F.encoder(fr, bs)["flops"] / (row["encoder__median_ms"] / 1e3) / 1e12
    if row.system == "vljepa" and pd.notna(row.get("predictor__median_ms")):
        out["predictor"] = F.predictor(fr, bs, q)["flops"] / (row["predictor__median_ms"] / 1e3) / 1e12
    if row.system == "baseline" and pd.notna(row.get("llm_generate__median_ms")):
        out["llm_generate"] = F.baseline_generate(fr, bs, q)["flops"] / (row["llm_generate__median_ms"] / 1e3) / 1e12
    return out
