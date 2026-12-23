"""Generate the Phase 10 notebooks from the cell sources below (readable/diffable as plain Python).

    python notebooks/build_notebooks.py                      # writes notebooks/0*.ipynb (no outputs)
    jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb   # runs them, stores outputs

All logic lives in analysis/ (tested); cells only select data and draw.
"""
import os

import nbformat  # source: PyPI "nbformat" (dependency of notebook 7.7.0), version 5.11.1

HERE = os.path.dirname(os.path.abspath(__file__))

SETUP = r'''
import os, sys
sys.path.insert(0, os.path.abspath(".."))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from analysis import style as S, flops as F
from analysis.load import load, split, vs_baseline_table, save_table, achieved_tflops
S.setup()
df = load()
ok = df[df.ok]
v, b = split(ok)
ENV = (f"{df.gpu_name.iloc[0]} · torch {df.torch.iloc[0]} · bf16 · eager · median of n runs "
       f"(n = {int(ok.repeats.min())}–{int(ok.repeats.max())}) · decoder = SmolLM2-360M stand-in")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
'''

NB = {}

NB["01_data_quality"] = [
    ("md", "# 01 · Data quality\nIs the sweep trustworthy? Status counts, repeats, run-to-run spread, outliers, "
           "co-located jobs. Source: `results/raw/sweep_cuda.csv`."),
    ("code", SETUP),
    ("code", r'''
counts = df.groupby(["system", "status"]).size().unstack(fill_value=0)
display(counts); save_table(counts.reset_index(), "data_quality_status")
print("repeats per ok config:", ok.repeats.describe()[["min", "50%", "max"]].to_dict())
'''),
    ("code", r'''
cv = (ok.end_to_end__std_ms / ok.end_to_end__median_ms * 100)
print("spread (std/median, %) by system:"); display(cv.groupby(ok.system).describe()[["50%", "max"]])
fig, ax = plt.subplots(figsize=(6.5, 3.2))
bins = np.logspace(-1.3, 2.3, 30)
for s in ("vljepa", "baseline"):
    ax.hist(cv[ok.system == s], bins=bins, color=S.SYSTEM[s], alpha=0.85, label=s.replace("vljepa", "VL-JEPA"),
            edgecolor=S.SURFACE, linewidth=1)
ax.set_xscale("log"); ax.set_xlabel("run-to-run spread: std / median (%)"); ax.set_ylabel("configurations")
ax.set_title("Measurement spread per configuration"); ax.legend()
S.footnote(fig, ENV); S.save(fig, "fig_dq_variability"); plt.show()
'''),
    ("code", r'''
cols = ["system", "frames", "batch", "queries", "decode_rate", "end_to_end__median_ms", "end_to_end__max_ms", "repeats"]
out = df[df.outlier][cols]; print(f"{len(out)} configurations with a single run > 2x their median (kept, flagged):")
display(out); save_table(out, "data_quality_outliers")
'''),
    ("code", r'''
co = df.groupby("colocated_jobs").timestamp.agg(["min", "max", "count"]).sort_values("min")
print("Other jobs sharing the node during the sweep:"); display(co); save_table(co.reset_index(), "data_quality_colocated")
'''),
]

NB["02_component_breakdown"] = [
    ("md", "# 02 · Where does time go? (Q1)\nStacked component medians. VL-JEPA shown at decode rate 1.0 "
           "(every prediction decoded: the worst case for VL-JEPA) and 0 (no decoding)."),
    ("code", SETUP),
    ("code", r'''
def stack(ax, x_labels, parts, title):
    """parts: list of (component, values). 2px surface gaps between segments, totals labelled."""
    bottom = np.zeros(len(x_labels)); xs = np.arange(len(x_labels))
    for comp, vals in parts:
        vals = np.nan_to_num(np.asarray(vals, float))
        ax.bar(xs, vals, bottom=bottom, color=S.COMPONENT[comp], width=0.62, edgecolor=S.SURFACE,
               linewidth=2, label=S.COMPONENT_LABEL[comp])
        bottom += vals
    for x, t in zip(xs, bottom):
        ax.text(x, t, f"{t:,.0f}", ha="center", va="bottom", fontsize=8, color=S.INK_2)
    ax.set_xticks(xs, x_labels); ax.set_title(title, fontsize=10)

def panel(sel_v, sel_b, key, xlabel, name, title):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    vr0, vr1 = sel_v[sel_v.decode_rate == 0.0].sort_values(key), sel_v[sel_v.decode_rate == 1.0].sort_values(key)
    sb = sel_b.sort_values(key)
    stack(axes[0], vr0[key].astype(int), [("encoder", vr0.encoder__median_ms), ("predictor", vr0.predictor__median_ms)],
          "VL-JEPA · no decoding")
    stack(axes[1], vr1[key].astype(int), [("encoder", vr1.encoder__median_ms), ("predictor", vr1.predictor__median_ms),
          ("decoder", vr1.decoder_when_run__median_ms)], "VL-JEPA · decode every prediction")
    stack(axes[2], sb[key].astype(int), [("encoder", sb.encoder__median_ms), ("llm_generate", sb.llm_generate__median_ms)],
          "Baseline · generate 16 tokens")
    axes[0].set_ylabel("median latency per call (ms)")
    for a in axes: a.set_xlabel(xlabel)
    h, l = [], []
    for a in axes:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle(title, y=1.1, fontsize=11)
    S.footnote(fig, ENV); fig.tight_layout(); S.save(fig, name); plt.show()

panel(v[(v.batch == 1) & (v.queries == 1)], b[(b.batch == 1) & (b.queries == 1)], "frames", "frames",
      "fig_breakdown_frames", "Component time vs frames (batch 1, 1 query)")
panel(v[(v.frames == 8) & (v.queries == 1)], b[(b.frames == 8) & (b.queries == 1)], "batch", "batch size",
      "fig_breakdown_batch", "Component time vs batch size (8 frames, 1 query)")
'''),
    ("code", r'''
share = v[v.decode_rate == 1.0].copy()
tot = share[["encoder__median_ms", "predictor__median_ms", "decoder_when_run__median_ms"]].sum(axis=1)
for c in ["encoder", "predictor", "decoder_when_run"]:
    share[f"{c}_share_%"] = 100 * share[f"{c}__median_ms"] / tot
cols = ["frames", "batch", "queries", "encoder_share_%", "predictor_share_%", "decoder_when_run_share_%"]
display(share[cols].round(1).head(12)); save_table(share[cols].round(2), "component_shares_vljepa_decode1")
'''),
]

NB["03_scaling"] = [
    ("md", "# 03 · Scaling (Q3)\nLatency vs frames, batch, queries; how well batching amortises; the decoder's flat "
           "cost; the bimodal latency at fractional decode rates."),
    ("code", SETUP),
    ("code", r'''
def lines(ax, sel_v, sel_b, key, ycol="end_to_end__median_ms", band=True):
    for r in (0.0, 1.0):
        g = sel_v[sel_v.decode_rate == r].sort_values(key)
        ax.plot(g[key], g[ycol], color=S.DECODE_RAMP[r], **S.DECODE_STYLE[r], label=f"VL-JEPA · decode rate {r:g}")
        if band: ax.fill_between(g[key], g[ycol], g.end_to_end__p95_ms, color=S.DECODE_RAMP[r], alpha=0.15, lw=0)
    g = sel_b.sort_values(key)
    ax.plot(g[key], g[ycol], color=S.SYSTEM["baseline"], marker="D", label="Baseline · 16 tokens")
    if band: ax.fill_between(g[key], g[ycol], g.end_to_end__p95_ms, color=S.SYSTEM["baseline"], alpha=0.15, lw=0)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(sorted(sel_b[key].unique()), sorted(sel_b[key].unique()))

for key, fix, name, xl in [("frames", dict(batch=1, queries=1), "fig_scaling_frames", "frames"),
                           ("queries", dict(frames=8, batch=1), "fig_scaling_queries", "queries per video")]:
    q = " & ".join(f"{k} == {val}" for k, val in fix.items())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    lines(ax, v.query(q), b.query(q), key)
    ax.set_xlabel(xl); ax.set_ylabel("latency per call (ms, log) · line = median, band = to P95")
    ax.set_title(f"Latency vs {xl} (" + ", ".join(f"{k} {val}" for k, val in fix.items()) + ")"); ax.legend()
    S.footnote(fig, ENV); S.save(fig, name); plt.show()
'''),
    ("code", r'''
fig, ax = plt.subplots(figsize=(6.5, 4))
sv, sb = v[(v.frames == 8) & (v.queries == 1)], b[(b.frames == 8) & (b.queries == 1)]
for r in (0.0, 1.0):
    g = sv[sv.decode_rate == r].sort_values("batch")
    ax.plot(g.batch, g.ms_per_prediction, color=S.DECODE_RAMP[r], **S.DECODE_STYLE[r], label=f"VL-JEPA · decode rate {r:g}")
g = sb.sort_values("batch"); ax.plot(g.batch, g.ms_per_prediction, color=S.SYSTEM["baseline"], marker="D", label="Baseline · 16 tokens")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32], [1, 2, 4, 8, 16, 32])
ax.set_xlabel("batch size (videos per call)"); ax.set_ylabel("time per video (ms, log) · mean latency / batch")
ax.set_title("Batching amortisation (8 frames, 1 query)"); ax.legend()
S.footnote(fig, ENV); S.save(fig, "fig_scaling_batch"); plt.show()
'''),
    ("code", r'''
d = v[v.decode_rate == 1.0].copy(); d["n_decoded"] = d.predictions
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(d.n_decoded, d.decoder_when_run__median_ms, color=S.COMPONENT["decoder"], s=36, label="VL-JEPA decoder (1 batched call)",
           edgecolor=S.SURFACE, linewidth=1, zorder=3)
ax.scatter(b.predictions, b.llm_generate__median_ms, color=S.SYSTEM["baseline"], marker="D", s=30,
           label="Baseline generation (incl. prefill)", edgecolor=S.SURFACE, linewidth=1, zorder=3)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlabel("sequences producing 16 tokens in one call"); ax.set_ylabel("median time (ms, log)")
lo, hi = d.decoder_when_run__median_ms.min(), d.decoder_when_run__median_ms.max()
ax.annotate(f"decoder: {lo:.0f}–{hi:.0f} ms for 1 → {int(d.n_decoded.max())} sequences", xy=(0.02, 0.93),
            xycoords="axes fraction", fontsize=8.5, color=S.INK_2)
ax.set_title("Decoding cost vs number of sequences decoded together"); ax.legend(loc="lower right")
S.footnote(fig, ENV); S.save(fig, "fig_decode_flat"); plt.show()
print(f"decoder median range: {lo:.1f}–{hi:.1f} ms over n = 1…{int(d.n_decoded.max())}")
'''),
    ("code", r'''
g = v[(v.frames == 8) & (v.batch == 1) & (v.decode_rate == 0.35)].sort_values("queries")
x = np.arange(len(g)); w = 0.26
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for i, (col, lab, c) in enumerate([("end_to_end__median_ms", "median", S.DECODE_RAMP[0.0]),
                                   ("end_to_end__mean_ms", "mean", S.DECODE_RAMP[0.35]),
                                   ("end_to_end__p95_ms", "P95", S.DECODE_RAMP[1.0])]):
    bars = ax.bar(x + (i - 1) * w, g[col], w, color=c, label=lab, edgecolor=S.SURFACE, linewidth=2)
    ax.bar_label(bars, fmt="%.0f", fontsize=7.5, color=S.INK_2)
ax.set_xticks(x, g.queries.astype(int)); ax.set_xlabel("predictions per call (8 frames, batch 1, queries = 1…8)")
ax.set_ylabel("latency per call (ms)"); ax.set_title("Decode rate 0.35: the median hides the decode cost"); ax.legend()
S.footnote(fig, ENV); S.save(fig, "fig_decode_bimodal"); plt.show()
'''),
]

NB["04_vljepa_vs_baseline"] = [
    ("md", "# 04 · VL-JEPA vs matched baseline (Q2)\nMean latency (bimodal at fractional decode rates), energy per "
           "prediction, crossover decode rate (interpolated between measured rates 0, 0.35, 1.0)."),
    ("code", SETUP),
    ("code", r'''
t = vs_baseline_table(df); p = save_table(t, "vs_baseline"); print(p, len(t), "configurations")
display(t[["frames", "batch", "queries", "baseline_mean_ms", "vljepa_mean_ms_r0.0", "vljepa_mean_ms_r1.0",
           "speedup_r0", "speedup_r1", "energy_ratio_r0", "crossover_decode_rate", "crossover_kind"]].head(12).round(2))
print(t.crossover_kind.value_counts())
'''),
    ("code", r'''
def vs_fig(ycol, ylabel, name, title):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sv, sb = v[(v.frames == 8) & (v.queries == 1)], b[(b.frames == 8) & (b.queries == 1)]
    for r in (0.0, 0.35, 1.0):
        g = sv[sv.decode_rate == r].sort_values("batch")
        ax.plot(g.batch, g[ycol], color=S.DECODE_RAMP[r], **S.DECODE_STYLE[r], label=f"VL-JEPA · decode rate {r:g}")
    g = sb.sort_values("batch"); ax.plot(g.batch, g[ycol], color=S.SYSTEM["baseline"], marker="D", label="Baseline · 16 tokens")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32], [1, 2, 4, 8, 16, 32])
    ax.set_xlabel("batch size (8 frames, 1 query)"); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend()
    S.footnote(fig, ENV.replace("median", "mean")); S.save(fig, name); plt.show()

vs_fig("ms_per_prediction", "mean time per prediction (ms, log)", "fig_vs_latency", "Latency per prediction")
vs_fig("j_per_prediction", "GPU energy per prediction (J, log)", "fig_vs_energy", "Energy per prediction (NVML)")
'''),
    ("code", r'''
def heat(value_col, name, title, cmap, norm, fmt, cbar_label):
    qs = sorted(t.queries.unique())
    fig, axes = plt.subplots(1, len(qs), figsize=(3.2 * len(qs), 3.4), sharey=True)
    for ax, q in zip(axes, qs):
        g = t[t.queries == q].pivot(index="frames", columns="batch", values=value_col)
        im = ax.imshow(g.values, cmap=cmap, norm=norm, aspect="auto", origin="lower")
        kinds = t[t.queries == q].pivot(index="frames", columns="batch", values="crossover_kind")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                val = g.values[i, j]
                if np.isnan(val): ax.text(j, i, "OOM", ha="center", va="center", fontsize=7, color=S.MUTED); continue
                txt = fmt(val, kinds.values[i, j])
                rgba = im.cmap(im.norm(val)); lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.5, color="#ffffff" if lum < 0.55 else S.INK)
        ax.set_xticks(range(g.shape[1]), g.columns); ax.set_yticks(range(g.shape[0]), g.index)
        ax.set_title(f"{q} quer{'y' if q == 1 else 'ies'}", fontsize=10); ax.set_xlabel("batch"); ax.grid(False)
    axes[0].set_ylabel("frames")
    fig.colorbar(im, ax=axes, shrink=0.85, label=cbar_label); fig.suptitle(title, y=1.02)
    S.footnote(fig, ENV.replace("median", "mean")); S.save(fig, name); plt.show()

import matplotlib.colors as mcolors
heat("crossover_decode_rate", "fig_crossover_heatmap",
     "Decode rate at which VL-JEPA = baseline latency (higher = VL-JEPA tolerates more decoding)",
     S.SEQ_CMAP, mcolors.Normalize(0, 1),
     lambda val, k: "≥1" if k == "always_faster" else ("0" if k == "never_faster" else f"{val:.2f}"),
     "crossover decode rate (interpolated)")
heat("speedup_r0", "fig_speedup_heatmap", "Speed-up of VL-JEPA without decoding (baseline mean / VL-JEPA mean)",
     S.DIV_CMAP.reversed(), mcolors.TwoSlopeNorm(vcenter=1.0, vmin=0.5, vmax=max(2.0, t.speedup_r0.max())),
     lambda val, k: f"{val:.1f}×", "speed-up (>1: VL-JEPA faster)")
'''),
]

NB["05_flops_efficiency"] = [
    ("md", "# 05 · Compute efficiency (analytical FLOPs / measured time)\nAchieved TFLOP/s per component and an "
           "**analytical** roofline (FLOPs and bytes from layer shapes, `analysis/flops.py`). L40S roofs are datasheet "
           "values. Profiler-measured points are added in Phase 10B."),
    ("code", SETUP),
    ("code", r'''
rows = []
for _, r in pd.concat([v[v.decode_rate == 0.0], b]).iterrows():
    for comp, tf in achieved_tflops(r).items():
        rows.append({"system": r.system, "component": comp, "frames": r.frames, "batch": r.batch, "queries": r.queries,
                     "tokens_per_call": r.tokens_per_call, "achieved_tflops": tf})
for _, r in v[v.decode_rate == 1.0].iterrows():
    dflop = F.decoder(r.predictions)["flops"]
    rows.append({"system": "vljepa", "component": "decoder", "frames": r.frames, "batch": r.batch, "queries": r.queries,
                 "tokens_per_call": r.predictions * 16, "achieved_tflops": dflop / (r.decoder_when_run__median_ms / 1e3) / 1e12})
eff = pd.DataFrame(rows); save_table(eff, "achieved_tflops")
display(eff.groupby("component").achieved_tflops.describe()[["min", "50%", "max"]].round(1))
'''),
    ("code", r'''
fig, ax = plt.subplots(figsize=(7, 4.2))
for comp, mk in [("encoder", "o"), ("predictor", "s"), ("llm_generate", "D"), ("decoder", "^")]:
    g = eff[eff.component == comp]
    ax.scatter(g.tokens_per_call, g.achieved_tflops, color=S.COMPONENT[comp], marker=mk, s=28, label=S.COMPONENT_LABEL[comp],
               edgecolor=S.SURFACE, linewidth=0.8, zorder=3)
ax.axhline(F.L40S_PEAK_BF16 / 1e12, color=S.MUTED, ls="--", lw=1)
ax.text(20, F.L40S_PEAK_BF16 / 1e12 * 1.06, "L40S dense bf16 peak ≈ 362 TFLOP/s (datasheet)",
        fontsize=8, color=S.MUTED)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("tokens processed per call (log)")
ax.set_ylabel("achieved TFLOP/s (analytical FLOPs / measured median)"); ax.set_title("How much of the GPU each component uses")
ax.legend(loc="lower right", fontsize=8)
S.footnote(fig, ENV); S.save(fig, "fig_achieved_tflops"); plt.show()
'''),
    ("code", r'''
pts = []
def add(label, comp, fl, by, ms):
    pts.append(dict(label=label, component=comp, ai=fl / by, tflops=fl / (ms / 1e3) / 1e12))
for fr, bs in [(8, 1), (64, 1), (8, 32)]:
    r = v[(v.frames == fr) & (v.batch == bs) & (v.queries == 1) & (v.decode_rate == 0.0)]
    if r.empty: continue
    r = r.iloc[0]; e, p = F.encoder(fr, bs), F.predictor(fr, bs, 1)
    add(f"enc {fr}f b{bs}", "encoder", e["flops"], e["bytes"], r.encoder__median_ms)
    add(f"pred {fr}f b{bs}", "predictor", p["flops"], p["bytes"], r.predictor__median_ms)
for n in (1, 32):
    r = v[(v.decode_rate == 1.0) & (v.predictions == n) & (v.frames == 8)]
    if r.empty: continue
    d = F.decoder(n); add(f"dec n={n}", "decoder", d["flops"], d["bytes"], r.iloc[0].decoder_when_run__median_ms)
for fr, bs in [(8, 1), (8, 32)]:
    r = b[(b.frames == fr) & (b.batch == bs) & (b.queries == 1)]
    if r.empty: continue
    g = F.baseline_generate(fr, bs, 1); add(f"gen {fr}f b{bs}", "llm_generate", g["flops"], g["bytes"], r.iloc[0].llm_generate__median_ms)
pts = pd.DataFrame(pts); save_table(pts, "roofline_analytical_points"); display(pts.round(2))

fig, ax = plt.subplots(figsize=(7, 4.6))
x = np.logspace(-1, 4.5, 200)
ax.plot(x, np.minimum(F.L40S_PEAK_BF16, x * F.L40S_BW) / 1e12, color=S.MUTED, lw=1.5)
ax.text(1.2, 1.2 * F.L40S_BW / 1e12, "memory roof 864 GB/s", fontsize=8, color=S.MUTED, rotation=33)
ax.text(2e3, F.L40S_PEAK_BF16 / 1e12 * 1.1, "compute roof 362 TFLOP/s", fontsize=8, color=S.MUTED)
for comp, mk in [("encoder", "o"), ("predictor", "s"), ("decoder", "^"), ("llm_generate", "D")]:
    g = pts[pts.component == comp]
    ax.scatter(g.ai, g.tflops, color=S.COMPONENT[comp], marker=mk, s=46, label=S.COMPONENT_LABEL[comp], zorder=3,
               edgecolor=S.SURFACE, linewidth=1)
    for _, r in g.iterrows():
        ax.annotate(r.label, (r.ai, r.tflops), textcoords="offset points", xytext=(5, -10), fontsize=7.5, color=S.INK_2)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("arithmetic intensity (FLOP/byte, analytical)")
ax.set_ylabel("achieved TFLOP/s"); ax.set_title("Analytical roofline · L40S (datasheet roofs)"); ax.legend(fontsize=8, loc="lower right")
S.footnote(fig, ENV + " · intensity & FLOPs analytical (analysis/flops.py)"); S.save(fig, "fig_roofline_analytical"); plt.show()
'''),
]

NB["06_memory_power"] = [
    ("md", "# 06 · Memory, OOM boundary, power and clocks"),
    ("code", SETUP),
    ("code", r'''
fig, ax = plt.subplots(figsize=(6.5, 4))
for s, mk in [("vljepa", "o"), ("baseline", "D")]:
    g = ok[(ok.system == s) & ((ok.decode_rate == 0.0) | ok.decode_rate.isna())]
    ax.scatter(g.tokens_per_call, g.peak_increase_mb / 1024, color=S.SYSTEM[s], marker=mk, s=26,
               label={"vljepa": "VL-JEPA (no decoding)", "baseline": "Baseline"}[s], edgecolor=S.SURFACE, linewidth=0.8)
oom_tok = df[~df.ok].tokens_per_call.min()
ax.axvline(oom_tok, color=S.MUTED, ls="--", lw=1); ax.text(oom_tok * 1.05, 0.3, f"first OOM at {oom_tok:,} tokens/call",
                                                        fontsize=8, color=S.MUTED, rotation=90, va="bottom")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("tokens per call (log)")
ax.set_ylabel("peak extra GPU memory during the call (GiB, log)"); ax.set_title("Activation memory vs work per call"); ax.legend()
S.footnote(fig, ENV); S.save(fig, "fig_memory"); plt.show()
'''),
    ("code", r'''
grid = df[(df.system == "baseline") | (df.decode_rate == 0.0)]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, s in zip(axes, ["vljepa", "baseline"]):
    g = grid[grid.system == s].copy(); g["x"] = g.predictions; g["y"] = g.frames
    ok_ = g[g.ok]; bad = g[~g.ok]
    ax.scatter(ok_.x, ok_.y, s=40, color=S.SYSTEM[s], label="ran", edgecolor=S.SURFACE, linewidth=1)
    ax.scatter(bad.x, bad.y, s=60, marker="x", color="#d03b3b", label="out of memory")
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64, 256], [1, 4, 16, 64, 256]); ax.set_yticks([8, 16, 32, 64], [8, 16, 32, 64])
    ax.set_title({"vljepa": "VL-JEPA", "baseline": "Baseline"}[s]); ax.set_xlabel("predictions per call (batch × queries)")
axes[0].set_ylabel("frames"); axes[1].legend(loc="lower left", fontsize=8)
fig.suptitle("Out-of-memory boundary (48 GB L40S)", y=1.03)
S.footnote(fig, ENV); S.save(fig, "fig_oom_grid"); plt.show()
same = set(map(tuple, df[(~df.ok) & (df.system == "vljepa")][["frames", "batch", "queries"]].values)) == \
       set(map(tuple, df[(~df.ok) & (df.system == "baseline")][["frames", "batch", "queries"]].values))
print("identical OOM shapes for both systems:", same)
'''),
    ("code", r'''
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for s, mk in [("vljepa", "o"), ("baseline", "D")]:
    g = ok[ok.system == s]
    axes[0].scatter(g.tokens_per_call, g.avg_power_w, color=S.SYSTEM[s], marker=mk, s=22, alpha=0.85,
                    label={"vljepa": "VL-JEPA", "baseline": "Baseline"}[s], edgecolor=S.SURFACE, linewidth=0.6)
    axes[1].scatter(g.tokens_per_call, g.sm_clock_mhz_after, color=S.SYSTEM[s], marker=mk, s=22, alpha=0.85,
                    edgecolor=S.SURFACE, linewidth=0.6)
axes[0].axhline(350, color=S.MUTED, ls="--", lw=1); axes[0].text(1.1e3, 352, "power limit 350 W", fontsize=8, color=S.MUTED)
axes[1].axhline(2520, color=S.MUTED, ls="--", lw=1); axes[1].text(1.1e3, 2540, "max SM clock 2520 MHz", fontsize=8, color=S.MUTED)
for a, yl in zip(axes, ["average GPU power during measurement (W)", "SM clock at end of config (MHz)"]):
    a.set_xscale("log"); a.set_xlabel("tokens per call (log)"); a.set_ylabel(yl)
axes[0].legend(); fig.suptitle("Power cap and clock throttling at large work sizes", y=1.02)
S.footnote(fig, ENV); fig.tight_layout(); S.save(fig, "fig_power_clock"); plt.show()
'''),
]


def build():
    for name, cells in NB.items():
        nb = nbformat.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells = [nbformat.v4.new_markdown_cell(src.strip()) if kind == "md" else
                    nbformat.v4.new_code_cell(src.strip()) for kind, src in cells]
        path = os.path.join(HERE, f"{name}.ipynb")
        nbformat.write(nb, path)
        print("wrote", path)


if __name__ == "__main__":
    build()
