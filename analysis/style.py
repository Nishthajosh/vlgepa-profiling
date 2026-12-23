"""Plot style: one palette for the whole study, PNG+PDF saving, standard footnote.

Colours come from the reference data-viz palette and were checked with its validator
(colour-blind separation, contrast), see LOG.md (Phase 10):
  * components (stacked bars) encoder/predictor/decoder: blue/orange/aqua   -> PASS (adjacent)
  * baseline stack encoder/generation: blue/magenta                         -> PASS
  * systems: VL-JEPA blue vs baseline red                                   -> PASS (all pairs)
  * VL-JEPA decode-rate ramp 0 / 0.35 / 1.0: one blue, light->dark          -> PASS (ordinal)
Aqua and magenta are < 3:1 against the white surface, so bars that use them carry direct value
labels. Decode-rate lines also differ by marker and line style (never colour alone).
"""
import os

import matplotlib  # source: PyPI "matplotlib", version 3.11.2
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # source: PyPI "matplotlib", version 3.11.2  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "figures")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

COMPONENT = {  # colour follows the entity in every figure
    "encoder": "#2a78d6",
    "predictor": "#eb6834",
    "decoder": "#1baf7a",
    "llm_generate": "#e87ba4",
}
COMPONENT_LABEL = {"encoder": "X-encoder (V-JEPA 2)", "predictor": "Predictor (8 Llama layers)",
                   "decoder": "Y-decoder stand-in", "llm_generate": "Baseline generation (Llama-3.2-1B)"}
SYSTEM = {"vljepa": "#2a78d6", "baseline": "#e34948"}
DECODE_RAMP = {0.0: "#86b6ef", 0.35: "#2a78d6", 1.0: "#184f95"}       # ordinal blue, light -> dark
DECODE_STYLE = {0.0: dict(marker="o", ls="-"), 0.35: dict(marker="s", ls="--"), 1.0: dict(marker="^", ls=":")}
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(   # blue <-> grey <-> red
    "div_br", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b52f2f"])


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.labelsize": 10, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10, "figure.dpi": 110,
    })


def footnote(fig, text: str):
    fig.text(0.01, 0.005, text, fontsize=7.5, color=MUTED, ha="left", va="bottom")


def save(fig, name: str) -> list[str]:
    """Save as results/figures/<name>.png and .pdf; returns the paths."""
    os.makedirs(FIG_DIR, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(FIG_DIR, f"{name}.{ext}")
        fig.savefig(p, bbox_inches="tight", dpi=200 if ext == "png" else None)
        paths.append(p)
    return paths
