"""Phase 10 analysis library tests (no GPU, no sweep CSV needed)."""
import pandas as pd  # source: PyPI "pandas", version 3.1.2
import pytest  # source: PyPI "pytest", version 9.2.0

from analysis import flops as F
from analysis.load import crossover_rate, load


def test_flops_reproduce_readme_table():
    """README §7.2 (8 frames): encoder 0.62 T lin + 0.10 T attn; predictor 1.01 + 0.07; total 1.80 T."""
    e, p = F.encoder(8, 1), F.predictor(8, 1, 1)
    assert e["lin_flops"] / 1e12 == pytest.approx(0.62, abs=0.01)
    assert e["attn_flops"] / 1e12 == pytest.approx(0.10, abs=0.01)
    assert p["lin_flops"] / 1e12 == pytest.approx(1.01, abs=0.01)
    assert p["attn_flops"] / 1e12 == pytest.approx(0.07, abs=0.01)
    assert (e["flops"] + p["flops"]) / 1e12 == pytest.approx(1.80, abs=0.02)
    assert F.encoder(64, 1)["attn_flops"] / 1e12 == pytest.approx(6.60, abs=0.02)   # attention-dominated


def test_layer_weights_match_measured_params():
    """Weights per layer x layers must match the MEASURED parameter counts (tests in Phases 3-5)."""
    assert F.LLAMA.weights * 8 / 1e6 == pytest.approx(486.5, abs=0.5)     # measured 486.6M (+ norms)
    assert F.VIT_L.weights * 24 / 1e6 == pytest.approx(302, abs=2)        # measured 303.9M (+ biases, norms, patch)
    assert (F.SMOL.weights * 32 + F.SMOL.d * F.SMOL_VOCAB) / 1e6 == pytest.approx(361.8, abs=1.5)


def test_decode_is_low_intensity_and_prefill_high():
    dec = F.decoder(1)
    assert dec["flops"] / dec["bytes"] < 5            # memory/overhead territory
    pre = F.baseline_generate(8, 1, 1)
    assert pre["prefill_flops"] / pre["prefill_bytes"] > F.RIDGE  # compute territory
    assert F.decoder(0)["flops"] == 0


@pytest.mark.parametrize("means,base,expect", [
    ({0.0: 30, 0.35: 90, 1.0: 195}, 126, ("interpolated", 0.35 + (126 - 90) / 105 * 0.65)),
    ({0.0: 30, 0.35: 60, 1.0: 100}, 126, ("always_faster", 1.0)),
    ({0.0: 200, 0.35: 260, 1.0: 300}, 126, ("never_faster", 0.0)),
])
def test_crossover(means, base, expect):
    rate, kind = crossover_rate(means, base)
    assert kind == expect[0] and rate == pytest.approx(expect[1])


def test_loader_on_synthetic_csv(tmp_path):
    rows = []
    for sysname, rate in [("vljepa", 0.0), ("vljepa", 1.0), ("baseline", None)]:
        rows.append(dict(system=sysname, frames=8, batch=2, queries=4, decode_rate=rate, status="ok", repeats=100,
                         end_to_end__median_ms=10.0, end_to_end__mean_ms=12.0, end_to_end__p95_ms=13.0,
                         end_to_end__max_ms=30.0, encoder__median_ms=5.0, peak_allocated_mb=1.0,
                         energy_j_per_call=8.0, gpu_name="X", torch="t"))
    rows.append({**rows[0], "status": "OOM", "end_to_end__median_ms": None})
    p = tmp_path / "s.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    df = load(str(p))
    assert df.ok.sum() == 3 and (~df.ok).sum() == 1
    ok = df[df.ok].iloc[0]
    assert ok.predictions == 8 and ok.ms_per_prediction == pytest.approx(1.5) and ok.j_per_prediction == 1.0
    assert bool(ok.outlier) is True        # max 30 > 2 x median 10
    assert ok.tokens_per_call == 8 * (1024 + F.QUERY_TOKENS)
