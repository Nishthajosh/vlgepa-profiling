"""Phase 8 (GPU) runner logic: adaptive repeats, P95, sweep ordering, one config end-to-end on a dummy model."""
import time

import pytest  # source: PyPI "pytest", version 9.2.0
import yaml  # source: PyPI "pyyaml", version 6.0.5

from profiling.run_config import choose_repeats, profile_config
from profiling.timer import Stats
from scripts.run_experiment import expand


def test_choose_repeats():
    policy = {"min": 20, "max": 100, "budget_s": 60}
    assert choose_repeats(7, [999.0]) == 7                    # fixed int wins
    assert choose_repeats(policy, [30.0]) == 100              # 30 ms/call -> 2000 fit -> clamp to max
    assert choose_repeats(policy, [1000.0]) == 60             # 1 s/call -> 60
    assert choose_repeats(policy, [40000.0]) == 20            # 40 s/call -> 2 fit -> clamp to min
    assert choose_repeats(policy, [5000.0, 1000.0]) == 60     # uses the LAST warm-up run


def test_p95():
    s = Stats.from_samples([float(i) for i in range(1, 21)])  # n = 20
    assert s.p95_ms == 19.0 and s.p99_ms == 20.0              # n<100: P99 == max


def test_sweep_expansion_and_order():
    with open("configs/experiments.yaml") as f:
        cfg = yaml.safe_load(f)
    rows, warmup, repeats = expand(cfg, pilot=False, systems=None)
    assert len(rows) == 4 * 6 * 4 * 3 + 4 * 6 * 4            # 288 VL-JEPA + 96 baseline
    assert warmup == 5 and repeats == {"min": 20, "max": 100, "budget_s": 60}
    assert [r["system"] for r in rows[:288]] == ["vljepa"] * 288
    cost = [r["frames"] * r["batch"] * r["queries"] for r in rows[:288]]
    assert cost == sorted(cost)                               # cheap first
    assert all(r["decode_rate"] is None and r["task"] == "generate" for r in rows[288:])


class _DummyBaseline:
    """Stands in for GenerativeBaseline: ~10 ms per call, reports one timed section."""
    timer = None

    def __call__(self, video, queries, max_new_tokens=16):
        with self.timer.section("llm_generate"):
            time.sleep(0.01)


def test_profile_config_adaptive_on_dummy():
    cfg = {"system": "baseline", "frames": 2, "batch": 1, "queries": 1, "max_new_tokens": 4}
    row = profile_config(cfg, _DummyBaseline(), "cpu", warmup=2, repeats={"min": 3, "max": 50, "budget_s": 0.2})
    assert row["status"] == "ok"
    assert 3 <= row["repeats"] <= 25                          # ~0.2 s / ~10 ms per call
    assert row["end_to_end__n"] == row["repeats"] == row["llm_generate__n"]
    assert row["warmup_last_ms"] > 0
    assert "sm_clock_mhz_before" in row and "end_to_end__p95_ms" in row
    print(f"\nadaptive repeats chosen: {row['repeats']} (last warm-up {row['warmup_last_ms']:.1f} ms)")


def test_reset_generation_state_per_mode():
    """Phase 12.5c: caches cleared (and compiler reset) only in static/compiled generation modes."""
    from scripts.run_experiment import reset_generation_state

    class Runner:
        def __init__(self):
            self.caches = {(1, 10): "cache"}

    class Decoder:
        def __init__(self):
            self._gen = Runner()

    class Pipe:                      # VL-JEPA-like: decoder built lazily
        def __init__(self, with_decoder):
            self._decoder = Decoder() if with_decoder else None

    class Base:                      # baseline-like
        def __init__(self):
            self._gen = Runner()

    calls = []
    reset = lambda: calls.append("reset")
    b = Base()
    assert reset_generation_state(b, "eager", reset) is False and b._gen.caches and calls == []
    assert reset_generation_state(b, "static", reset) is True and b._gen.caches == {} and calls == []
    p = Pipe(True)
    assert reset_generation_state(p, "compiled", reset) is True and p._decoder._gen.caches == {} and calls == ["reset"]
    assert reset_generation_state(Pipe(False), "compiled", reset) is True and calls == ["reset", "reset"]
