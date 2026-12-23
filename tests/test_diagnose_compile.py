"""Phase 12.5: diagnose_compile strategies call the right things in the right order (models mocked, no GPU)."""
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from scripts import diagnose_compile as dc

TARGETS = [("baseline", 8, 1, 1, None), ("baseline", 8, 32, 1, None), ("vljepa", 8, 1, 1, 1.0)]


def fake_run(strategy, fillers=(2, 3)):
    log = []
    build = lambda system, dtype, device, gen_mode: log.append(("build", system, gen_mode)) or object()
    def profile(cfg, model, device, warmup, repeats):
        log.append(("profile", cfg["system"], cfg["batch"], cfg["queries"], warmup))
        return dict(cfg, status="ok", end_to_end__median_ms=1.0, first_call_ms=1.0)
    reset = lambda: log.append(("reset",))
    rows = dc.run(strategy, TARGETS, fillers, "cpu", torch.bfloat16, 3, 2, dc.LimitHits(), build, profile, reset)
    return rows, log


def test_fresh_resets_and_rebuilds_before_every_config():
    rows, log = fake_run("fresh")
    assert len(rows) == 3
    for i, entry in enumerate(log):
        if entry[0] == "profile":
            assert log[i - 1][0] == "build" and log[i - 2] == ("reset",)   # reset -> new model -> measure
    assert sum(e[0] == "build" for e in log) == 3
    assert not any(e[0] == "profile" and e[4] == 1 for e in log)            # no fillers


@pytest.mark.parametrize("strategy", ["shared", "shared_limit64"])
def test_shared_builds_once_per_system_and_runs_fillers_first(strategy):
    rows, log = fake_run(strategy)
    assert [e for e in log if e[0] == "build"] == [("build", "baseline", "compiled"), ("build", "vljepa", "compiled")]
    first_target = next(i for i, e in enumerate(log) if e[0] == "profile" and e[4] == 3)
    fillers = [e for e in log[:first_target] if e[0] == "profile"]
    assert [(e[2], e[3]) for e in fillers] == [(1, 2), (1, 3)]
    expected = "64" if strategy == "shared_limit64" else "8"
    assert all(r["recompile_limit_setting"].endswith("=" + expected) for r in rows)


def test_eager_reference_uses_eager_generation():
    rows, log = fake_run("eager_ref")
    assert {e[2] for e in log if e[0] == "build"} == {"eager"}
    assert all(r["gen_mode"] == "eager" for r in rows)
    dc.set_recompile_limit(8)                                                # leave global config as default


def test_limit_hits_counts_only_limit_messages():
    import logging
    h = dc.LimitHits()
    lg = logging.getLogger("torch._dynamo.test_diag")
    lg.addHandler(h); lg.setLevel(logging.DEBUG)
    lg.warning("torch._dynamo hit config.recompile_limit (8)")
    lg.warning("something else")
    lg.removeHandler(h)
    assert h.n == 1
