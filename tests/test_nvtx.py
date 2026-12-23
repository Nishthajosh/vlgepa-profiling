"""Phase 9 labels: off by default, visible to the PyTorch profiler when on, never change results."""
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from models.pipeline import VLJEPAPipeline
from profiling import nvtx
from profiling.timer import Timer


@pytest.fixture(autouse=True)
def _reset():
    before = nvtx.is_enabled()
    yield
    nvtx.enable(**before)


def test_off_by_default_is_noop():
    nvtx.enable(nvtx=False, record_function=False)
    with nvtx.region("x"):
        y = torch.ones(3) * 2
    assert y.sum() == 6


def test_record_function_label_visible_to_profiler():
    nvtx.enable(record_function=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        with nvtx.region("encoder"):
            torch.randn(64, 64) @ torch.randn(64, 64)
    assert "encoder" in {e.key for e in prof.key_averages()}


def test_pipeline_section_combines_timer_and_labels():
    """_section must still feed the Timer when labels are on (no models loaded)."""
    nvtx.enable(record_function=True)
    p = VLJEPAPipeline()
    t = Timer("cpu")
    p.timer = t

    def fn():
        with p._section("encoder"):
            torch.randn(32, 32) @ torch.randn(32, 32)

    r = t.measure(fn, warmup=0, repeats=3)
    assert r["encoder"].n == 3
    p.timer = None
    with p._section("predictor"):  # also works without a timer
        pass


def test_annotate_submodules_noop_without_cuda():
    nvtx.enable(nvtx=True)
    m = torch.nn.Sequential(torch.nn.Linear(4, 4))
    assert nvtx.annotate_submodules(m, "x") == (0 if not torch.cuda.is_available() else 0)
