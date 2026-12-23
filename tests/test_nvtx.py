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


def test_annotate_submodules_noop_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    nvtx.enable(nvtx=True)
    m = torch.nn.Sequential(torch.nn.Linear(4, 4))
    assert nvtx.annotate_submodules(m, "x") == 0


class _Block(torch.nn.Module):
    """Mimics a transformer layer: submodules named like V-JEPA 2 / Llama ('attention', 'mlp')."""
    def __init__(self):
        super().__init__()
        self.attention = torch.nn.Linear(8, 8)
        self.mlp = torch.nn.Linear(8, 8)

    def forward(self, x):
        h = self.attention(x)
        assert torch.is_tensor(h)          # the Phase 9 bug: an int arrived here instead of a tensor
        return self.mlp(h)


def test_nvtx_hooks_do_not_change_inputs_or_outputs(monkeypatch):
    """Simulate a GPU: fake nvtx calls that RETURN AN INT (like the real ones). Hooks must not leak it."""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda label: calls.append(("push", label)) or len(calls))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: calls.append(("pop",)) or len(calls))
    nvtx.enable(nvtx=True)
    torch.manual_seed(0)
    model = torch.nn.Sequential(_Block(), _Block())
    x = torch.randn(3, 8)
    expected = model(x)                                   # before hooks
    assert nvtx.annotate_submodules(model, "encoder") == 4
    got = model(x)                                        # with hooks
    assert torch.equal(got, expected)
    assert calls[:2] == [("push", "encoder.attn"), ("pop",)] and len(calls) == 8
