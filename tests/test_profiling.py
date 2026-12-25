"""Phase 7 tests: the measurement harness on tiny dummy workloads (no big models)."""
import os
import subprocess
import sys
import time

import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from profiling.energy import EnergyMeter
from profiling.env_info import env_info
from profiling.memory import PeakMemory, module_bytes
from profiling.timer import Stats, Timer


def test_stats_math():
    s = Stats.from_samples([float(i) for i in range(1, 101)])  # 1..100
    assert s.n == 100 and s.median_ms == 50.5 and s.mean_ms == 50.5
    assert s.p99_ms == 99.0  # nearest rank: ceil(0.99*100) = 99th value
    assert s.min_ms == 1.0 and s.max_ms == 100.0


def test_timer_measures_sleep():
    t = Timer("cpu")
    r = t.measure(lambda: time.sleep(0.02), warmup=1, repeats=5)
    print(f"\nsleep(20ms) measured median: {r['end_to_end'].median_ms:.2f} ms")
    assert 18 <= r["end_to_end"].median_ms <= 60  # OS sleep can overshoot, never undershoot much


def test_warmup_is_excluded():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        time.sleep(0.1 if calls["n"] <= 2 else 0.005)  # first 2 calls are slow (= warm-up)

    r = Timer("cpu").measure(fn, warmup=2, repeats=5)
    assert calls["n"] == 7
    assert r["end_to_end"].n == 5
    assert r["end_to_end"].max_ms < 80  # the slow warm-up calls are not in the stats


def test_sections_and_selective_sections():
    t = Timer("cpu")
    model = torch.nn.Linear(256, 256)
    x = torch.randn(64, 256)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        with t.section("encoder"):
            model(x)
        if calls["n"] % 2 == 0:  # "decoder" runs only every second call
            with t.section("decoder"):
                time.sleep(0.01)

    r = t.measure(fn, warmup=0, repeats=10)
    assert r["encoder"].n == 10
    assert r["decoder_when_run"].n == 5
    assert r["decoder"].n == 10  # zero-padded -> mean = average cost per call
    assert r["decoder"].mean_ms == pytest.approx(r["decoder_when_run"].mean_ms / 2, rel=1e-6)
    assert r["end_to_end"].median_ms >= r["encoder"].median_ms


def test_sections_disabled_outside_measure():
    t = Timer("cpu")
    with t.section("x"):
        pass
    assert t._pending == []


def test_cpu_peak_memory_sees_allocation():
    """Run in a FRESH process: inside a long test session, memory freed by earlier tests stays in the
    process (allocator caching) and a new allocation can reuse it without RSS growing - the sampled CPU
    measurement would then under-report (seen: 41 MB instead of 256 MB). GPU runs use the exact CUDA allocator
    counters instead, so this only affects CPU (correctness-only) numbers."""
    code = (
        "import time, torch\n"
        "from profiling.memory import PeakMemory\n"
        "with PeakMemory('cpu', interval_s=0.001) as pm:\n"
        "    big = torch.ones(64 * 1024 * 1024, dtype=torch.float32)  # 256 MB\n"
        "    time.sleep(0.05)\n"
        "    del big\n"
        "print(pm.result['mem_kind'], pm.result['peak_increase_mb'])\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root, timeout=300)
    kind, inc = out.stdout.strip().split()[-2:]
    print(f"\nCPU peak increase (fresh process): {float(inc):.0f} MB")
    assert kind == "cpu_rss_sampled"
    assert float(inc) > 150


def test_module_bytes():
    assert module_bytes(torch.nn.Linear(10, 10)) == (100 + 10) * 4


def test_energy_unavailable_without_gpu():
    if torch.cuda.is_available():
        pytest.skip("GPU present; covered by test_energy_on_gpu")
    with EnergyMeter() as em:
        time.sleep(0.01)
    assert em.available is False
    assert em.result["energy_j"] is None  # never a fake zero
    print(f"\nenergy note: {em.result['energy_note']}")


def test_env_info_cpu():
    info = env_info("cpu")
    assert info["torch"] == torch.__version__
    assert info["measurement_validity"].startswith("correctness_only")


# ---------------- GPU-only (auto-skipped on the laptop) ----------------
@pytest.mark.gpu
def test_cuda_event_timer():
    t = Timer("cuda")
    a = torch.randn(2048, 2048, device="cuda")
    r = t.measure(lambda: a @ a, warmup=3, repeats=20)
    assert r["end_to_end"].median_ms > 0


@pytest.mark.gpu
def test_cuda_peak_memory():
    with PeakMemory("cuda") as pm:
        x = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        del x
    assert pm.result["peak_increase_mb"] >= 255


@pytest.mark.gpu
def test_energy_meter_watches_our_gpu():
    """The NVML handle must be the GPU PyTorch uses (UUID match), not 'NVML index 0'."""
    em = EnergyMeter(0)
    assert em.available
    torch_uuid = str(torch.cuda.get_device_properties(0).uuid)
    assert em.gpu_uuid.replace("GPU-", "") == torch_uuid.replace("GPU-", "")


@pytest.mark.gpu
def test_energy_on_gpu():
    a = torch.randn(4096, 4096, device="cuda")
    with EnergyMeter() as em:
        for _ in range(200):
            a @ a
        torch.cuda.synchronize()
    assert em.available and em.result["energy_j"] > 0


def test_sampler_records_cpu_utilisation_without_gpu():
    """A spinning thread uses ~1 core, a sleeping one ~0; keys exist even when no NVML GPU is available."""
    import time
    from profiling.energy import CpuUsage, GpuSampler

    def window(fn):
        with GpuSampler(0) as sampler:
            fn()
        return sampler.result

    def spin():
        end = time.thread_time() + 0.5               # 0.5 s of CPU time, however busy the machine is
        while time.thread_time() < end:
            pass

    busy, idle = window(spin), window(lambda: time.sleep(0.5))
    for r in (busy, idle):
        assert set(CpuUsage.KEYS) <= set(r) and "clk_mean_mhz" in r
        assert abs(r["cpu_util_frac"] * r["cpu_cores_available"] - r["cpu_cores_busy"]) < 1e-9
    assert idle["cpu_main_thread_frac"] < 0.2 < busy["cpu_main_thread_frac"] <= 1.1
    assert busy["cpu_cores_busy"] >= busy["cpu_main_thread_frac"] - 0.1
