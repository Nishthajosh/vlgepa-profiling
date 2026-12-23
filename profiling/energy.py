"""GPU energy via NVML (NVIDIA Management Library, Python bindings: PyPI "nvidia-ml-py").

Method 1 (preferred): nvmlDeviceGetTotalEnergyConsumption -> a counter of millijoules used by
    the GPU since the driver loaded (Volta and newer). Energy = counter(end) - counter(start).
Method 2 (fallback): a background thread reads nvmlDeviceGetPowerUsage (milliwatts) every
    `interval_s` and integrates power over time (trapezoid rule).

Both counters update only every few tens of milliseconds, so measure over a LONG window
(e.g. all 100 repetitions together) and divide by the number of repetitions; never trust the
energy of a single short call.

Without an NVIDIA GPU (this laptop) the meter reports available=False and all values None -
it never invents zeros.
"""
import threading
import time

try:
    import pynvml  # source: PyPI "nvidia-ml-py" (NVIDIA official, provides `pynvml`), version 13.620.70
except ImportError:  # pragma: no cover
    pynvml = None

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu (cluster: 2.14.1+cu126)


def _dec(x):
    return x.decode() if isinstance(x, bytes) else x


def nvml_handle_for_torch_device(device_index: int = 0):
    """NVML handle of the GPU that PyTorch calls cuda:<device_index>.

    Why not nvmlDeviceGetHandleByIndex(device_index)? Under SLURM, CUDA_VISIBLE_DEVICES renumbers
    the GPUs for PyTorch (our GPU is always cuda:0), but NVML may still number ALL GPUs of the node.
    NVML index 0 could then be ANOTHER USER'S GPU. The GPU UUID is the same in both libraries, so
    we match on it.
    """
    pynvml.nvmlInit()
    if torch.cuda.is_available():
        uuid = str(torch.cuda.get_device_properties(device_index).uuid)
        uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
        return pynvml.nvmlDeviceGetHandleByUUID(uuid)
    return pynvml.nvmlDeviceGetHandleByIndex(device_index)


class EnergyMeter:
    def __init__(self, device_index: int = 0, interval_s: float = 0.01, force_method: str | None = None):
        self.device_index, self.interval_s = device_index, interval_s
        self.available, self.method, self.reason = False, None, ""
        self.result: dict = {}
        if pynvml is None:
            self.reason = "pynvml not installed"
            return
        try:
            self.handle = nvml_handle_for_torch_device(device_index)
            self.gpu_uuid = _dec(pynvml.nvmlDeviceGetUUID(self.handle))
        except Exception as e:  # no NVIDIA driver / GPU
            self.reason = f"NVML unavailable: {type(e).__name__}: {e}"
            return
        self.available = True
        if force_method:
            self.method = force_method
        else:
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
                self.method = "total_energy_counter"
            except Exception:
                self.method = "power_sampling"

    def gpu_state(self) -> dict:
        """Snapshot of our GPU: SM clock (MHz), temperature (C), power (W), utilisation (%). None if unavailable.

        Logged before/after every configuration to detect clock ramp-up, thermal throttling or interference.
        """
        keys = ("sm_clock_mhz", "gpu_temp_c", "gpu_power_w", "gpu_util_pct")
        if not self.available:
            return dict.fromkeys(keys)
        try:
            return {
                "sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM),
                "gpu_temp_c": pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU),
                "gpu_power_w": pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0,
                "gpu_util_pct": pynvml.nvmlDeviceGetUtilizationRates(self.handle).gpu,
            }
        except Exception:
            return dict.fromkeys(keys)

    # ---- context manager ----------------------------------------------------------
    def __enter__(self):
        self._t0 = time.perf_counter()
        if not self.available:
            return self
        if self.method == "total_energy_counter":
            self._e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)  # mJ
        else:
            self._samples: list[tuple[float, float]] = []
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        while not self._stop.is_set():
            self._samples.append((time.perf_counter(), pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0))
            self._stop.wait(self.interval_s)

    def __exit__(self, *exc):
        dt = time.perf_counter() - self._t0
        if not self.available:
            self.result = {"energy_method": None, "energy_j": None, "avg_power_w": None,
                           "energy_window_s": dt, "energy_note": self.reason}
            return False
        if self.method == "total_energy_counter":
            joules = (pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) - self._e0) / 1000.0
        else:
            self._stop.set()
            self._thread.join()
            s = self._samples
            joules = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(s, s[1:]))
        self.result = {"energy_method": self.method, "energy_j": joules,
                       "avg_power_w": joules / dt if dt > 0 else None, "energy_window_s": dt, "energy_note": "",
                       "energy_gpu_uuid": self.gpu_uuid}
        return False


class GpuSampler:
    """Background sampling (default every 50 ms) of SM clock, power, temperature and the GPU's own clock-event
    ("throttle") reasons during the measured window (Phase 12 protocol v2).

    Result keys: clk_min/mean/max_mhz, power_mean_w, temp_max_c, n_samples, and the fraction of samples in which
    the GPU reported: power cap (SW power cap), thermal slowdown (SW/HW thermal), HW slowdown/power brake, or
    user-locked clocks (applications/user-defined clocks = what `nvidia-smi -lgc` sets). None when no NVML GPU.
    """

    def __init__(self, device_index: int = 0, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.result: dict = {}
        self.available = False
        if pynvml is None:
            return
        try:
            self.handle = nvml_handle_for_torch_device(device_index)
            self.available = True
        except Exception:
            pass
        self._reasons = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or \
            getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)

    def _flags(self):
        try:
            r = self._reasons(self.handle)
        except Exception:
            return None
        g = lambda name: getattr(pynvml, f"nvmlClocksEventReason{name}", getattr(pynvml, f"nvmlClocksThrottleReason{name}", 0))
        return {"power_cap": bool(r & g("SwPowerCap")),
                "thermal": bool(r & (g("SwThermalSlowdown") | g("HwThermalSlowdown"))),
                "hw_slowdown": bool(r & (g("HwSlowdown") | g("HwPowerBrakeSlowdown"))),
                "clocks_locked": bool(r & (g("ApplicationsClocksSetting") | g("UserDefinedClocks")))}

    def _loop(self):
        while not self._stop.is_set():
            try:
                self._samples.append((pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM),
                                      pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0,
                                      pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU),
                                      self._flags()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        if self.available:
            self._samples = []
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        keys = ("clk_min_mhz", "clk_mean_mhz", "clk_max_mhz", "power_mean_w", "temp_max_c", "n_samples",
                "frac_power_cap", "frac_thermal", "frac_hw_slowdown", "frac_clocks_locked")
        if not self.available:
            self.result = dict.fromkeys(keys)
            return False
        self._stop.set()
        self._thread.join()
        s = self._samples
        if not s:
            self.result = dict.fromkeys(keys)
            return False
        clk, pw, tmp, fl = zip(*s)
        fl = [f for f in fl if f is not None]
        frac = lambda k: (sum(f[k] for f in fl) / len(fl)) if fl else None
        self.result = {"clk_min_mhz": min(clk), "clk_mean_mhz": sum(clk) / len(clk), "clk_max_mhz": max(clk),
                       "power_mean_w": sum(pw) / len(pw), "temp_max_c": max(tmp), "n_samples": len(s),
                       "frac_power_cap": frac("power_cap"), "frac_thermal": frac("thermal"),
                       "frac_hw_slowdown": frac("hw_slowdown"), "frac_clocks_locked": frac("clocks_locked")}
        return False


def gpu_info(device_index: int = 0) -> dict:
    """GPU name, driver version and UUID (of the GPU PyTorch uses) via NVML; None values when unavailable."""
    empty = {"gpu_name": None, "driver_version": None, "gpu_uuid": None}
    if pynvml is None:
        return empty
    try:
        h = nvml_handle_for_torch_device(device_index)
        return {"gpu_name": _dec(pynvml.nvmlDeviceGetName(h)),
                "driver_version": _dec(pynvml.nvmlSystemGetDriverVersion()),
                "gpu_uuid": _dec(pynvml.nvmlDeviceGetUUID(h))}
    except Exception:
        return empty
