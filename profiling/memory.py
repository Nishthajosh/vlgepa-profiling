"""Peak memory measurement.

GPU: PyTorch's caching allocator tracks the highest amount of GPU memory held by tensors.
     torch.cuda.reset_peak_memory_stats() starts a fresh window; max_memory_allocated() reads the
     peak of tensor memory; max_memory_reserved() is what the allocator actually took from the GPU
     (>= allocated, includes cached free blocks).
CPU: no allocator counter exists, so a background thread samples the process's resident memory
     (RSS, via psutil) every few milliseconds and keeps the maximum. Short spikes between samples
     can be missed - CPU numbers are correctness checks only.
"""
import threading

import psutil  # source: PyPI "psutil" (dependency of accelerate), version 7.2.2
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

MB = 1024 ** 2


def module_bytes(module: torch.nn.Module) -> int:
    """Bytes held by a module's parameters and buffers (weights only)."""
    return sum(t.numel() * t.element_size() for t in list(module.parameters()) + list(module.buffers()))


class PeakMemory:
    """with PeakMemory(device) as pm: ...   then pm.result -> dict (MB)."""

    def __init__(self, device: torch.device | str = "cpu", interval_s: float = 0.002):
        self.device = torch.device(device)
        self.interval_s = interval_s
        self.result: dict = {}

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self._start_alloc = torch.cuda.memory_allocated(self.device)
        else:
            self._proc = psutil.Process()
            self._start_rss = self._proc.memory_info().rss
            self._peak_rss = self._start_rss
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        while not self._stop.is_set():
            self._peak_rss = max(self._peak_rss, self._proc.memory_info().rss)
            self._stop.wait(self.interval_s)

    def __exit__(self, *exc):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.result = {
                "mem_kind": "cuda_allocator",
                "peak_allocated_mb": torch.cuda.max_memory_allocated(self.device) / MB,
                "peak_reserved_mb": torch.cuda.max_memory_reserved(self.device) / MB,
                "start_allocated_mb": self._start_alloc / MB,
                "peak_increase_mb": (torch.cuda.max_memory_allocated(self.device) - self._start_alloc) / MB,
            }
        else:
            self._stop.set()
            self._thread.join()
            self._peak_rss = max(self._peak_rss, self._proc.memory_info().rss)
            self.result = {
                "mem_kind": "cpu_rss_sampled",
                "peak_allocated_mb": self._peak_rss / MB,
                "peak_reserved_mb": None,
                "start_allocated_mb": self._start_rss / MB,
                "peak_increase_mb": (self._peak_rss - self._start_rss) / MB,
            }
        return False
