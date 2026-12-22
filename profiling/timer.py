"""Latency measurement: warm-up + repeated runs, end-to-end and per-component.

Why CUDA events?
    GPU work is *asynchronous*: Python launches kernels and moves on before they finish. A normal
    Python clock would only measure the launch time. A CUDA event is a timestamp recorded on the
    GPU's own timeline, so the time between two events is the real GPU time. We call
    torch.cuda.synchronize() at the end of every repetition so all work is finished before the
    next one starts.
CPU fallback
    time.perf_counter() (highest-resolution wall clock). CPU numbers in this project are
    correctness checks only.
Warm-up
    The first runs are slower (memory allocation, kernel selection, caches), so `warmup` runs are
    executed and thrown away before the `repeats` measured runs.

Usage
    timer = Timer(device)
    pipeline.timer = timer                 # stages report themselves via timer.section(name)
    result = timer.measure(lambda: pipeline(video, queries), warmup=5, repeats=100)
    result["end_to_end"].median_ms, result["encoder"].p99_ms, ...
"""
import contextlib
import math
import statistics
import time
from dataclasses import asdict, dataclass

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu


@dataclass
class Stats:
    n: int
    median_ms: float
    mean_ms: float
    p95_ms: float
    p99_ms: float
    std_ms: float
    min_ms: float
    max_ms: float

    @classmethod
    def from_samples(cls, ms: list[float]) -> "Stats":
        """Nearest-rank percentiles (ceil(p*n)-th smallest). With n < 100, P99 equals the maximum -
        report P95 for such rows (adaptive repeats can give n = 20)."""
        if not ms:
            raise ValueError("no samples")
        s = sorted(ms)
        pct = lambda p: s[max(0, math.ceil(p * len(s)) - 1)]
        return cls(n=len(s), median_ms=statistics.median(s), mean_ms=statistics.fmean(s), p95_ms=pct(0.95),
                   p99_ms=pct(0.99), std_ms=statistics.pstdev(s) if len(s) > 1 else 0.0, min_ms=s[0], max_ms=s[-1])

    def as_dict(self, prefix: str = "") -> dict:
        return {f"{prefix}{k}": v for k, v in asdict(self).items()}


class Timer:
    def __init__(self, device: torch.device | str = "cpu"):
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.enabled = False
        self._pending: list[tuple[str, object, object]] = []  # (name, start, end) for this repetition

    # ---- low-level clock -------------------------------------------------------
    def _mark(self):
        if self.use_cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def _elapsed_ms(self, start, end) -> float:
        if self.use_cuda:
            return start.elapsed_time(end)  # already ms
        return (end - start) * 1000.0

    def sync(self):
        if self.use_cuda:
            torch.cuda.synchronize(self.device)

    # ---- per-component sections ----------------------------------------------------
    @contextlib.contextmanager
    def section(self, name: str):
        if not self.enabled:
            yield
            return
        start = self._mark()
        try:
            yield
        finally:
            self._pending.append((name, start, self._mark()))

    # ---- main entry point -----------------------------------------------------------
    def measure(self, fn, warmup: int = 5, repeats: int = 100, around=()) -> dict[str, Stats]:
        """Run fn() warmup+repeats times; return Stats for 'end_to_end' and every section seen.

        `around`: context managers (e.g. PeakMemory, EnergyMeter) entered only around the
        measured repetitions, so they see exactly the timed work and not the warm-up.
        """
        for _ in range(warmup):
            fn()
        self.sync()

        e2e: list[float] = []
        sections: dict[str, list[float]] = {}
        self.enabled = True
        with contextlib.ExitStack() as stack:
            for cm in around:
                stack.enter_context(cm)
            self._run_repeats(fn, repeats, e2e, sections)
            self.sync()

        out = {"end_to_end": Stats.from_samples(e2e)}
        for name, v in sections.items():
            # sections that did not run in every repetition (e.g. selective decoding) are padded
            # with zeros so their mean is the *average cost per call*
            out[name] = Stats.from_samples(v + [0.0] * (repeats - len(v)))
            out[name + "_when_run"] = Stats.from_samples(v)
        return out

    def _run_repeats(self, fn, repeats, e2e, sections):
        try:
            for _ in range(repeats):
                self._pending = []
                self.sync()
                start = self._mark()
                fn()
                end = self._mark()
                self.sync()
                e2e.append(self._elapsed_ms(start, end))
                per_rep: dict[str, float] = {}
                for name, s, e in self._pending:  # a section may run several times per call -> sum
                    per_rep[name] = per_rep.get(name, 0.0) + self._elapsed_ms(s, e)
                for name, v in per_rep.items():
                    sections.setdefault(name, []).append(v)
        finally:
            self.enabled = False
            self._pending = []
