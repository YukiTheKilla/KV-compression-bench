"""Client-side streaming measurements and sampled NVIDIA GPU telemetry."""

import csv
import math
import os
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean
from threading import Event, Lock, Thread


@dataclass
class RequestTiming:
    start: float
    end: float
    first: float | None = None
    last: float | None = None
    tokens: int | None = None


class RunMetrics:
    def __init__(self):
        self._lock = Lock()
        self.requests = []
        self.failures = []
        self.gpu = defaultdict(lambda: defaultdict(list))
        self.gpu_host = os.environ.get("BENCH_GPU_SSH_HOST")
        self.gpu_error = None
        self.stop = Event()
        self.sampler = None

    def begin(self):
        with self._lock:
            if self.sampler is None:
                self.sampler = Thread(target=self._sample_gpu, daemon=True)
                self.sampler.start()

    def record(self, timing, success):
        with self._lock:
            (self.requests if success else self.failures).append(timing)

    def close(self):
        self.stop.set()
        if self.sampler is not None:
            self.sampler.join()

    def _sample_gpu(self):
        command = [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        if self.gpu_host:
            command = ["ssh", "-o", "BatchMode=yes", "--", self.gpu_host, *command]
        fields = ("utilization_pct", "vram_used_mib", "temperature_c")
        while True:
            try:
                result = subprocess.run(
                    command, check=False, capture_output=True, text=True, timeout=5
                )
                if result.returncode:
                    self.gpu_error = (
                        result.stderr or result.stdout
                    ).strip() or "nvidia-smi failed"
                    return
                for index, *values in csv.reader(result.stdout.splitlines()):
                    device = self.gpu[index.strip()]
                    for field, raw in zip(fields, values, strict=True):
                        samples = device[field]
                        try:
                            samples.append(int(raw))
                        except ValueError:  # Unsupported sensor (N/A).
                            pass
            except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
                self.gpu_error = str(exc)
                return
            if self.stop.wait(1):
                return

    def summary(self):
        requests = self.requests
        attempts = requests + self.failures
        window = (
            (max(r.end for r in attempts) - min(r.start for r in attempts))
            if attempts
            else 0
        )
        latency = sorted(1000 * (r.end - r.start) for r in requests)
        ttft = [1000 * (r.first - r.start) for r in requests if r.first is not None]
        tpot = [
            1000 * (r.last - r.first) / (r.tokens - 1)
            for r in requests
            if r.first is not None
            and r.last is not None
            and r.tokens is not None
            and r.tokens > 1
        ]
        tokens = [r.tokens for r in requests if r.tokens is not None]
        return {
            "completed_requests": len(requests),
            "failed_attempts": len(self.failures),
            "generation_window_s": window,
            "requests_per_s": len(requests) / window if window else None,
            "output_tokens_per_s": sum(tokens) / window
            if window and len(tokens) == len(requests)
            else None,
            "ttft_mean_ms": fmean(ttft) if ttft else None,
            "tpot_mean_ms": fmean(tpot) if tpot else None,
            "latency_p95_ms": latency[math.ceil(0.95 * len(latency)) - 1]
            if latency
            else None,
            "gpu_host": self.gpu_host or "local",
            "gpu_error": self.gpu_error,
            "gpu": {
                index: {
                    field: {
                        "mean": fmean(values),
                        "max": max(values),
                        "samples": len(values),
                    }
                    if values
                    else None
                    for field, values in fields.items()
                }
                for index, fields in self.gpu.items()
            },
        }
