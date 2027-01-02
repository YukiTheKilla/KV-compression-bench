"""Client-side streaming measurements and sampled NVIDIA GPU telemetry."""

import csv
import math
import os
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import fmean, median
from threading import Event, Lock, Thread
from time import sleep
from urllib.request import urlopen

VLLM_METRICS_URL = "http://127.0.0.1:8000/metrics"
# Cumulative vLLM counters; a run's value is the end - start difference.
VLLM_COUNTERS = {
    "queue_s": "vllm:request_queue_time_seconds_sum",
    "prefill_s": "vllm:request_prefill_time_seconds_sum",
    "prefill_requests": "vllm:request_prefill_time_seconds_count",
    "prefill_tokens": "vllm:request_prefill_kv_computed_tokens_sum",  # without cached
    "preemptions": "vllm:num_preemptions_total",
}


def _scrape():
    with urlopen(VLLM_METRICS_URL, timeout=5) as response:
        return response.read().decode().splitlines()


def _stats(values):
    if not values:
        return None
    return {
        "mean": fmean(values),
        "median": median(values),
        "max": max(values),
        "samples": len(values),
    }


def _gauge(lines, name):
    """Values of a Prometheus metric, one per vLLM engine."""
    values = [
        float(line.rsplit(" ", 1)[1]) for line in lines if line.startswith(name + "{")
    ]
    if not values:
        raise ValueError(f"{name} not found in /metrics")
    return values


@dataclass
class RequestTiming:
    start: float
    end: float
    first: float | None = None
    last: float | None = None
    tokens: int | None = None
    error: str | None = None
    gaps: list[float] = field(default_factory=list)  # seconds between text chunks


class RunMetrics:
    def __init__(self, kv_cache_total_mb):
        self._lock = Lock()
        self.requests = []
        self.failures = []
        self.gpu = defaultdict(lambda: defaultdict(list))
        self.gpu_host = os.environ.get("BENCH_GPU_SSH_HOST")
        self.gpu_error = None
        self.stop = Event()
        self.sampler = None
        self.kv_cache_total_mb = kv_cache_total_mb
        self.kv_cache = []
        self.running_requests = []
        self.vllm_error = None
        self.vllm_sampler = None
        self.counters_start = None
        self.counters_end = None
        
    def begin(self):
        with self._lock:
            if self.sampler is None:
                # Before the first request is sent: other threads wait on the lock.
                self.counters_start = self._read_counters()
                self.sampler = Thread(target=self._sample_gpu, daemon=True)
                self.sampler.start()
                self.vllm_sampler = Thread(target=self._sample_vllm, daemon=True)
                self.vllm_sampler.start()

    def record(self, timing, success):
        with self._lock:
            (self.requests if success else self.failures).append(timing)

    def close(self):
        self.stop.set()
        if self.sampler is not None:
            self.sampler.join()
            self.vllm_sampler.join()
            sleep(1)  # Let vLLM publish the stats of the last finished request.
            self.counters_end = self._read_counters()

    def _read_counters(self):
        try:
            lines = _scrape()
            return {key: sum(_gauge(lines, name)) for key, name in VLLM_COUNTERS.items()}
        except (OSError, ValueError) as exc:
            self.vllm_error = str(exc)
            return None

    def _server_summary(self):
        start, end = self.counters_start, self.counters_end
        delta = {key: end[key] - start[key] for key in end} if start and end else {}
        count, seconds = delta.get("prefill_requests"), delta.get("prefill_s")
        return {
            "queue_mean_ms": 1000 * delta["queue_s"] / count if count else None,
            "prefill_mean_ms": 1000 * seconds / count if count else None,
            "prefill_tokens_per_s": delta["prefill_tokens"] / seconds
            if seconds
            else None,
            "preemptions": delta.get("preemptions"),
        }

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
                    for sensor, raw in zip(fields, values, strict=True):
                        samples = device[sensor]
                        try:
                            samples.append(float(raw))
                        except ValueError:  # Unsupported sensor (N/A).
                            pass
            except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
                self.gpu_error = str(exc)
                return
            if self.stop.wait(1):
                return
            
    def _sample_vllm(self):
        while True:
            try:
                lines = _scrape()
                usage = fmean(_gauge(lines, "vllm:kv_cache_usage_perc"))
                running = sum(_gauge(lines, "vllm:num_requests_running"))
                self.kv_cache.append(usage * self.kv_cache_total_mb)
                self.running_requests.append(running)
            except (OSError, ValueError) as exc:  # включая отсутствие метрики
                self.vllm_error = str(exc)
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
        gaps = [1000 * gap for r in requests for gap in r.gaps]
        tokens = [r.tokens for r in requests if r.tokens is not None]
        return {
            "completed_requests": len(requests),
            "failed_attempts": len(self.failures),
            "failures": [
                {
                    "error": r.error,
                    "after_s": r.end - r.start,
                    "got_first_token": r.first is not None,
                }
                for r in self.failures
            ],
            "generation_window_s": window,
            "requests_per_s": len(requests) / window if window else None,
            "output_tokens_per_s": sum(tokens) / window
            if window and len(tokens) == len(requests)
            else None,
            "ttft_mean_ms": fmean(ttft) if ttft else None,
            **self._server_summary(),
            "tpot_mean_ms": fmean(tpot) if tpot else None,
            # Median ignores rare pauses (preemption), so it is the pure decode step.
            "itl_median_ms": median(gaps) if gaps else None,
            "itl_max_ms": max(gaps, default=None),
            "latency_p95_ms": latency[math.ceil(0.95 * len(latency)) - 1]
            if latency
            else None,
            "vllm_metrics_error": self.vllm_error,
            "kv_cache_mb": _stats(self.kv_cache),
            "running_requests": _stats(self.running_requests),
            "gpu_host": self.gpu_host or "local",
            "gpu_error": self.gpu_error,
            "gpu": {
                index: {sensor: _stats(values) for sensor, values in fields.items()}
                for index, fields in self.gpu.items()
            },
        }
