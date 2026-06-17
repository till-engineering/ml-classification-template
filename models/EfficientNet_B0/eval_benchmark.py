"""
Edge inference benchmark for EfficientNet-B0 (PyTorch).

Measures single-image CPU latency and process-level resource consumption
to simulate deployment on an edge device (e.g. an embedded industrial camera).

Methodology:
  1. Load model weights in CPU-only mode.
  2. Run WARMUP_RUNS forward passes (excluded from metrics) to allow PyTorch to
     initialise internal state (memory allocator, etc.).
  3. Run BENCHMARK_RUNS forward passes inside torch.no_grad(), recording
     wall-clock time per pass.
  4. Sample CPU and RAM usage in a background thread throughout.
  5. Log results to the corresponding evaluation Excel file via BenchmarkLogger.

Run: python -m models.EfficientNet_B0.eval_benchmark
"""

import time
import threading
from pathlib import Path

import numpy as np
import psutil
import torch

from .model import build_model
from .config import Config
from evaluation.scripts.Benchmark_Logger import BenchmarkLogger

# =========================================================
# CONFIG
# =========================================================

config = Config()

WEIGHTS_PATH      = Path(config.WEIGHTS_PATH) / config.LOADED_WEIGHTS_FOR_EVALUATION
# PyTorch uses channels-first: (N, C, H, W)
INPUT_SHAPE       = (1, 3, *config.IMG_SIZE)

WARMUP_RUNS       = config.WARMUP_RUNS
BENCHMARK_RUNS    = config.BENCHMARK_RUNS
SAMPLING_INTERVAL = 0.1  # seconds between resource samples

# =========================================================
# MODEL SETUP
# =========================================================

# Benchmark runs on CPU to simulate edge/production deployment
device = torch.device("cpu")

model = build_model().to(device)
model.load_state_dict(torch.load(str(WEIGHTS_PATH), map_location=device))
model.eval()

# Fixed random input — seeded for reproducibility across runs
rng = np.random.default_rng(seed=42)
x   = torch.from_numpy(rng.random(INPUT_SHAPE, dtype=np.float32)).to(device)

# =========================================================
# RESOURCE MONITORING
# =========================================================

process = psutil.Process()
process.cpu_percent(interval=None)  # first call initialises internal counter

cpu_samples: list[float] = []
ram_samples: list[float] = []
stop_event = threading.Event()


def monitor() -> None:
    """Sample process-level CPU (%) and RSS memory (MB) at fixed intervals."""
    while not stop_event.is_set():
        cpu_samples.append(process.cpu_percent(interval=None))
        ram_samples.append(process.memory_info().rss / (1024 * 1024))
        time.sleep(SAMPLING_INTERVAL)


monitor_thread = threading.Thread(target=monitor, daemon=True)
monitor_thread.start()

# =========================================================
# WARMUP
# =========================================================
# Allows PyTorch to initialise internal state (memory allocators, etc.).
# Warmup runs are excluded from latency metrics.

with torch.no_grad():
    for _ in range(WARMUP_RUNS):
        _ = model(x)

# =========================================================
# BENCHMARK
# =========================================================

latencies: list[float] = []
benchmark_start = time.perf_counter()

with torch.no_grad():
    for _ in range(BENCHMARK_RUNS):
        start = time.perf_counter()
        _ = model(x)
        latencies.append(time.perf_counter() - start)

benchmark_end        = time.perf_counter()
total_benchmark_time = benchmark_end - benchmark_start
latencies_arr        = np.array(latencies)

# =========================================================
# STOP MONITORING
# =========================================================

stop_event.set()
monitor_thread.join()

# =========================================================
# METRICS
# =========================================================

batch_size = INPUT_SHAPE[0]

metrics = {
    "mean_latency_ms":        float(np.mean(latencies_arr))           * 1000,
    "median_latency_ms":      float(np.percentile(latencies_arr, 50)) * 1000,
    "p95_latency_ms":         float(np.percentile(latencies_arr, 95)) * 1000,
    "p99_latency_ms":         float(np.percentile(latencies_arr, 99)) * 1000,
    "min_latency_ms":         float(np.min(latencies_arr))            * 1000,
    "max_latency_ms":         float(np.max(latencies_arr))            * 1000,
    "std_latency_ms":         float(np.std(latencies_arr))            * 1000,
    "throughput_fps":         (BENCHMARK_RUNS * batch_size) / total_benchmark_time,
    "cpu_avg_percent":        float(np.mean(cpu_samples)),
    "cpu_peak_percent":       float(np.max(cpu_samples)),
    "ram_avg_mb":             float(np.mean(ram_samples)),
    "ram_peak_mb":            float(np.max(ram_samples)),
    "warmup_runs":            WARMUP_RUNS,
    "benchmark_runs":         BENCHMARK_RUNS,
    "batch_size":             batch_size,
    "total_benchmark_time_s": total_benchmark_time,
}

# =========================================================
# LOGGING
# =========================================================

logger = BenchmarkLogger(config)

print("==================================")
print("EDGE INFERENCE BENCHMARK")
print("==================================")

logger.log(metrics)
