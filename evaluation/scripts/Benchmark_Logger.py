"""
Benchmark result logger.

Appends inference latency, throughput, and resource metrics to the evaluation
Excel file produced by Classification_Evaluator. This keeps all results for
a given model weight file in a single document.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import os
import platform
import psutil
import pandas as pd


class BenchmarkLogger:
    """
    Appends a ``benchmark_metrics`` sheet to an existing evaluation Excel file.

    The logger resolves the correct Excel file automatically by matching the
    model name and weight-file name against files in the ``excel_files/``
    sub-directory of the model's results folder.

    Usage:
        logger = BenchmarkLogger(config)
        logger.log(metrics_dict)
    """

    def __init__(self, config):
        self.config = config
        # Results are stored alongside the classification evaluation Excel files
        self.base_dir = Path(self.config.WEIGHTS_PATH) / "excel_files"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_excel_file(self) -> Path:
        """
        Find the evaluation Excel file for the currently configured weights.

        Uses the naming convention ``<ModelName>*<WeightsFile>*.xlsx`` that
        Classification_Evaluator writes.
        """
        pattern = (
            f"{self.config.MODEL_NAME}*"
            f"{self.config.LOADED_WEIGHTS_FOR_EVALUATION}*.xlsx"
        )
        files = list(self.base_dir.glob(pattern))

        if not files:
            raise FileNotFoundError(
                f"No Excel file found in {self.base_dir} matching: {pattern}"
            )

        # When multiple files exist (re-runs), take the most recently modified
        files.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        return files[0]

    def _get_environment_info(self) -> dict:
        """
        Capture a snapshot of the host environment for reproducibility.

        Includes CPU/RAM info from psutil and cgroup limits when running
        inside a Docker container.
        """
        env: dict = {}

        env["env_cpu_logical_cores"]  = psutil.cpu_count(logical=True)
        env["env_cpu_physical_cores"] = psutil.cpu_count(logical=False)
        env["env_ram_total_gb"]       = round(psutil.virtual_memory().total / (1024 ** 3), 2)
        env["env_os"]                 = platform.system()
        env["env_platform"]           = platform.platform()

        # cgroup CPU limit — set by Docker's --cpus flag
        try:
            with open("/sys/fs/cgroup/cpu.max") as f:
                env["env_cpu_cgroup"] = f.read().strip()
        except Exception:
            env["env_cpu_cgroup"] = "unknown"

        # cgroup memory limit — set by Docker's --memory flag
        try:
            with open("/sys/fs/cgroup/memory.max") as f:
                env["env_memory_cgroup"] = f.read().strip()
        except Exception:
            env["env_memory_cgroup"] = "unknown"

        return env

    def _build_rows(self, metrics: dict) -> list[dict]:
        """Convert metrics and environment info into a flat list of rows."""
        env = self._get_environment_info()

        rows = [
            # ---- experiment metadata ----
            {"metric": "timestamp",    "value": datetime.now().isoformat()},
            {"metric": "model",        "value": self.config.MODEL_NAME},
            {"metric": "weights_file", "value": self.config.LOADED_WEIGHTS_FOR_EVALUATION},

            # ---- config snapshot ----
            {"metric": "img_size",       "value": str(self.config.IMG_SIZE)},
            {"metric": "warmup_runs",    "value": self.config.WARMUP_RUNS},
            {"metric": "benchmark_runs", "value": self.config.BENCHMARK_RUNS},

            # ---- latency / throughput ----
            {"metric": "mean_latency_ms",   "value": metrics["mean_latency_ms"]},
            {"metric": "p95_latency_ms",    "value": metrics["p95_latency_ms"]},
            {"metric": "min_latency_ms",    "value": metrics["min_latency_ms"]},
            {"metric": "max_latency_ms",    "value": metrics["max_latency_ms"]},
            {"metric": "throughput_fps",    "value": metrics["throughput_fps"]},

            # ---- resource usage ----
            {"metric": "cpu_avg_percent",  "value": metrics["cpu_avg_percent"]},
            {"metric": "cpu_peak_percent", "value": metrics["cpu_peak_percent"]},
            {"metric": "ram_avg_mb",       "value": metrics["ram_avg_mb"]},
            {"metric": "ram_peak_mb",      "value": metrics["ram_peak_mb"]},

            # ---- environment snapshot ----
            {"metric": "env_cpu_logical_cores",  "value": env["env_cpu_logical_cores"]},
            {"metric": "env_cpu_physical_cores", "value": env["env_cpu_physical_cores"]},
            {"metric": "env_ram_total_gb",       "value": env["env_ram_total_gb"]},
            {"metric": "env_os",                 "value": env["env_os"]},
            {"metric": "env_platform",           "value": env["env_platform"]},
            {"metric": "env_cpu_cgroup",         "value": env["env_cpu_cgroup"]},
            {"metric": "env_memory_cgroup",      "value": env["env_memory_cgroup"]},
        ]
        return rows

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(self, metrics: dict) -> None:
        """
        Append benchmark metrics to the evaluation Excel file.

        Existing benchmark sheets are preserved; new results are concatenated
        below previous runs so every run is traceable.

        Args:
            metrics: Dictionary produced by the eval_benchmark script.
        """
        excel_file = self._find_excel_file()
        df_new = pd.DataFrame(self._build_rows(metrics))
        sheet_name = "benchmark_metrics"

        if excel_file.exists():
            try:
                df_old = pd.read_excel(excel_file, sheet_name=sheet_name)
                df_all = pd.concat([df_old, df_new], ignore_index=True)
            except Exception:
                # Sheet doesn't exist yet — start fresh
                df_all = df_new

            with pd.ExcelWriter(
                excel_file, engine="openpyxl", mode="a", if_sheet_exists="overlay"
            ) as writer:
                df_all.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
                df_new.to_excel(writer, sheet_name=sheet_name, index=False)

        print(f"[OK] Benchmark logged → {excel_file.name}")
