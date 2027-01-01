"""Model efficiency benchmarking: artifact/component sizes, warmup-controlled single & batch
latency (median, mean, SD, p95), preprocessing vs. estimator timing, throughput, and memory."""
from __future__ import annotations

import csv
import io
import os
import platform
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import sklearn

from .config import MODEL_FILES, MODELS_DIR
from .evaluate import evaluate_model


def _joblib_size_kb(obj) -> float:
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return float(buf.tell() / 1024.0)


def _timing_stats(times_ms: list[float]) -> dict:
    arr = np.asarray(times_ms, dtype=float)
    return {
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def benchmark_models(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    models_dir: str | Path | None = None,
    warmup_runs: int = 5,
    single_runs: int = 40,
    batch_runs: int = 20,
) -> dict:
    """Measure repeatable latency, throughput, component sizes, and traced + RSS memory."""
    models_dir = Path(models_dir or MODELS_DIR)
    sample = X_test.iloc[[0]].copy()
    batch = X_test.iloc[: min(len(X_test), 2000)].copy()
    n_batch = len(batch)
    proc = psutil.Process(os.getpid())

    rows = []
    for name, model in models.items():
        prep = model.named_steps["preprocess"] if "preprocess" in model.named_steps else model[:-1]
        est = model.named_steps["model"] if "model" in model.named_steps else model[-1]

        # Warm-up runs before measurement
        for _ in range(warmup_runs):
            _ = model.predict_proba(sample)
            _ = model.predict_proba(batch)

        # Single-sample end-to-end + stage breakdown
        single_total, single_prep, single_est = [], [], []
        for _ in range(single_runs):
            t0 = time.perf_counter_ns()
            model.predict_proba(sample)
            t1 = time.perf_counter_ns()
            single_total.append((t1 - t0) / 1e6)

            tp0 = time.perf_counter_ns()
            xt = prep.transform(sample)
            tp1 = time.perf_counter_ns()
            est.predict_proba(xt)
            tp2 = time.perf_counter_ns()
            single_prep.append((tp1 - tp0) / 1e6)
            single_est.append((tp2 - tp1) / 1e6)

        # Batch end-to-end + stage breakdown
        batch_total, batch_prep, batch_est = [], [], []
        for _ in range(batch_runs):
            t0 = time.perf_counter_ns()
            model.predict_proba(batch)
            t1 = time.perf_counter_ns()
            batch_total.append((t1 - t0) / 1e6)

            tp0 = time.perf_counter_ns()
            xt_b = prep.transform(batch)
            tp1 = time.perf_counter_ns()
            est.predict_proba(xt_b)
            tp2 = time.perf_counter_ns()
            batch_prep.append((tp1 - tp0) / 1e6)
            batch_est.append((tp2 - tp1) / 1e6)

        # Traced Python allocations + Process RSS during batch inference
        rss_before = proc.memory_info().rss
        tracemalloc.start()
        _ = model.predict_proba(batch)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_after = proc.memory_info().rss

        s_stats = _timing_stats(single_total)
        b_stats = _timing_stats(batch_total)
        s_prep_stats = _timing_stats(single_prep)
        s_est_stats = _timing_stats(single_est)
        b_prep_stats = _timing_stats(batch_prep)
        b_est_stats = _timing_stats(batch_est)

        throughput_med = float(n_batch / (b_stats["median"] / 1000.0)) if b_stats["median"] > 0 else 0.0
        throughput_mean = float(n_batch / (b_stats["mean"] / 1000.0)) if b_stats["mean"] > 0 else 0.0

        fname = MODEL_FILES.get(name)
        artifact_path = (models_dir / fname) if fname else None
        disk_kb = (
            float(artifact_path.stat().st_size / 1024.0)
            if (artifact_path is not None and artifact_path.exists())
            else _joblib_size_kb(model)
        )
        prep_kb = _joblib_size_kb(prep)
        est_kb = _joblib_size_kb(est)

        ev = evaluate_model(model, X_test, y_test, threshold=0.5)
        rows.append({
            "model": name,
            "serialized_size_kb": round(disk_kb, 2),
            "preprocessor_size_kb": round(prep_kb, 2),
            "estimator_only_size_kb": round(est_kb, 2),
            "single_latency_median_ms": s_stats["median"],
            "single_latency_mean_ms": s_stats["mean"],
            "single_latency_std_ms": s_stats["std"],
            "single_latency_p95_ms": s_stats["p95"],
            "single_preprocess_median_ms": s_prep_stats["median"],
            "single_estimator_median_ms": s_est_stats["median"],
            "batch_latency_median_ms": b_stats["median"],
            "batch_latency_mean_ms": b_stats["mean"],
            "batch_latency_std_ms": b_stats["std"],
            "batch_latency_p95_ms": b_stats["p95"],
            "batch_preprocess_median_ms": b_prep_stats["median"],
            "batch_estimator_median_ms": b_est_stats["median"],
            "throughput_samples_per_sec": round(throughput_med, 1),
            "throughput_mean_samples_per_sec": round(throughput_mean, 1),
            "peak_traced_memory_kb": round(peak_bytes / 1024.0, 2),
            "process_rss_mb": round(rss_after / (1024.0 * 1024.0), 2),
            "process_rss_delta_kb": round((rss_after - rss_before) / 1024.0, 2),
            "test_accuracy": round(ev["accuracy"], 4),
            "test_roc_auc": round(ev["roc_auc"], 4),
        })

    return {
        "benchmark_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "warmup_runs": warmup_runs,
        "single_runs": single_runs,
        "batch_runs": batch_runs,
        "batch_size": n_batch,
        "energy_consumption": "unavailable (no hardware power meter)",
        "environment": {
            "os": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "psutil": psutil.__version__,
            "omp_num_threads": os.getenv("OMP_NUM_THREADS", "default"),
            "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS", "default"),
        },
        "measurement_note": (
            "Latencies measured via time.perf_counter_ns() after warm-up runs. Sizes are reported in "
            "KiB (bytes / 1024). Peak Traced Memory (tracemalloc) measures Python-level allocations "
            "during batch predict_proba() and excludes C-extension static buffers; Process RSS (psutil) "
            "measures OS-level resident memory of the Python server process. Hardware energy consumption "
            "is unavailable and is not estimated."
        ),
        "models": rows,
    }


def efficiency_to_csv(bench: dict) -> str:
    """Serialize efficiency benchmark results to CSV."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["DiaPredict Model Efficiency Benchmark"])
    w.writerow(["Timestamp UTC", bench["benchmark_timestamp_utc"]])
    w.writerow(["Warmup / Single / Batch Runs", f"{bench['warmup_runs']} / {bench['single_runs']} / {bench['batch_runs']}"])
    w.writerow(["Batch Size", bench["batch_size"]])
    w.writerow(["Energy Consumption", bench["energy_consumption"]])
    w.writerow(["Environment", str(bench["environment"])])
    w.writerow([])

    w.writerow([
        "Model", "Full Pipeline KB", "Preprocessor KB", "Estimator Only KB",
        "Single Median ms", "Single Mean ms", "Single SD ms", "Single p95 ms",
        "Single Prep ms", "Single Est ms",
        "Batch Median ms", "Batch Mean ms", "Batch SD ms", "Batch p95 ms",
        "Throughput (samples/s)", "Traced Peak KB", "Process RSS MB", "Test ROC-AUC",
    ])
    for r in bench["models"]:
        w.writerow([
            r["model"], r["serialized_size_kb"], r["preprocessor_size_kb"], r["estimator_only_size_kb"],
            r["single_latency_median_ms"], r["single_latency_mean_ms"], r["single_latency_std_ms"], r["single_latency_p95_ms"],
            r["single_preprocess_median_ms"], r["single_estimator_median_ms"],
            r["batch_latency_median_ms"], r["batch_latency_mean_ms"], r["batch_latency_std_ms"], r["batch_latency_p95_ms"],
            r["throughput_samples_per_sec"], r["peak_traced_memory_kb"], r["process_rss_mb"], r["test_roc_auc"],
        ])
    return buf.getvalue()
