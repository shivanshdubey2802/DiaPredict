"""Experiment reproducibility registry, comparison, CSV/JSON export, and empirical verification."""
from __future__ import annotations

import csv
import io
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .config import MODEL_FILES, MODELS_DIR, RANDOM_STATE
from .evaluate import evaluate_model
from .preprocessing import build_pipeline, dataset_sha256, load_data, split_data
from .train import read_training_report

EXPERIMENTS_FILE = "experiments.json"
PREPROCESSING_VERSION = "v1-ZeroToNaN-train-median-StandardScaler"
COMPARE_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def _make_experiment_id(report: dict) -> str:
    stamp = report["trained_at_utc"].replace(":", "").replace("-", "").replace("+00:00", "Z").replace("+", "_")
    mode = "fast" if report.get("fast_mode") else "full"
    return f"exp-{stamp}-seed{report['random_state']}-{mode}"


def _report_to_record(report: dict, artifact_prefix: str = "models") -> dict:
    return {
        "experiment_id": _make_experiment_id(report),
        "timestamp_utc": report["trained_at_utc"],
        "random_state": report["random_state"],
        "dataset_sha256": report["dataset_sha256"],
        "preprocessing_version": PREPROCESSING_VERSION,
        "split": {
            "n_train": report["n_train"],
            "n_test": report["n_test"],
            "test_size": report["test_size"],
            "cv_folds": report["cv_folds"],
            "stratified": True,
        },
        "cv_config": {
            "cv_folds": report["cv_folds"],
            "stratified": True,
            "refit_metric": "roc_auc",
            "class_weight": "balanced",
        },
        "artifact_references": {
            name: f"{artifact_prefix}/{MODEL_FILES[name]}"
            for name in report.get("models", {})
            if name in MODEL_FILES
        },
        "fast_mode": report.get("fast_mode", False),
        "environment": report["environment"],
        "models": report["models"],
    }


def load_experiments(models_dir: str | Path | None = None) -> list[dict]:
    models_dir = Path(models_dir or MODELS_DIR)
    path = models_dir / EXPERIMENTS_FILE
    if path.exists():
        records = json.loads(path.read_text(encoding="utf-8"))
    else:
        records = []

    # Backfill new provenance fields on older records without losing history
    changed = False
    for r in records:
        if "preprocessing_version" not in r:
            r["preprocessing_version"] = PREPROCESSING_VERSION
            changed = True
        if "cv_config" not in r:
            r["cv_config"] = {
                "cv_folds": r.get("split", {}).get("cv_folds", 5),
                "stratified": True,
                "refit_metric": "roc_auc",
                "class_weight": "balanced",
            }
            changed = True
        if "artifact_references" not in r:
            r["artifact_references"] = {name: f"models/{MODEL_FILES[name]}" for name in r.get("models", {}) if name in MODEL_FILES}
            changed = True

    # Ensure current training_report.json is always registered
    try:
        current = _report_to_record(read_training_report(models_dir))
        if not any(r["experiment_id"] == current["experiment_id"] for r in records):
            records.insert(0, current)
            changed = True
    except FileNotFoundError:
        pass

    if changed:
        models_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def save_experiment_record(record: dict, models_dir: str | Path | None = None) -> list[dict]:
    """Append a new experiment record while preserving all historical records."""
    models_dir = Path(models_dir or MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    records = load_experiments(models_dir)
    if not any(r["experiment_id"] == record["experiment_id"] for r in records):
        records.insert(0, record)
        (models_dir / EXPERIMENTS_FILE).write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def run_logged_experiment(
    seed: int = RANDOM_STATE,
    fast_mode: bool = True,
    confirm_overwrite: bool = False,
    models_dir: str | Path | None = None,
) -> dict:
    """Run a new stratified CV + held-out test experiment and log it to the registry.

    By default, artifacts are written to an isolated subdirectory so production models
    are never overwritten unless confirm_overwrite=True.
    """
    from .train import train_all
    base_dir = Path(models_dir or MODELS_DIR)
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df, seed=seed)

    if confirm_overwrite:
        target_dir = base_dir
        prefix = "models"
        report = train_all(df=df, models_dir=target_dir, fast=fast_mode, verbose=False, save_figures=False)
        record = _report_to_record(report, artifact_prefix=prefix)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        exp_sub = f"experiments/exp-{stamp}-seed{seed}"
        target_dir = base_dir / exp_sub
        # Train with custom seed on isolated split (test set never used for tuning)
        from sklearn.model_selection import GridSearchCV, StratifiedKFold
        from .train import SCORING, _clean, model_specs
        import joblib

        target_dir.mkdir(parents=True, exist_ok=True)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        report = {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "random_state": int(seed),
            "test_size": 0.2,
            "cv_folds": 5,
            "fast_mode": fast_mode,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "dataset_sha256": dataset_sha256(),
            "environment": {
                "python": platform.python_version(),
                "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
            },
            "models": {},
        }
        for name, (estimator, grid) in model_specs(fast=fast_mode).items():
            search = GridSearchCV(build_pipeline(estimator), grid, scoring=SCORING, refit="roc_auc", cv=cv, n_jobs=1)
            search.fit(X_train, y_train)
            best = search.best_estimator_
            joblib.dump(best, target_dir / MODEL_FILES[name])
            i = search.best_index_
            report["models"][name] = {
                "file": MODEL_FILES[name],
                "best_params": {k.replace("model__estimator__", "").replace("model__", ""): v for k, v in search.best_params_.items()},
                "cv_mean": {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in SCORING},
                "cv_std": {m: float(search.cv_results_[f"std_test_{m}"][i]) for m in SCORING},
                "test_metrics": evaluate_model(best, X_test, y_test),
            }
        report = _clean(report)
        record = _report_to_record(report, artifact_prefix=f"models/{exp_sub}")

    save_experiment_record(record, base_dir)
    return record


def compare_experiments(exp_a_id: str, exp_b_id: str, models_dir: str | Path | None = None) -> dict:
    """Compare two saved experiments across CV and held-out test metrics."""
    records = load_experiments(models_dir)
    by_id = {r["experiment_id"]: r for r in records}
    if exp_a_id not in by_id or exp_b_id not in by_id:
        raise KeyError("Requested experiment ID not found in registry.")

    a, b = by_id[exp_a_id], by_id[exp_b_id]
    rows = []
    for name in MODEL_FILES:
        if name not in a["models"] or name not in b["models"]:
            continue
        ma, mb = a["models"][name], b["models"][name]
        deltas = {
            m: round(float(mb["test_metrics"][m] - ma["test_metrics"][m]), 4)
            for m in COMPARE_METRICS
        }
        cv_auc_delta = round(float(mb["cv_mean"]["roc_auc"] - ma["cv_mean"]["roc_auc"]), 4)
        rows.append({
            "model": name,
            "exp_a": {
                "cv_roc_auc": round(float(ma["cv_mean"]["roc_auc"]), 4),
                **{m: round(float(ma["test_metrics"][m]), 4) for m in COMPARE_METRICS},
            },
            "exp_b": {
                "cv_roc_auc": round(float(mb["cv_mean"]["roc_auc"]), 4),
                **{m: round(float(mb["test_metrics"][m]), 4) for m in COMPARE_METRICS},
            },
            "delta_b_minus_a": {
                "cv_roc_auc": cv_auc_delta,
                **deltas,
            },
        })

    return {
        "exp_a_id": exp_a_id,
        "exp_b_id": exp_b_id,
        "same_dataset_hash": a["dataset_sha256"] == b["dataset_sha256"],
        "same_seed": a["random_state"] == b["random_state"],
        "note": (
            "Metric differences (Exp B − Exp A) reflect observed point differences on the held-out "
            "test split and do not establish statistical significance."
        ),
        "models": rows,
    }


def verify_reproducibility(
    models: dict,
    experiment_id: str | None = None,
    models_dir: str | Path | None = None,
) -> dict:
    """Empirically verify reproducibility by checking dataset hash, software environment,
    and refitting each model from its saved best_params and random_state."""
    models_dir = Path(models_dir or MODELS_DIR)
    records = load_experiments(models_dir)
    if experiment_id:
        match = [r for r in records if r["experiment_id"] == experiment_id]
        if not match:
            raise KeyError(f"Experiment '{experiment_id}' not found.")
        exp = match[0]
    else:
        exp = records[0]

    seed = exp["random_state"]
    current_hash = dataset_sha256()
    dataset_hash_match = (current_hash == exp["dataset_sha256"])

    current_env = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    env_mismatches = [
        k for k, v in current_env.items() if exp["environment"].get(k) != v
    ]
    env_match = len(env_mismatches) == 0

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df, test_size=exp["split"]["test_size"], seed=seed)

    checks = []
    all_reproduced = bool(dataset_hash_match and env_match)

    for name, model_rec in exp["models"].items():
        params = model_rec["best_params"]
        if name == "Logistic Regression":
            est = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed, **params)
        elif name == "Random Forest":
            est = RandomForestClassifier(class_weight="balanced", random_state=seed, **params)
        elif name == "SVM (RBF)":
            est = CalibratedClassifierCV(
                SVC(kernel="rbf", class_weight="balanced", random_state=seed, **params),
                method="sigmoid",
                cv=5,
                ensemble=False,
            )
        else:
            continue

        retrained = build_pipeline(est).fit(X_train, y_train)
        repro_metrics = evaluate_model(retrained, X_test, y_test)
        orig_metrics = model_rec["test_metrics"]

        metric_diffs = {
            m: round(float(repro_metrics[m] - orig_metrics[m]), 6)
            for m in COMPARE_METRICS
        }

        max_prob_diff = None
        if name in models and exp["random_state"] == read_training_report(models_dir)["random_state"]:
            p_saved = models[name].predict_proba(X_test)[:, 1]
            p_retrained = retrained.predict_proba(X_test)[:, 1]
            max_prob_diff = float(np.max(np.abs(p_saved - p_retrained)))

        metrics_match = all(abs(d) < 1e-12 for d in metric_diffs.values())
        prob_match = True if max_prob_diff is None else (max_prob_diff < 1e-12)
        reproduced = bool(dataset_hash_match and metrics_match and prob_match)
        if not reproduced:
            all_reproduced = False

        checks.append({
            "model": name,
            "best_params": params,
            "max_abs_prob_diff": max_prob_diff if max_prob_diff is not None else 0.0,
            "metric_diffs": metric_diffs,
            "reproduced": reproduced,
        })

    return {
        "experiment_id": exp["experiment_id"],
        "verified_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": seed,
        "dataset_sha256": current_hash,
        "dataset_hash_match": dataset_hash_match,
        "env_match": env_match,
        "env_mismatches": env_mismatches,
        "all_reproducible": all_reproduced,
        "checks": checks,
    }


def experiments_to_csv(records: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([
        "Experiment ID", "Timestamp UTC", "Seed", "Dataset SHA-256", "Preprocessing",
        "Train/Test", "Model", "Best Params", "CV ROC-AUC Mean", "CV ROC-AUC Std",
        "Test Accuracy", "Test Precision", "Test Recall", "Test F1", "Test ROC-AUC",
    ])
    for exp in records:
        sp = exp["split"]
        for name, m in exp["models"].items():
            tm = m["test_metrics"]
            w.writerow([
                exp["experiment_id"], exp["timestamp_utc"], exp["random_state"],
                exp["dataset_sha256"], exp.get("preprocessing_version", PREPROCESSING_VERSION),
                f"{sp['n_train']}/{sp['n_test']}", name, str(m["best_params"]),
                round(m["cv_mean"]["roc_auc"], 4), round(m["cv_std"]["roc_auc"], 4),
                round(tm["accuracy"], 4), round(tm["precision"], 4),
                round(tm["recall"], 4), round(tm["f1"], 4), round(tm["roc_auc"], 4),
            ])
    return buf.getvalue()


def comparison_to_csv(comp: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["DiaPredict Experiment Comparison", comp["exp_a_id"], "vs", comp["exp_b_id"]])
    w.writerow(["Note", comp["note"]])
    w.writerow([])
    w.writerow([
        "Model", "Exp A CV AUC", "Exp B CV AUC", "Delta CV AUC",
        "Exp A Test AUC", "Exp B Test AUC", "Delta Test AUC",
        "Exp A Recall", "Exp B Recall", "Delta Recall",
        "Exp A Precision", "Exp B Precision", "Delta Precision",
        "Exp A F1", "Exp B F1", "Delta F1",
        "Exp A Acc", "Exp B Acc", "Delta Acc",
    ])
    for r in comp["models"]:
        a, b, d = r["exp_a"], r["exp_b"], r["delta_b_minus_a"]
        w.writerow([
            r["model"], a["cv_roc_auc"], b["cv_roc_auc"], d["cv_roc_auc"],
            a["roc_auc"], b["roc_auc"], d["roc_auc"],
            a["recall"], b["recall"], d["recall"],
            a["precision"], b["precision"], d["precision"],
            a["f1"], b["f1"], d["f1"],
            a["accuracy"], b["accuracy"], d["accuracy"],
        ])
    return buf.getvalue()
