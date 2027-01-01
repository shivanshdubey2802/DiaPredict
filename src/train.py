"""Train, tune, evaluate and serialize the three DiaPredict models.

Run:  python -m src.train          (full grid search)
      python -m src.train --fast   (tiny grids, for quick checks)
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from .config import CV_FOLDS, FEATURES, MODEL_FILES, MODELS_DIR, RANDOM_STATE, REPORT_NAME, TARGET, TEST_SIZE, ZERO_INVALID
from .evaluate import evaluate_model, save_static_figures
from .preprocessing import (
    build_pipeline, data_quality_report, dataset_sha256, load_data, split_data,
)

SCORING = {"roc_auc": "roc_auc", "recall": "recall", "precision": "precision",
           "f1": "f1", "accuracy": "accuracy"}


def _svm(seed: int):
    """RBF-SVM wrapped in Platt-sigmoid calibration so it can output probabilities
    (replaces the SVC(probability=True) option that scikit-learn deprecated in 1.9)."""
    return CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", random_state=seed),
                                  method="sigmoid", cv=5, ensemble=False)


def model_specs(fast: bool = False) -> dict:
    """(estimator, param_grid) per model. class_weight='balanced' is used on purpose:
    in screening, missing a positive case (false negative) is costlier than a false alarm."""
    seed = RANDOM_STATE
    if fast:
        return {
            "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced",
                                                       random_state=seed), {"model__C": [1.0]}),
            "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=seed),
                              {"model__n_estimators": [50], "model__max_depth": [4]}),
            "SVM (RBF)": (_svm(seed), {"model__estimator__C": [1.0]}),
        }
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            {"model__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=seed),
            {"model__n_estimators": [200, 400], "model__max_depth": [3, 5, None],
             "model__min_samples_leaf": [1, 3, 5]}),
        "SVM (RBF)": (
            _svm(seed),
            {"model__estimator__C": [0.5, 1, 5], "model__estimator__gamma": ["scale", 0.05, 0.01]}),
    }


def _clean(obj):
    """Make numpy scalars JSON-serializable."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def train_all(
    df: pd.DataFrame | None = None,
    models_dir: str | Path | None = None,
    fast: bool = False,
    verbose: bool = True,
    save_figures: bool = True,
    features: list[str] | None = None,
    target: str = TARGET,
    dataset_sha256_override: str | None = None,
    dataset_id: str | None = None,
    dataset_name: str | None = None,
    source_file: str | None = None,
    save_artifacts: bool = True,
    return_bundle: bool = False,
) -> dict | tuple[dict, dict, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train all models on the training split only; evaluate on the untouched test split."""
    df = load_data() if df is None else df
    feats = list(features) if features is not None else [c for c in FEATURES if c in df.columns]
    z_inv = [c for c in ZERO_INVALID if c in feats]
    z_val = [c for c in feats if c not in z_inv]

    if save_artifacts:
        models_dir = Path(models_dir) if models_dir else MODELS_DIR
        models_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_data(df, features=feats, target=target)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    ds_sha = dataset_sha256_override or dataset_sha256()

    report = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE, "test_size": TEST_SIZE, "cv_folds": CV_FOLDS,
        "fast_mode": fast, "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "train_class_counts": {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_counts": {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "data_quality": data_quality_report(df, features=feats, target=target),
        "dataset_sha256": ds_sha,
        "dataset_id": dataset_id or f"ds-{ds_sha[:12]}",
        "dataset_name": dataset_name or "Pima Indians Diabetes Database (NIDDK)",
        "source_file": source_file or "data/diabetes.csv",
        "features": feats,
        "target": target,
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        "models": {},
    }

    fitted = {}
    for name, (estimator, grid) in model_specs(fast).items():
        if verbose:
            print(f"Training {name} ...", flush=True)
        search = GridSearchCV(
            build_pipeline(estimator, zero_invalid=z_inv, zero_valid=z_val),
            grid,
            scoring=SCORING,
            refit="roc_auc",
            cv=cv,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        if save_artifacts:
            joblib.dump(best, models_dir / MODEL_FILES[name])
        i = search.best_index_
        report["models"][name] = {
            "file": MODEL_FILES[name],
            "best_params": {k.replace("model__estimator__", "").replace("model__", ""): v
                            for k, v in search.best_params_.items()},
            "cv_mean": {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in SCORING},
            "cv_std": {m: float(search.cv_results_[f"std_test_{m}"][i]) for m in SCORING},
            "test_metrics": evaluate_model(best, X_test, y_test),
        }
        fitted[name] = best

    if save_artifacts:
        (models_dir / REPORT_NAME).write_text(json.dumps(_clean(report), indent=2), encoding="utf-8")
        if save_figures:
            save_static_figures(fitted, X_test, y_test, models_dir / "figures")
        if verbose:
            print(f"Saved {len(fitted)} models + {REPORT_NAME} to {models_dir}")
    if return_bundle:
        return report, fitted, X_train, X_test, y_train, y_test
    return report


def read_training_report(models_dir: str | Path | None = None) -> dict:
    path = Path(models_dir or MODELS_DIR) / REPORT_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.train")
    return json.loads(path.read_text(encoding="utf-8"))


def models_are_usable(models_dir: str | Path | None = None) -> bool:
    """True if all artifacts exist and were created with the installed scikit-learn."""
    models_dir = Path(models_dir or MODELS_DIR)
    if not all((models_dir / f).exists() for f in MODEL_FILES.values()):
        return False
    try:
        return read_training_report(models_dir)["environment"]["scikit-learn"] == sklearn.__version__
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def ensure_models(models_dir: str | Path | None = None) -> None:
    """Retrain automatically if artifacts are missing or incompatible with this environment."""
    if not models_are_usable(models_dir):
        train_all(models_dir=models_dir, verbose=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train DiaPredict models")
    ap.add_argument("--fast", action="store_true", help="use tiny hyper-parameter grids")
    args = ap.parse_args()
    rep = train_all(fast=args.fast)
    for n, r in rep["models"].items():
        t = r["test_metrics"]
        print(f"{n:22s} acc={t['accuracy']:.3f} prec={t['precision']:.3f} rec={t['recall']:.3f} "
              f"f1={t['f1']:.3f} auc={t['roc_auc']:.3f}")
