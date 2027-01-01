"""Model robustness & stress testing: controlled multi-seed Gaussian noise perturbation,
missing-value sensitivity, prediction stability analysis, and CSV/JSON export.

All experiments operate on copies of X_test and never mutate the held-out dataset."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import FEATURES, RANDOM_STATE, ZERO_INVALID
from .evaluate import evaluate_model, positive_proba

STAT_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "prediction_stability",
    "mean_abs_prob_shift",
)


def _baseline_predictions(models: dict, X_test: pd.DataFrame, threshold: float = 0.5) -> dict:
    out = {}
    for name, m in models.items():
        proba = positive_proba(m, X_test)
        out[name] = {
            "proba": proba,
            "pred": (proba >= threshold).astype(int),
        }
    return out


def _aggregate_seed_runs(seed_runs: list[dict]) -> dict:
    agg: dict = {}
    stds: dict = {}
    for k in STAT_METRICS:
        vals = [float(r[k]) for r in seed_runs]
        agg[k] = float(np.mean(vals))
        stds[k] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    # Keep representative confusion counts from the first seed run
    for k in ("specificity", "tn", "fp", "fn", "tp", "threshold"):
        if k in seed_runs[0]:
            agg[k] = seed_runs[0][k]
    agg["std"] = stds
    return agg


def noise_perturbation_experiment(
    models: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    noise_levels: list[float] | None = None,
    threshold: float = 0.5,
    seed: int = RANDOM_STATE,
    seeds: list[int] | None = None,
) -> dict:
    """Simulated Gaussian noise experiment scaled by training-set feature stds (no test leakage)."""
    levels = noise_levels or [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    active_seeds = seeds or [seed]
    active_features = list(X_train.columns)
    active_zero_invalid = [c for c in ZERO_INVALID if c in active_features]

    train_clean = X_train.copy()
    for col in active_zero_invalid:
        train_clean[col] = train_clean[col].replace(0, np.nan)
    train_stds = train_clean[active_features].std(ddof=0).fillna(0.0).to_dict()

    base = _baseline_predictions(models, X_test, threshold)
    results = []

    for sigma in levels:
        per_model_runs: dict[str, list[dict]] = {name: [] for name in models}
        run_seeds = [active_seeds[0]] if sigma == 0 else active_seeds

        for s in run_seeds:
            rng = np.random.default_rng(s)
            X_pert = X_test.copy().astype(float)
            if sigma > 0:
                for f in active_features:
                    std_val = float(train_stds.get(f, 0.0) or 0.0)
                    if std_val <= 0.0:
                        continue
                    noise = rng.normal(0.0, sigma * std_val, size=len(X_pert))
                    if f in active_zero_invalid:
                        mask = X_pert[f] != 0
                        X_pert.loc[mask, f] = X_pert.loc[mask, f].astype(float) + noise[mask]
                    elif f in ("Pregnancies", "Age"):
                        X_pert[f] = np.clip(np.round(X_pert[f].astype(float) + noise), 0, None)
                    else:
                        X_pert[f] = np.clip(X_pert[f].astype(float) + noise, 0.0, None)

            for name, m in models.items():
                ev = evaluate_model(m, X_pert, y_test, threshold)
                proba = positive_proba(m, X_pert)
                pred = (proba >= threshold).astype(int)
                stability = float(np.mean(pred == base[name]["pred"]))
                mean_abs_shift = float(np.mean(np.abs(proba - base[name]["proba"])))
                per_model_runs[name].append({
                    **ev,
                    "prediction_stability": stability,
                    "mean_abs_prob_shift": mean_abs_shift,
                })

        per_model = {name: _aggregate_seed_runs(runs) for name, runs in per_model_runs.items()}
        results.append({"noise_level": float(sigma), "n_seeds": len(run_seeds), "models": per_model})

    return {
        "experiment_type": "simulated_gaussian_noise",
        "seed": active_seeds[0],
        "seeds": active_seeds,
        "threshold": float(threshold),
        "n_test": int(len(X_test)),
        "protocol": (
            "Simulated robustness test (not real-world clinical validation): Gaussian noise "
            "N(0, (sigma * train_std)^2) added to copies of held-out X_test across multiple seeds. "
            "Training-set standard deviations are used to prevent test leakage. "
            "Prediction stability = fraction of test samples keeping the unperturbed predicted class."
        ),
        "levels": results,
    }


def missing_value_sensitivity_experiment(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    missing_rates: list[float] | None = None,
    threshold: float = 0.5,
    seed: int = RANDOM_STATE,
    seeds: list[int] | None = None,
) -> dict:
    """Simulated missingness experiment: randomly mask measured cells in copies of X_test to NaN."""
    rates = missing_rates or [0.0, 0.10, 0.20, 0.30, 0.50]
    active_seeds = seeds or [seed]
    base = _baseline_predictions(models, X_test, threshold)
    results = []

    for rate in rates:
        per_model_runs: dict[str, list[dict]] = {name: [] for name in models}
        run_seeds = [active_seeds[0]] if rate == 0 else active_seeds

        for s in run_seeds:
            rng = np.random.default_rng(s)
            X_miss = X_test.copy().astype(float)
            if rate > 0:
                mask = rng.random(X_miss.shape) < rate
                X_miss = X_miss.mask(mask, np.nan)

            for name, m in models.items():
                ev = evaluate_model(m, X_miss, y_test, threshold)
                proba = positive_proba(m, X_miss)
                pred = (proba >= threshold).astype(int)
                stability = float(np.mean(pred == base[name]["pred"]))
                mean_abs_shift = float(np.mean(np.abs(proba - base[name]["proba"])))
                per_model_runs[name].append({
                    **ev,
                    "prediction_stability": stability,
                    "mean_abs_prob_shift": mean_abs_shift,
                })

        per_model = {name: _aggregate_seed_runs(runs) for name, runs in per_model_runs.items()}
        results.append({"missing_rate": float(rate), "n_seeds": len(run_seeds), "models": per_model})

    return {
        "experiment_type": "simulated_missingness",
        "seed": active_seeds[0],
        "seeds": active_seeds,
        "threshold": float(threshold),
        "n_test": int(len(X_test)),
        "protocol": (
            "Simulated robustness test (not real-world clinical validation): random cells in copies of "
            "X_test are masked to NaN across multiple seeds and imputed inside each trained pipeline "
            "using training-fold medians only."
        ),
        "levels": results,
    }


def run_robustness_suite(
    models: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    report: dict,
    threshold: float = 0.5,
    noise_levels: list[float] | None = None,
    missing_rates: list[float] | None = None,
    seeds: list[int] | None = None,
) -> dict:
    """Run both noise and missingness experiments with full reproducibility metadata."""
    active_seeds = seeds or [42, 43, 44, 45, 46]
    n_levels = noise_levels or [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]
    m_rates = missing_rates or [0.0, 0.10, 0.20, 0.30, 0.50]

    X_eval, y_eval = X_test, y_test
    if len(X_test) > 2000:
        from sklearn.model_selection import train_test_split
        _, X_eval, _, y_eval = train_test_split(
            X_test, y_test, test_size=2000, random_state=active_seeds[0], stratify=y_test
        )

    baseline = {
        name: evaluate_model(m, X_eval, y_eval, threshold)
        for name, m in models.items()
    }
    noise = noise_perturbation_experiment(
        models, X_train, X_eval, y_eval, noise_levels=n_levels, threshold=threshold, seeds=active_seeds
    )
    missingness = missing_value_sensitivity_experiment(
        models, X_eval, y_eval, missing_rates=m_rates, threshold=threshold, seeds=active_seeds
    )

    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_version": report["trained_at_utc"],
            "dataset_sha256": report["dataset_sha256"],
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "threshold": float(threshold),
            "seeds": active_seeds,
            "noise_levels": n_levels,
            "missing_rates": m_rates,
        },
        "baseline": baseline,
        "noise": noise,
        "missingness": missingness,
    }


def robustness_to_csv(suite: dict) -> str:
    """Serialize a robustness suite result to CSV."""
    meta = suite["metadata"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["DiaPredict Simulated Robustness Experiment Export"])
    w.writerow(["Generated UTC", meta["generated_at_utc"]])
    w.writerow(["Model Version", meta["model_version"]])
    w.writerow(["Dataset SHA-256", meta["dataset_sha256"]])
    w.writerow(["Train / Test Samples", f"{meta['n_train']} / {meta['n_test']}"])
    w.writerow(["Threshold", meta["threshold"]])
    w.writerow(["Seeds", str(meta["seeds"])])
    w.writerow([])

    w.writerow([
        "Experiment", "Level", "Model", "Accuracy Mean", "Accuracy SD",
        "Precision Mean", "Recall Mean", "F1 Mean", "ROC-AUC Mean", "ROC-AUC SD",
        "Prediction Stability Mean", "Prediction Stability SD",
    ])
    for lvl in suite["noise"]["levels"]:
        for name, m in lvl["models"].items():
            w.writerow([
                "gaussian_noise", lvl["noise_level"], name,
                round(m["accuracy"], 4), round(m["std"]["accuracy"], 4),
                round(m["precision"], 4), round(m["recall"], 4), round(m["f1"], 4),
                round(m["roc_auc"], 4), round(m["std"]["roc_auc"], 4),
                round(m["prediction_stability"], 4), round(m["std"]["prediction_stability"], 4),
            ])
    for lvl in suite["missingness"]["levels"]:
        for name, m in lvl["models"].items():
            w.writerow([
                "missingness", lvl["missing_rate"], name,
                round(m["accuracy"], 4), round(m["std"]["accuracy"], 4),
                round(m["precision"], 4), round(m["recall"], 4), round(m["f1"], 4),
                round(m["roc_auc"], 4), round(m["std"]["roc_auc"], 4),
                round(m["prediction_stability"], 4), round(m["std"]["prediction_stability"], 4),
            ])
    return buf.getvalue()
