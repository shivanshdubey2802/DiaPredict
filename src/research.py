"""Research-grade analytics: calibration, subgroup fairness, train/test robustness,
exact interventional Shapley values, model card, and CSV/PDF report generation."""
from __future__ import annotations

import csv
import io
import math
from typing import Any

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix, precision_score, recall_score, accuracy_score

from .analytics import AGE_BINS, AGE_LABELS
from .config import DISCLAIMER, FEATURES, RANDOM_STATE, ZERO_INVALID, ZERO_VALID
from .evaluate import evaluate_model, positive_proba
from .experiments import PREPROCESSING_VERSION, _make_experiment_id, load_experiments
from .explainability import permutation_importance_table
from .predict import FEATURE_SPECS, to_frame, validate_input


def calibration_analysis(models: dict, X_test: pd.DataFrame, y_test: pd.Series, n_bins: int = 8) -> dict:
    """Compute Brier score and reliability-curve bins for each model on held-out test data."""
    results = {}
    y_arr = np.asarray(y_test)
    for name, model in models.items():
        proba = positive_proba(model, X_test)
        brier = float(brier_score_loss(y_arr, proba))
        frac_pos, mean_pred = calibration_curve(y_arr, proba, n_bins=n_bins, strategy="uniform")
        bins = [
            {"mean_predicted": float(mp), "fraction_positive": float(fp)}
            for mp, fp in zip(mean_pred, frac_pos)
        ]
        results[name] = {
            "brier_score": brier,
            "bins": bins,
        }
    return {
        "n_bins": n_bins,
        "n_test": int(len(y_arr)),
        "models": results,
        "note": (
            "Predicted probabilities are model scores on this 154-sample test split (SVM uses Platt "
            "sigmoid calibration). Lower Brier score indicates better probability calibration; "
            "these scores are not clinically calibrated risk percentages."
        ),
    }


def uncertainty_analysis(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    uncertainty_band: float = 0.10,
) -> dict:
    """Analyze predicted probability distributions and flag uncertain predictions
    using a symmetric margin band |p - 0.5| <= uncertainty_band and binary Shannon entropy."""
    edges = np.linspace(0.0, 1.0, 11)
    bin_labels = [f"{edges[i]:.1f}-{edges[i+1]:.1f}" for i in range(10)]

    prob_hist = [{"bin": lbl} for lbl in bin_labels]
    model_summaries = {}
    preds_at_05 = {}

    for name, model in models.items():
        proba = np.clip(positive_proba(model, X_test), 1e-12, 1.0 - 1e-12)
        counts, _ = np.histogram(proba, bins=edges)
        for i in range(10):
            prob_hist[i][name] = int(counts[i])

        uncertain_mask = np.abs(proba - 0.5) <= uncertainty_band
        entropy = -(proba * np.log2(proba) + (1.0 - proba) * np.log2(1.0 - proba))
        preds_at_05[name] = (proba >= 0.5).astype(int)

        model_summaries[name] = {
            "n_test": int(len(proba)),
            "uncertain_count": int(np.sum(uncertain_mask)),
            "uncertain_pct": round(float(100.0 * np.mean(uncertain_mask)), 2),
            "mean_entropy_bits": round(float(np.mean(entropy)), 4),
            "mean_probability": round(float(np.mean(proba)), 4),
            "std_probability": round(float(np.std(proba)), 4),
        }

    pred_matrix = np.column_stack(list(preds_at_05.values()))
    disagreement_mask = np.any(pred_matrix != pred_matrix[:, [0]], axis=1)

    return {
        "uncertainty_band": uncertainty_band,
        "band_range": [round(0.5 - uncertainty_band, 2), round(0.5 + uncertainty_band, 2)],
        "cross_model_disagreement_count": int(np.sum(disagreement_mask)),
        "cross_model_disagreement_pct": round(float(100.0 * np.mean(disagreement_mask)), 2),
        "probability_histogram": prob_hist,
        "models": model_summaries,
        "note": (
            "Uncertain predictions are defined as model scores within 0.50 ± 0.10 (0.40–0.60), "
            "where classification is sensitive to small input shifts. Predicted probabilities are "
            "model scores, not clinical risk percentages."
        ),
    }


def subgroup_fairness_analysis(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict:
    """Evaluate performance across age subgroups on the held-out test split."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1 (exclusive).")

    age_groups = pd.cut(X_test["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    subgroups = []

    for label in AGE_LABELS:
        mask = (age_groups == label).to_numpy()
        n_samples = int(mask.sum())
        if n_samples == 0:
            continue
        X_sub = X_test.iloc[mask]
        y_sub = y_test.iloc[mask]
        n_pos = int((y_sub == 1).sum())
        n_neg = int((y_sub == 0).sum())
        small_sample = n_samples < 30 or n_pos < 5 or n_neg < 5

        model_metrics = {}
        for name, model in models.items():
            proba = positive_proba(model, X_sub)
            pred = (proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_sub, pred, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            model_metrics[name] = {
                "accuracy": float(accuracy_score(y_sub, pred)),
                "recall": float(recall_score(y_sub, pred, zero_division=0)),
                "precision": float(precision_score(y_sub, pred, zero_division=0)),
                "false_positive_rate": fpr,
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
            }

        subgroups.append({
            "age_group": label,
            "n_samples": n_samples,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "small_sample_flag": small_sample,
            "models": model_metrics,
        })

    return {
        "threshold": float(threshold),
        "subgroups": subgroups,
        "caveat": (
            "All subjects in the Pima Indians Diabetes Database are women aged 21+ of Pima Indian "
            "heritage. Several age subgroups in the 154-patient test split have very small sample "
            "counts (flagged below), causing high metric variance. Demographic fairness cannot be "
            "concluded from this dataset."
        ),
    }


def train_vs_test_comparison(
    models: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict:
    """Compare training-set and held-out test-set performance to inspect generalization gap."""
    rows = []
    for name, model in models.items():
        tr = evaluate_model(model, X_train, y_train, threshold)
        te = evaluate_model(model, X_test, y_test, threshold)
        rows.append({
            "model": name,
            "train": tr,
            "test": te,
            "gap": {
                "accuracy": float(tr["accuracy"] - te["accuracy"]),
                "precision": float(tr["precision"] - te["precision"]),
                "recall": float(tr["recall"] - te["recall"]),
                "f1": float(tr["f1"] - te["f1"]),
                "roc_auc": float(tr["roc_auc"] - te["roc_auc"]),
            },
        })
    return {"threshold": float(threshold), "models": rows}


def exact_shapley_values(
    model,
    values: dict,
    reference: dict,
    ranges: dict | None = None,
    features: list[str] | None = None,
) -> dict:
    """Compute exact interventional Shapley values (2^n coalitions) when n <= 12,
    or deterministic Monte Carlo permutation Shapley when n > 12 (e.g., 21-feature BRFSS).
    """
    feats = list(features) if features else list(FEATURES)
    if feats == list(FEATURES):
        clean, _ = validate_input(values, ranges)
    else:
        clean = {
            f: (None if values.get(f) is None or (isinstance(values.get(f), float) and math.isnan(values[f])) else float(values[f]))
            for f in feats
        }
    n = len(feats)
    x_vec = np.asarray(
        [reference[f] if (clean[f] is None or (isinstance(clean[f], float) and math.isnan(clean[f]))) else clean[f] for f in feats],
        dtype=float,
    )
    ref_vec = np.asarray([float(reference[f]) for f in feats], dtype=float)

    if n <= 12:
        masks = np.arange(1 << n, dtype=int)
        rows = np.empty((1 << n, n), dtype=float)
        for j in range(n):
            bit = (masks >> j) & 1
            rows[:, j] = np.where(bit == 1, x_vec[j], ref_vec[j])

        frame = pd.DataFrame(rows, columns=feats)
        preds = model.predict_proba(frame)[:, 1]
        base_value = float(preds[0])
        full_value = float(preds[(1 << n) - 1])

        fact = [math.factorial(k) for k in range(n + 1)]
        denom = float(fact[n])
        phis = np.zeros(n, dtype=float)
        for j in range(n):
            phi = 0.0
            step = 1 << j
            for mask in range(1 << n):
                if mask & step:
                    continue
                s_size = mask.bit_count()
                weight = (fact[s_size] * fact[n - s_size - 1]) / denom
                phi += weight * (float(preds[mask | step]) - float(preds[mask]))
            phis[j] = phi
        method_label = f"Exact interventional Shapley values ({1 << n} coalitions, training-median baseline)"
        is_exact = True
    else:
        n_perms = 200
        rng = np.random.default_rng(RANDOM_STATE)
        rows = [ref_vec.copy(), x_vec.copy()]
        perms = []
        for _ in range(n_perms):
            p = rng.permutation(n)
            perms.append(p)
            cur = ref_vec.copy()
            for idx in p:
                cur[idx] = x_vec[idx]
                rows.append(cur.copy())
        frame = pd.DataFrame(np.asarray(rows, dtype=float), columns=feats)
        preds = model.predict_proba(frame)[:, 1]
        base_value = float(preds[0])
        full_value = float(preds[1])
        phis = np.zeros(n, dtype=float)
        pos = 2
        for p in perms:
            prev_pred = base_value
            for idx in p:
                cur_pred = float(preds[pos])
                phis[idx] += cur_pred - prev_pred
                prev_pred = cur_pred
                pos += 1
        phis /= float(n_perms)
        method_label = f"Approximate permutation Shapley (Monte Carlo, {n_perms} permutations, training-median baseline)"
        is_exact = False

    shap_vals = []
    for j, f in enumerate(feats):
        val = clean[f]
        shap_vals.append({
            "feature": f,
            "value": None if (val is None or (isinstance(val, float) and math.isnan(val))) else float(val),
            "reference": float(reference[f]),
            "shapley_value": float(phis[j]),
        })

    shap_vals.sort(key=lambda r: abs(r["shapley_value"]), reverse=True)
    return {
        "method": method_label,
        "is_exact": is_exact,
        "base_value": base_value,
        "prediction": full_value,
        "contributions": shap_vals,
    }


def _build_feature_descriptions(feats: list[str], ranges: dict | None = None) -> list[dict]:
    out = []
    for feat in feats:
        spec = FEATURE_SPECS.get(feat)
        if spec:
            out.append({
                "name": feat,
                "label": spec["label"],
                "unit": spec["unit"] or "dimensionless",
                "optional_in_form": bool(spec["optional"]),
                "bounds": [spec["hard_min"], spec["hard_max"]],
                "zero_handling": (
                    "Zero treated as missing (NaN) and imputed with training-split median"
                    if feat in ZERO_INVALID
                    else "Zero preserved as a valid measurement"
                ),
                "description": spec["help"],
            })
        else:
            r = (ranges or {}).get(feat, {})
            lo = r.get("min", 0.0)
            hi = r.get("max", 0.0)
            out.append({
                "name": feat,
                "label": feat,
                "unit": "numeric",
                "optional_in_form": False,
                "bounds": [lo, hi],
                "zero_handling": "Zero preserved as a valid numeric measurement",
                "description": f"User-uploaded numeric feature '{feat}'.",
            })
    return out


def _build_version_history(active_experiment_id: str | None = None) -> list[dict]:
    """Read-only summary of historical trained model versions from experiments.json."""
    history = []
    for e in load_experiments():
        eid = e.get("experiment_id")
        models_summary = {}
        for mname, mdata in (e.get("models") or {}).items():
            cv_m = mdata.get("cv_mean")
            cv_auc = cv_m.get("roc_auc") if isinstance(cv_m, dict) else cv_m
            tm = mdata.get("test_metrics") or {}
            models_summary[mname] = {
                "cv_roc_auc": float(cv_auc) if cv_auc is not None else None,
                "test_roc_auc": float(tm["roc_auc"]) if tm.get("roc_auc") is not None else None,
                "test_recall": float(tm["recall"]) if tm.get("recall") is not None else None,
                "test_f1": float(tm["f1"]) if tm.get("f1") is not None else None,
                "test_accuracy": float(tm["accuracy"]) if tm.get("accuracy") is not None else None,
            }
        history.append({
            "experiment_id": eid,
            "model_version": f"tabular-{eid}" if eid else "Not available",
            "timestamp_utc": e.get("timestamp_utc") or "Not available",
            "dataset_sha256": e.get("dataset_sha256") or "Not available",
            "random_state": e.get("random_state"),
            "preprocessing_version": e.get("preprocessing_version") or "Not available",
            "is_active": bool(active_experiment_id and eid == active_experiment_id),
            "models": models_summary,
        })
    return history


def model_card_untrained(state: dict) -> dict:
    """Return a valid Model Card payload when no dataset is loaded or models are not yet trained."""
    df = state.get("df")
    has_df = df is not None
    feats = list(state.get("features") or []) if has_df else []
    z_inv = [c for c in ZERO_INVALID if c in feats]
    z_val = [c for c in feats if c not in z_inv]
    status = "training_required" if has_df else "no_dataset"
    ds_name = state.get("dataset_name") or ("No active dataset" if not has_df else "Uploaded Dataset")

    return {
        "status": status,
        "title": "DiaPredict Model Card",
        "version": "untrained",
        "model_version": "untrained",
        "experiment_id": None,
        "experiment_registered": False,
        "trained_at_utc": None,
        "model_purpose": (
            "Compare three classical supervised classifiers (Logistic Regression, Random Forest, "
            "and Platt-calibrated RBF SVM) on tabular clinical measurements to estimate diabetes "
            "risk scores and study model explainability, calibration, and threshold trade-offs."
        ),
        "intended_use": (
            "Educational demonstration, ML research prototyping, and classroom/lab evaluation of "
            "leakage-free preprocessing, model comparison, calibration, and post-hoc explainability."
        ),
        "out_of_scope_use": (
            "Clinical diagnosis, medical screening, triage, treatment planning, or any real-world "
            "healthcare decision-making. Not intended for populations outside the training cohort."
        ),
        "training_dataset": {
            "name": ds_name,
            "records": int(len(df)) if has_df else 0,
            "features": len(feats),
            "population": "Women aged 21+ of Pima Indian heritage" if state.get("is_sample") else "User-provided tabular cohort",
            "train_split": None,
            "test_split": None,
            "sha256": state.get("dataset_sha256") or "Not available",
        },
        "feature_descriptions": _build_feature_descriptions(feats, state.get("ranges")),
        "preprocessing_details": {
            "preprocessing_version": PREPROCESSING_VERSION,
            "zero_invalid_columns": z_inv,
            "zero_valid_columns": z_val,
            "imputation": "Median imputer fit strictly on training split inside sklearn Pipeline",
            "scaling": "StandardScaler fit strictly on training split inside sklearn Pipeline",
        },
        "cv_methodology": {
            "status": "training_required",
            "split_strategy": None,
            "stratified": None,
            "random_state": None,
            "cv_method": None,
            "cv_folds": None,
            "cv_scoring": None,
            "class_weight": None,
            "held_out_status": "Pending model training",
            "tuning_scope": "Pending model training on the active dataset",
        },
        "evaluation_methodology": (
            "Train models on the active dataset to generate evaluation and cross-validation metadata."
        ),
        "evaluation_threshold": 0.50,
        "performance_metrics": {},
        "version_history": _build_version_history(None),
        "known_limitations": [
            "No trained models exist for the active dataset yet.",
            "No external dataset validation has been performed.",
            "Predicted probabilities are model scores, not clinically calibrated risk percentages.",
        ],
        "ethical_considerations": (
            "Deploying a model without external validation risks severe demographic bias and miscalibration. "
            "All outputs must remain strictly educational and accompanied by the medical safety disclaimer."
        ),
        "disclaimer": DISCLAIMER,
    }


def model_card_data(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    report: dict,
    active_experiment: dict | None = None,
) -> dict:
    """Structured Model Card metadata synchronized with the saved experiment and live test-set metrics."""
    experiment_id = _make_experiment_id(report)
    registry = load_experiments()
    matched_exp = active_experiment or next(
        (
            r for r in registry
            if r.get("experiment_id") == experiment_id
            and r.get("dataset_sha256") == report.get("dataset_sha256")
        ),
        None,
    )

    feats = list(report.get("features") or [c for c in FEATURES if c in X_test.columns])
    z_inv = [c for c in ZERO_INVALID if c in feats]
    z_val = [c for c in feats if c not in z_inv]

    live_metrics = {}
    for name, m in models.items():
        live = evaluate_model(m, X_test, y_test, threshold=0.5)
        rep_model = report.get("models", {}).get(name, {})
        cv_mean_raw = rep_model.get("cv_mean")
        cv_std_raw = rep_model.get("cv_std")
        cv_auc_mean = cv_mean_raw.get("roc_auc") if isinstance(cv_mean_raw, dict) else cv_mean_raw
        cv_auc_std = cv_std_raw.get("roc_auc") if isinstance(cv_std_raw, dict) else cv_std_raw
        live_metrics[name] = {
            **live,
            "cv_roc_auc_mean": float(cv_auc_mean) if cv_auc_mean is not None else None,
            "cv_roc_auc_std": float(cv_auc_std) if cv_auc_std is not None else None,
            "best_params": rep_model.get("best_params", {}),
        }

    feature_descriptions = _build_feature_descriptions(feats)
    ds_name = report.get("dataset_name") or "Pima Indians Diabetes Database (NIDDK; Smith et al., 1988)"
    split_meta = (matched_exp or {}).get("split") or {}
    cv_meta = (matched_exp or {}).get("cv_config") or {}
    test_size = split_meta.get("test_size", report.get("test_size"))
    cv_folds = cv_meta.get("cv_folds", report.get("cv_folds"))
    random_state = (matched_exp or {}).get("random_state", report.get("random_state"))
    stratified = cv_meta.get("stratified", split_meta.get("stratified", True))
    cv_scoring = cv_meta.get("refit_metric", "roc_auc").upper().replace("_", "-")
    class_weight = cv_meta.get("class_weight", "balanced")
    n_test = split_meta.get("n_test", report.get("n_test"))
    split_strategy = (
        f"{'Stratified ' if stratified else ''}{int((1 - test_size) * 100)}/{int(test_size * 100)} train/test"
        if isinstance(test_size, (int, float))
        else "Not available"
    )
    cv_method = (
        f"{cv_folds}-fold {'StratifiedKFold' if stratified else 'KFold'} (train split only)"
        if cv_folds is not None
        else "Not available"
    )
    held_out_status = f"Evaluated once (n={n_test})" if n_test is not None else "Not available"

    return {
        "status": "trained",
        "title": "DiaPredict Model Card",
        "version": f"trained-{report['trained_at_utc']}",
        "model_version": f"tabular-{experiment_id}",
        "experiment_id": experiment_id,
        "experiment_registered": matched_exp is not None,
        "trained_at_utc": report["trained_at_utc"],
        "model_purpose": (
            "Compare three classical supervised classifiers (Logistic Regression, Random Forest, "
            "and Platt-calibrated RBF SVM) on tabular clinical measurements to estimate diabetes "
            "risk scores and study model explainability, calibration, and threshold trade-offs."
        ),
        "intended_use": (
            "Educational demonstration, ML research prototyping, and classroom/lab evaluation of "
            "leakage-free preprocessing, model comparison, calibration, and post-hoc explainability."
        ),
        "out_of_scope_use": (
            "Clinical diagnosis, medical screening, triage, treatment planning, or any real-world "
            "healthcare decision-making. Not intended for populations outside the training cohort."
        ),
        "training_dataset": {
            "name": ds_name,
            "records": report["data_quality"]["n_rows"],
            "features": len(feats),
            "population": "Women aged 21+ of Pima Indian heritage" if ds_name.startswith("Pima") else "User-provided tabular cohort",
            "train_split": report["n_train"],
            "test_split": report["n_test"],
            "sha256": report["dataset_sha256"],
        },
        "feature_descriptions": feature_descriptions,
        "preprocessing_details": {
            "preprocessing_version": PREPROCESSING_VERSION,
            "zero_invalid_columns": z_inv,
            "zero_valid_columns": z_val,
            "imputation": "Median imputer fit strictly on training split inside sklearn Pipeline",
            "scaling": "StandardScaler fit strictly on training split inside sklearn Pipeline",
        },
        "cv_methodology": {
            "status": "trained",
            "split_strategy": split_strategy,
            "stratified": stratified,
            "random_state": random_state,
            "cv_method": cv_method,
            "cv_folds": cv_folds,
            "cv_scoring": cv_scoring,
            "class_weight": class_weight,
            "held_out_status": held_out_status,
            "tuning_scope": "Training split only; held-out test split evaluated once",
        },
        "evaluation_methodology": (
            f"{split_strategy} (seed={random_state}). Hyperparameters tuned via "
            f"{cv_method} (refit on {cv_scoring}) with class_weight='{class_weight}'. "
            f"Held-out test split: {held_out_status}."
        ),
        "evaluation_threshold": 0.50,
        "performance_metrics": live_metrics,
        "version_history": _build_version_history(experiment_id),
        "known_limitations": [
            f"Small dataset ({report['data_quality']['n_rows']} total, {report['n_test']} test) leading to wide metric confidence intervals.",
            "Single demographic cohort (Pima women >= 21); does not generalize to other populations.",
            "High missingness disguised as zeros in Insulin and SkinThickness.",
            "No external dataset validation has been performed.",
            "Predicted probabilities are model scores, not clinically calibrated risk percentages.",
        ],
        "ethical_considerations": (
            "Deploying a model trained on a single historical indigenous cohort without external "
            "validation risks severe demographic bias and miscalibration. All outputs must remain "
            "strictly educational and accompanied by the medical safety disclaimer."
        ),
        "disclaimer": DISCLAIMER,
    }


def generate_csv_report(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    report: dict,
    calibration: dict,
    robustness: dict | None = None,
    efficiency: dict | None = None,
    drift: dict | None = None,
) -> str:
    """Generate a structured CSV research report."""
    buf = io.StringIO()
    w = csv.writer(buf)

    w.writerow(["DiaPredict Research & Experiment Report"])
    w.writerow(["Disclaimer", DISCLAIMER])
    w.writerow(["Trained At (UTC)", report["trained_at_utc"]])
    w.writerow(["Dataset SHA-256", report["dataset_sha256"]])
    w.writerow(["Random State", report["random_state"]])
    w.writerow(["Train / Test Split", f"{report['n_train']} / {report['n_test']}"])
    w.writerow(["CV Folds", report["cv_folds"]])
    w.writerow(["Environment", str(report["environment"])])
    w.writerow(["Invalid-Zero Columns Imputed", ", ".join(ZERO_INVALID)])
    w.writerow([])

    w.writerow(["Model Evaluation (Held-out Test Set, Threshold=0.50)"])
    w.writerow([
        "Model", "Best Params", "Accuracy", "Precision", "Recall", "F1",
        "Specificity", "ROC-AUC", "Brier Score", "TN", "FP", "FN", "TP",
        "CV ROC-AUC Mean", "CV ROC-AUC Std",
    ])
    for name, m in models.items():
        ev = evaluate_model(m, X_test, y_test, threshold=0.5)
        brier = calibration["models"][name]["brier_score"]
        rm = report["models"][name]
        w.writerow([
            name,
            str(rm["best_params"]),
            round(ev["accuracy"], 4),
            round(ev["precision"], 4),
            round(ev["recall"], 4),
            round(ev["f1"], 4),
            round(ev["specificity"], 4),
            round(ev["roc_auc"], 4),
            round(brier, 4),
            ev["tn"], ev["fp"], ev["fn"], ev["tp"],
            round(rm["cv_mean"]["roc_auc"], 4),
            round(rm["cv_std"]["roc_auc"], 4),
        ])
    w.writerow([])

    if robustness:
        w.writerow(["Simulated Robustness: Gaussian Noise Perturbation (Test Set)"])
        w.writerow(["Noise Sigma", "Model", "Accuracy", "Recall", "F1", "ROC-AUC", "Prediction Stability"])
        for lvl in robustness["levels"]:
            for name, m_res in lvl["models"].items():
                w.writerow([
                    lvl["noise_level"], name,
                    round(m_res["accuracy"], 4), round(m_res["recall"], 4),
                    round(m_res["f1"], 4), round(m_res["roc_auc"], 4),
                    round(m_res["prediction_stability"], 4),
                ])
        w.writerow([])

    if efficiency:
        w.writerow(["Model Efficiency Benchmarks (Measured)"])
        w.writerow(["Model", "Size (KB)", "Single Latency Median (ms)", "Batch Latency Median (ms)", "Throughput (samples/s)", "Peak Traced Memory (KB)"])
        for row in efficiency["models"]:
            w.writerow([
                row["model"], row["serialized_size_kb"],
                row["single_latency_median_ms"], row["batch_latency_median_ms"],
                row["throughput_samples_per_sec"], row["peak_traced_memory_kb"],
            ])
        w.writerow([])

    if drift:
        w.writerow(["Baseline Covariate Drift (Train vs Held-out Test)"])
        w.writerow(["Feature", "PSI", "PSI Status", "KS Statistic", "KS p-value"])
        for f in drift["features"]:
            w.writerow([f["feature"], f["psi"], f["psi_status"], f["ks_statistic"], f["ks_pvalue"]])
        w.writerow([])

    w.writerow(["Global Permutation Feature Importance (Test ROC-AUC Drop, n_repeats=15)"])
    w.writerow(["Model", "Feature", "Importance Mean", "Importance Std"])
    for name, m in models.items():
        imp = permutation_importance_table(m, X_test, y_test, n_repeats=15)
        for _, row in imp.iterrows():
            w.writerow([name, row["feature"], round(row["importance_mean"], 4), round(row["importance_std"], 4)])

    return buf.getvalue()


def generate_pdf_report(
    models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    report: dict,
    calibration: dict,
    robustness: dict | None = None,
    efficiency: dict | None = None,
    drift: dict | None = None,
) -> bytes:
    """Generate a clean PDF research report using ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=16, spaceAfter=8)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    body = styles["BodyText"]
    small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8.5, leading=11)

    story: list[Any] = [
        Paragraph("DiaPredict – Research & Experiment Report", title_style),
        Paragraph(f"<b>Notice:</b> {DISCLAIMER}", small),
        Spacer(1, 8),
        Paragraph("1. Dataset & Reproducibility Metadata", h2_style),
        Paragraph(
            f"Dataset: Pima Indians Diabetes Database (768 records, 8 features, 1 binary target). "
            f"Split: {report['n_train']} train / {report['n_test']} held-out test (seed={report['random_state']}). "
            f"CV Folds: {report['cv_folds']}. Trained UTC: {report['trained_at_utc']}. "
            f"Dataset SHA-256: {report['dataset_sha256'][:16]}... "
            f"Environment: Python {report['environment']['python']}, scikit-learn {report['environment']['scikit-learn']}.",
            body,
        ),
        Paragraph("2. Preprocessing Pipeline", h2_style),
        Paragraph(
            "Leakage-free ColumnTransformer inside sklearn Pipeline: ZeroToNaN -> median SimpleImputer "
            "-> StandardScaler for invalid-zero features (Glucose, BloodPressure, SkinThickness, Insulin, BMI); "
            "median SimpleImputer -> StandardScaler for valid-zero features (Pregnancies, DiabetesPedigreeFunction, Age). "
            "All statistics fitted on training folds only.",
            body,
        ),
        Paragraph("3. Held-Out Test Set & Calibration Summary (Threshold = 0.50)", h2_style),
    ]

    table_data = [["Model", "Acc", "Prec", "Rec", "F1", "Spec", "AUC", "Brier", "TN/FP/FN/TP"]]
    for name, m in models.items():
        ev = evaluate_model(m, X_test, y_test, threshold=0.5)
        brier = calibration["models"][name]["brier_score"]
        table_data.append([
            name,
            f"{ev['accuracy']:.3f}",
            f"{ev['precision']:.3f}",
            f"{ev['recall']:.3f}",
            f"{ev['f1']:.3f}",
            f"{ev['specificity']:.3f}",
            f"{ev['roc_auc']:.3f}",
            f"{brier:.3f}",
            f"{ev['tn']}/{ev['fp']}/{ev['fn']}/{ev['tp']}",
        ])

    t = Table(table_data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f8")]),
    ]))
    story.append(t)
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Global Permutation Importance (Top 4 Features per Model)", h2_style))
    imp_rows = [["Model", "Feature", "Mean ROC-AUC Drop", "Std"]]
    for name, m in models.items():
        imp = permutation_importance_table(m, X_test, y_test, n_repeats=15).head(4)
        for _, row in imp.iterrows():
            imp_rows.append([name, row["feature"], f"{row['importance_mean']:.4f}", f"{row['importance_std']:.4f}"])
    t2 = Table(imp_rows, repeatRows=1)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ]))
    story.append(t2)
    story.append(Spacer(1, 8))

    if robustness:
        story.append(Paragraph("5. Simulated Robustness Summary (Gaussian Noise, Test Set)", h2_style))
        rob_rows = [["Noise Sigma", "Model", "Accuracy", "Recall", "ROC-AUC", "Stability"]]
        for lvl in robustness["levels"]:
            if lvl["noise_level"] in (0.0, 0.2, 0.5):
                for name, m_res in lvl["models"].items():
                    rob_rows.append([
                        f"{lvl['noise_level']:.2f}",
                        name,
                        f"{m_res['accuracy']:.3f}",
                        f"{m_res['recall']:.3f}",
                        f"{m_res['roc_auc']:.3f}",
                        f"{m_res['prediction_stability']:.3f}",
                    ])
        t3 = Table(rob_rows, repeatRows=1)
        t3.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ]))
        story.append(t3)
        story.append(Spacer(1, 8))

    if efficiency:
        story.append(Paragraph("6. Model Efficiency Benchmarks (Measured)", h2_style))
        eff_rows = [["Model", "Size (KB)", "Single (ms)", "Batch (ms)", "Throughput (/s)", "Peak Mem (KB)"]]
        for r in efficiency["models"]:
            eff_rows.append([
                r["model"], str(r["serialized_size_kb"]), str(r["single_latency_median_ms"]),
                str(r["batch_latency_median_ms"]), str(r["throughput_samples_per_sec"]),
                str(r["peak_traced_memory_kb"]),
            ])
        t4 = Table(eff_rows, repeatRows=1)
        t4.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ]))
        story.append(t4)
        story.append(Spacer(1, 8))

    if drift:
        story.append(Paragraph("7. Baseline Covariate Drift (Train vs Held-Out Test)", h2_style))
        dr_rows = [["Feature", "PSI", "Status", "KS Stat", "KS p-value"]]
        for f in drift["features"]:
            dr_rows.append([f["feature"], str(f["psi"]), f["psi_status"], str(f["ks_statistic"]), str(f["ks_pvalue"])])
        t5 = Table(dr_rows, repeatRows=1)
        t5.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ]))
        story.append(t5)
        story.append(Spacer(1, 8))

    story.append(Paragraph("8. Limitations", h2_style))
    story.append(Paragraph(
        "768 records from a single demographic cohort (Pima women >= 21); no external validation; "
        "high imputed zero rates in Insulin (48.7%) and SkinThickness (29.6%); small test split (154); "
        "probabilities are model scores rather than clinically calibrated risks.",
        body,
    ))

    doc.build(story)
    return buf.getvalue()


def research_profile_untrained(state: dict) -> dict:
    """Return Research Profile documentation and live environment/Vision status before training."""
    import platform
    import sklearn
    import joblib
    from .vision.config import CHECKPOINT_PATH, EVAL_REPORT_PATH
    from .vision.dataset import dataset_status

    df = state.get("df")
    has_df = df is not None
    v_ds = dataset_status()
    v_ckpt_exists = CHECKPOINT_PATH.exists()
    v_eval_exists = EVAL_REPORT_PATH.exists()

    return {
        "status": "training_required" if has_df else "no_dataset",
        "disclaimer": DISCLAIMER,
        "experiment_id": None,
        "dataset_name": state.get("dataset_name"),
        "dataset_id": state.get("dataset_id"),
        "preprocessing_version": PREPROCESSING_VERSION,
        "trained_at_utc": None,
        "dataset_sha256": state.get("dataset_sha256"),
        "random_state": None,
        "test_size": None,
        "cv_folds": None,
        "n_train": 0,
        "n_test": 0,
        "n_records": int(len(df)) if has_df else 0,
        "data_quality": {},
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "models": {},
        "analyses": {
            "calibration": {"evidence_type": "pending", "models": {}},
            "robustness": {"evidence_type": "pending", "protocol": "Pending model training", "models": {}},
            "efficiency": {"evidence_type": "pending", "models": {}},
            "drift_baseline": {
                "evidence_type": "pending",
                "summary": {"overall_status": "pending", "n_significant_psi": 0, "n_moderate_psi": 0, "n_ks_shifted": 0, "max_psi": 0.0},
            },
            "vision_lab": {
                "evidence_type": "ready" if (v_ds.get("available") and v_ckpt_exists) else "pending",
                "dataset_present": bool(v_ds.get("available")),
                "checkpoint_present": v_ckpt_exists,
                "eval_report_present": v_eval_exists,
                "note": (
                    "APTOS 2019 dataset and EfficientNet-B0 checkpoint are not yet available; no vision metrics are fabricated."
                    if not (v_ds.get("available") and v_ckpt_exists)
                    else "APTOS 2019 dataset and EfficientNet-B0 checkpoint are available."
                ),
            },
        },
    }


def research_profile_data(state: dict) -> dict:
    """Build synchronized Research Profile payload from live state, experiment registry, and analytics."""
    report = state["report"]
    cache = state.setdefault("cache", {})
    ckey = ("research_profile", report["trained_at_utc"], report["dataset_sha256"])
    if ckey in cache:
        val = cache.pop(ckey)
        cache[ckey] = val
        return val

    from . import drift as drift_mod
    from . import efficiency as eff_mod
    from . import robustness as rob_mod
    from .vision.config import CHECKPOINT_PATH, EVAL_REPORT_PATH
    from .vision.dataset import dataset_status

    models = state["models"]
    X_train, X_test, y_test = state["X_train"], state["X_test"], state["y_test"]
    experiment_id = _make_experiment_id(report)

    cal = calibration_analysis(models, X_test, y_test, n_bins=8)
    cal_summary = {
        name: {"brier_score": round(v["brier_score"], 4), "n_bins": len(v["bins"])}
        for name, v in cal["models"].items()
    }

    rob = rob_mod.noise_perturbation_experiment(
        models, X_train, X_test, y_test, noise_levels=[0.0, 0.2], seeds=[42, 43]
    )
    rob_summary: dict[str, dict] = {}
    levels = rob.get("levels", [])
    l0 = next((lvl for lvl in levels if abs(lvl.get("noise_level", -1) - 0.0) < 1e-9), None)
    l2 = next((lvl for lvl in levels if abs(lvl.get("noise_level", -1) - 0.2) < 1e-9), None)
    for name in models:
        m0 = l0["models"].get(name) if l0 else None
        m2 = l2["models"].get(name) if l2 else None
        rob_summary[name] = {
            "baseline_roc_auc": m0.get("roc_auc") if m0 else None,
            "noise_0_2_roc_auc": m2.get("roc_auc") if m2 else None,
            "noise_0_2_stability": m2.get("prediction_stability") if m2 else None,
        }

    eff = eff_mod.benchmark_models(models, X_test, y_test, warmup_runs=2, single_runs=10, batch_runs=5)
    eff_summary = {
        r["model"]: {
            "pipeline_size_kb": r["serialized_size_kb"],
            "single_latency_median_ms": r["single_latency_median_ms"],
            "throughput_samples_per_sec": r["throughput_samples_per_sec"],
        }
        for r in eff.get("models", [])
    }

    dr = drift_mod.analyze_drift(
        X_train, X_test, f"Training Split (n={len(X_train)})", f"Held-out Test Split (n={len(X_test)})"
    )
    dr_sum = dr["summary"]
    n_sig_psi = int(dr_sum["significant_psi_features"])
    n_mod_psi = int(dr_sum["moderate_psi_features"])
    drift_summary = {
        "overall_status": "significant" if n_sig_psi > 0 else ("moderate" if n_mod_psi > 0 else "stable"),
        "n_significant_psi": n_sig_psi,
        "n_moderate_psi": n_mod_psi,
        "n_ks_shifted": int(dr_sum["ks_significant_features"]),
        "max_psi": max((f["psi"] for f in dr["features"] if f["psi"] is not None), default=0.0),
    }

    v_ds = dataset_status()
    v_ckpt_exists = CHECKPOINT_PATH.exists()
    v_eval_exists = EVAL_REPORT_PATH.exists()

    payload = {
        "status": "trained",
        "dataset_name": state.get("dataset_name"),
        "disclaimer": DISCLAIMER,
        "experiment_id": experiment_id,
        "preprocessing_version": PREPROCESSING_VERSION,
        "trained_at_utc": report["trained_at_utc"],
        "dataset_sha256": report["dataset_sha256"],
        "random_state": report["random_state"],
        "test_size": report["test_size"],
        "cv_folds": report["cv_folds"],
        "n_train": report["n_train"],
        "n_test": report["n_test"],
        "data_quality": report.get("data_quality", {}),
        "environment": report["environment"],
        "models": {
            name: {
                "best_params": rm["best_params"],
                "test_metrics": rm["test_metrics"],
                "cv_mean": rm["cv_mean"],
                "cv_std": rm["cv_std"],
            }
            for name, rm in report["models"].items()
        },
        "analyses": {
            "calibration": {"evidence_type": "measured", "models": cal_summary},
            "robustness": {
                "evidence_type": "simulated",
                "protocol": "Controlled Gaussian noise (std=0.20, 2 seeds) on held-out test copy",
                "models": rob_summary,
            },
            "efficiency": {"evidence_type": "measured", "models": eff_summary},
            "drift_baseline": {"evidence_type": "measured", "summary": drift_summary},
            "vision_lab": {
                "evidence_type": "ready" if (v_ds.get("exists") and v_ckpt_exists) else "pending",
                "dataset_present": bool(v_ds.get("exists")),
                "checkpoint_present": v_ckpt_exists,
                "eval_report_present": v_eval_exists,
                "note": (
                    "APTOS 2019 dataset and EfficientNet-B0 checkpoint are not yet available; no vision metrics are fabricated."
                    if not (v_ds.get("exists") and v_ckpt_exists)
                    else "APTOS 2019 dataset and EfficientNet-B0 checkpoint are available."
                ),
            },
        },
    }
    cache.pop(ckey, None)
    cache[ckey] = payload
    while len(cache) > 8:
        cache.pop(next(iter(cache)), None)
    return payload


def model_card_pdf(card: dict) -> bytes:
    """Render Model Card metadata as a structured PDF document."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = styles["Heading1"]
    h2_style = styles["Heading2"]
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9, leading=12)

    story = [
        Paragraph(f"{card['title']} — {card['model_version']}", title_style),
        Paragraph(f"Experiment ID: {card['experiment_id']} | Trained (UTC): {card['trained_at_utc']}", body),
        Paragraph(f"Dataset SHA-256: {card['training_dataset']['sha256']}", body),
        Spacer(1, 8),
        Paragraph(f"<b>Safety Notice:</b> {card['disclaimer']}", body),
        Spacer(1, 8),
        Paragraph("1. Purpose, Intended Use & Out-of-Scope", h2_style),
        Paragraph(f"<b>Purpose:</b> {card['model_purpose']}", body),
        Paragraph(f"<b>Intended Use:</b> {card['intended_use']}", body),
        Paragraph(f"<b>Out-of-Scope:</b> {card['out_of_scope_use']}", body),
        Spacer(1, 8),
        Paragraph("2. Training Dataset & Preprocessing", h2_style),
        Paragraph(
            f"{card['training_dataset']['name']} | Records: {card['training_dataset']['records']} "
            f"(Train: {card['training_dataset']['train_split']}, Test: {card['training_dataset']['test_split']}) | "
            f"Preprocessing: {card['preprocessing_details']['preprocessing_version']}",
            body,
        ),
        Spacer(1, 6),
        Paragraph("3. Held-Out Test & CV Performance (Measured)", h2_style),
    ]
    rows = [["Model", "CV AUC", "Test AUC", "Accuracy", "Precision", "Recall", "F1"]]
    for name, m in card["performance_metrics"].items():
        cv_str = f"{m['cv_roc_auc_mean']:.3f}" if m.get("cv_roc_auc_mean") is not None else "n/a"
        rows.append([
            name, cv_str, f"{m['roc_auc']:.3f}", f"{m['accuracy']:.3f}",
            f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f1']:.3f}",
        ])
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ]))
    story.append(t)
    story.append(Spacer(1, 8))
    story.append(Paragraph("4. Known Limitations & Ethical Considerations", h2_style))
    for lim in card["known_limitations"]:
        story.append(Paragraph(f"- {lim}", body))
    story.append(Spacer(1, 4))
    story.append(Paragraph(card["ethical_considerations"], body))
    doc.build(story)
    return buf.getvalue()


def research_profile_pdf(profile: dict) -> bytes:
    """Render Research Profile & Technical Contributions summary as PDF."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = styles["Heading1"]
    h2_style = styles["Heading2"]
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9, leading=12)

    story = [
        Paragraph("DiaPredict — Research Profile & Technical Contributions", title_style),
        Paragraph(
            f"Experiment ID: {profile['experiment_id']} | Preprocessing: {profile['preprocessing_version']} | "
            f"Seed: {profile['random_state']} | Split: {profile['n_train']}/{profile['n_test']}",
            body,
        ),
        Paragraph(f"Dataset SHA-256: {profile['dataset_sha256']}", body),
        Spacer(1, 8),
        Paragraph(f"<b>Safety Notice:</b> {profile['disclaimer']}", body),
        Spacer(1, 8),
        Paragraph("1. Tabular Model Evaluation (Measured)", h2_style),
    ]
    rows = [["Model", "CV AUC (mean±std)", "Test AUC", "Recall", "Precision", "F1"]]
    for name, m in profile["models"].items():
        tm = m["test_metrics"]
        cv_m = m["cv_mean"].get("roc_auc") if isinstance(m["cv_mean"], dict) else m["cv_mean"]
        cv_s = m["cv_std"].get("roc_auc") if isinstance(m["cv_std"], dict) else m["cv_std"]
        cv_str = f"{float(cv_m):.3f} ± {float(cv_s or 0):.3f}" if cv_m is not None else "n/a"
        rows.append([
            name,
            cv_str,
            f"{tm['roc_auc']:.3f}",
            f"{tm['recall']:.3f}",
            f"{tm['precision']:.3f}",
            f"{tm['f1']:.3f}",
        ])
    t = Table(rows, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ]))
    story.append(t)
    story.append(Spacer(1, 8))

    analyses = profile["analyses"]
    story.append(Paragraph("2. Calibration, Efficiency & Drift (Measured) vs Robustness (Simulated)", h2_style))
    arows = [["Model", "Brier (Measured)", "Latency ms (Measured)", "Noise 0.2 AUC (Simulated)"]]
    for name in profile["models"]:
        brier = analyses["calibration"]["models"].get(name, {}).get("brier_score", "n/a")
        lat = analyses["efficiency"]["models"].get(name, {}).get("single_latency_median_ms", "n/a")
        r_auc = analyses["robustness"]["models"].get(name, {}).get("noise_0_2_roc_auc", "n/a")
        arows.append([name, str(brier), str(lat), str(r_auc)])
    t2 = Table(arows, repeatRows=1)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
    ]))
    story.append(t2)
    story.append(Spacer(1, 8))

    v = analyses["vision_lab"]
    story.append(Paragraph(f"3. Vision Lab Status ({v['evidence_type'].upper()})", h2_style))
    story.append(Paragraph(v["note"], body))
    doc.build(story)
    return buf.getvalue()
