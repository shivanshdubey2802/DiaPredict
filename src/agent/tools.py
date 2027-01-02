"""Callable research tools for DiaPredict's specialized agents.

Every tool operates strictly on actual loaded datasets, trained models, and
saved experiment artifacts. Tools validate prerequisites and never fabricate results.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from src import explainability as xai, experiments, research
from src.config import FEATURES, TARGET, ZERO_INVALID
from src.evaluate import evaluate_model
from src.predict import predict_one
from src.preprocessing import data_quality_report
from src.vision.config import CHECKPOINT_PATH, EVAL_REPORT_PATH
from src.vision.dataset import dataset_status

AGENT_CATALOG = [
    {
        "agent": "Dataset Analysis Agent",
        "tools": ["inspect_dataset_schema", "analyze_missing_values", "get_dataset_summary"],
        "description": "Audits active dataset schema, dtypes, invalid zeros, IQR outliers, duplicates, and class imbalance.",
    },
    {
        "agent": "Model Evaluation Agent",
        "tools": ["compare_models", "get_cv_results", "analyze_confusion_tradeoffs"],
        "description": "Retrieves live test metrics, 5-fold CV results, and precision/recall/FN/FP trade-offs.",
    },
    {
        "agent": "Explainability Agent",
        "tools": ["get_feature_importance", "get_calibration_uncertainty", "explain_individual_prediction"],
        "description": "Retrieves permutation importance, calibration/uncertainty stats, individual Shapley explanations, and what-if sensitivity (non-causal).",
    },
    {
        "agent": "Research Experiment Agent",
        "tools": ["list_historical_experiments", "compare_historical_experiments", "suggest_next_experiments"],
        "description": "Reads saved experiment records, compares historical runs, and suggests next experiments without executing them.",
    },
    {
        "agent": "Computer Vision Research Agent",
        "tools": ["check_vision_status", "get_vision_evaluation"],
        "description": "Inspects APTOS 2019 availability, EfficientNet-B0 checkpoint, and held-out CV metrics.",
    },
    {
        "agent": "Research Reporting Agent",
        "tools": [
            "compile_experiment_summary",
            "generate_structured_report",
            "get_report_export_links",
            "log_isolated_experiment",
        ],
        "description": "Compiles grounded research reports, provides export links, and runs isolated experiments when explicitly authorized.",
    },
]


def _require_active_df(assets: dict):
    df = assets.get("df")
    if df is None:
        raise ValueError("No active dataset is loaded. Upload a CSV or load the sample dataset in Dataset Explorer.")
    feats = list(assets.get("features") or FEATURES)
    target = assets.get("target") or TARGET
    return df, feats, target


def _require_active_models(assets: dict):
    df, feats, target = _require_active_df(assets)
    models = assets.get("models")
    rep = assets.get("report")
    if not models or not rep or rep.get("dataset_sha256") != assets.get("dataset_sha256"):
        raise ValueError(
            f"No trained models exist for the active dataset '{assets.get('dataset_name')}' "
            f"({assets.get('dataset_id')}). Train models first."
        )
    return df, feats, target, models, rep


def inspect_dataset_schema(assets: dict) -> dict[str, Any]:
    df, feats, target = _require_active_df(assets)
    q = data_quality_report(df, features=feats, target=target)
    return {
        "dataset_id": assets.get("dataset_id"),
        "dataset_name": assets.get("dataset_name"),
        "n_rows": q["n_rows"],
        "n_cols": q["n_cols"],
        "features": feats,
        "target": target,
        "dtypes": q["dtypes"],
        "dataset_sha256": assets.get("dataset_sha256"),
    }


def analyze_missing_values(assets: dict) -> dict[str, Any]:
    df, feats, target = _require_active_df(assets)
    q = data_quality_report(df, features=feats, target=target)
    outliers: dict[str, int] = {}
    num_df = df[feats].copy()
    for col in feats:
        if col in ZERO_INVALID:
            num_df[col] = num_df[col].replace(0, np.nan)
    q1_all = num_df.quantile(0.25)
    q3_all = num_df.quantile(0.75)
    for col in feats:
        s = num_df[col].dropna()
        if len(s) >= 4:
            q1, q3 = float(q1_all[col]), float(q3_all[col])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outliers[col] = int(((s < lo) | (s > hi)).sum())
        else:
            outliers[col] = 0
    return {
        "dataset_id": assets.get("dataset_id"),
        "explicit_nan_total": sum(q["missing_values"].values()),
        "missing_by_column": q["missing_values"],
        "invalid_zero_counts": q["invalid_zero_counts"],
        "valid_zero_counts": q["valid_zero_counts"],
        "iqr_outlier_counts": outliers,
        "duplicate_rows": q["duplicate_rows"],
        "note": "Pregnancies=0 is valid and preserved; invalid zeros in physiological columns are imputed from training medians.",
    }


def get_dataset_summary(assets: dict) -> dict[str, Any]:
    df, feats, target = _require_active_df(assets)
    total = int(len(df))
    n_pos = int((df[target] == 1).sum())
    n_neg = int((df[target] == 0).sum())
    imbalance_ratio = round(max(n_pos, n_neg) / max(min(n_pos, n_neg), 1), 2)
    means = {}
    for col in feats[:5]:
        s = df[col].replace(0, np.nan) if col in ZERO_INVALID else df[col]
        means[col] = round(float(s.mean()), 2) if not s.dropna().empty else None
    return {
        "dataset_id": assets.get("dataset_id"),
        "dataset_name": assets.get("dataset_name"),
        "total": total,
        "positive": n_pos,
        "negative": n_neg,
        "positive_pct": round(100.0 * n_pos / max(total, 1), 2),
        "class_imbalance_ratio": imbalance_ratio,
        "feature_means_valid": means,
    }


def compare_models(assets: dict, threshold: float = 0.5) -> dict[str, Any]:
    _, _, _, models, rep = _require_active_models(assets)
    X_test, y_test = assets["X_test"], assets["y_test"]
    if abs(threshold - 0.5) < 1e-9 and all("test_metrics" in rm for rm in rep.get("models", {}).values()):
        rows = {name: dict(rm["test_metrics"]) for name, rm in rep["models"].items()}
    else:
        rows = {name: evaluate_model(m, X_test, y_test, threshold=threshold) for name, m in models.items()}
    best_auc = max(rows, key=lambda k: rows[k]["roc_auc"])
    best_rec = max(rows, key=lambda k: rows[k]["recall"])
    return {
        "dataset_id": assets.get("dataset_id"),
        "threshold": threshold,
        "n_test": len(X_test),
        "best_by_roc_auc": best_auc,
        "best_by_recall": best_rec,
        "metrics": rows,
        "trained_at_utc": rep["trained_at_utc"],
    }


def get_cv_results(assets: dict) -> dict[str, Any]:
    _, _, _, _, rep = _require_active_models(assets)
    return {
        "cv_folds": rep["cv_folds"],
        "random_state": rep["random_state"],
        "models": {
            name: {
                "best_params": rm["best_params"],
                "cv_mean": rm["cv_mean"],
                "cv_std": rm["cv_std"],
            }
            for name, rm in rep["models"].items()
        },
    }


def analyze_confusion_tradeoffs(assets: dict, threshold: float = 0.5) -> dict[str, Any]:
    _, _, _, models, rep = _require_active_models(assets)
    X_test, y_test = assets["X_test"], assets["y_test"]
    out = {}
    use_cached = abs(threshold - 0.5) < 1e-9 and all("test_metrics" in rm for rm in rep.get("models", {}).values())
    for name, m in models.items():
        ev = rep["models"][name]["test_metrics"] if use_cached else evaluate_model(m, X_test, y_test, threshold=threshold)
        out[name] = {
            "tn": ev["tn"],
            "fp": ev["fp"],
            "fn": ev["fn"],
            "tp": ev["tp"],
            "recall": round(ev["recall"], 4),
            "precision": round(ev["precision"], 4),
            "specificity": round(ev["specificity"], 4),
        }
    return {"threshold": threshold, "confusion": out}


def get_feature_importance(assets: dict, n_repeats: int = 10) -> dict[str, Any]:
    _, _, _, models, report = _require_active_models(assets)
    cache = assets.setdefault("cache", {})
    comp_key = ("xai_global_comp", report["trained_at_utc"], report["dataset_sha256"], n_repeats)
    if comp_key in cache:
        per_model = cache[comp_key]["per_model"]
        source = "cached"
    else:
        comp = xai.importance_comparison(models, assets["X_test"], assets["y_test"], n_repeats=n_repeats)
        per_model = {
            m: comp[comp["model"] == m][["feature", "importance_mean", "importance_std"]]
            .sort_values("importance_mean", ascending=False)
            .to_dict(orient="records")
            for m in models
        }
        cache.pop(comp_key, None)
        cache[comp_key] = {"per_model": per_model}
        while len(cache) > 8:
            cache.pop(next(iter(cache)), None)
        source = "computed_live"
    return {
        "source": source,
        "n_repeats": n_repeats,
        "top_features_per_model": {k: v[:4] for k, v in per_model.items()},
        "causation_note": "Permutation importance reflects model reliance on held-out test data, not biological causation.",
    }


def get_calibration_uncertainty(assets: dict) -> dict[str, Any]:
    _, _, _, models, _ = _require_active_models(assets)
    cal = research.calibration_analysis(models, assets["X_test"], assets["y_test"], n_bins=8)
    unc = research.uncertainty_analysis(models, assets["X_test"], assets["y_test"], uncertainty_band=0.10)
    return {
        "brier_scores": {k: round(v["brier_score"], 4) for k, v in cal["models"].items()},
        "uncertain_counts": {k: v["uncertain_count"] for k, v in unc["models"].items()},
        "cross_model_disagreement_count": unc["cross_model_disagreement_count"],
    }


def explain_individual_prediction(
    assets: dict,
    model_name: str | None = None,
    record_pos: int = 0,
) -> dict[str, Any]:
    """Explain an actual held-out test record with Shapley attributions and what-if sensitivity."""
    _, feats, _, models, _ = _require_active_models(assets)
    X_test, y_test = assets["X_test"], assets["y_test"]
    if model_name is None or model_name not in models:
        model_name = "Random Forest" if "Random Forest" in models else next(iter(models))

    pos = max(0, min(record_pos, len(X_test) - 1))
    row = X_test.iloc[pos]
    test_idx = int(X_test.index[pos])
    actual_outcome = int(y_test.iloc[pos])
    raw_values = {f: float(row[f]) for f in feats}
    ranges = assets["ranges"]

    pred = predict_one(models[model_name], raw_values, threshold=0.5, ranges=ranges)
    ref = xai.reference_values(ranges)
    if len(feats) <= 10:
        shap = research.exact_shapley_values(models[model_name], raw_values, ref, ranges=ranges)
        top_contribs = shap["contributions"][:4]
        method = shap["method"]
        base_val = round(float(shap["base_value"]), 4)
    else:
        eff = xai.local_effects(models[model_name], raw_values, ref, ranges=ranges)
        top_contribs = eff[:4]
        method = "Single-feature marginal ablation relative to training medians"
        base_val = None

    top_feat = top_contribs[0]["feature"] if top_contribs else feats[0]
    what_if = xai.what_if_curve(models[model_name], raw_values, top_feat, ranges, n_points=5)
    has_wi = not what_if.empty

    return {
        "test_index": test_idx,
        "actual_outcome": actual_outcome,
        "model_name": model_name,
        "predicted_probability": round(float(pred["probability"]), 4),
        "predicted_label": int(pred["prediction"]),
        "explanation_method": method,
        "base_value": base_val,
        "top_contributions": top_contribs,
        "what_if_feature": top_feat,
        "what_if_range_summary": {
            "min_val": float(what_if["x"].iloc[0]) if has_wi else None,
            "min_prob": round(float(what_if["probability"].iloc[0]), 4) if has_wi else None,
            "max_val": float(what_if["x"].iloc[-1]) if has_wi else None,
            "max_prob": round(float(what_if["probability"].iloc[-1]), 4) if has_wi else None,
        },
        "causation_note": "Local attributions and what-if curves describe model sensitivity, not medical causation or treatment advice.",
    }


def list_historical_experiments(_assets: dict) -> dict[str, Any]:
    exps = experiments.load_experiments()
    return {
        "total_experiments": len(exps),
        "experiments": [
            {
                "experiment_id": e.get("experiment_id"),
                "timestamp_utc": e.get("timestamp_utc"),
                "random_state": e.get("random_state"),
                "fast_mode": e.get("fast_mode"),
                "dataset_sha256": str(e.get("dataset_sha256", ""))[:12],
                "preprocessing_version": e.get("preprocessing_version"),
            }
            for e in exps[:10]
        ],
    }


def compare_historical_experiments(_assets: dict) -> dict[str, Any]:
    exps = experiments.load_experiments()
    if len(exps) < 2:
        return {
            "comparable": False,
            "total_experiments": len(exps),
            "note": "Fewer than 2 historical experiments are logged; returning latest experiment only.",
            "latest_experiment": exps[0] if exps else None,
        }
    ids = [exps[0]["experiment_id"], exps[1]["experiment_id"]]
    comp = experiments.compare_experiments(ids[0], ids[1])
    return {
        "comparable": True,
        "compared_ids": ids,
        "comparison": comp,
        "note": "Metric deltas are descriptive observations across logged runs, not statistical significance tests.",
    }


def suggest_next_experiments(assets: dict) -> dict[str, Any]:
    exps = experiments.load_experiments()
    ds_status = "ready" if assets.get("df") is not None else "no_dataset"
    return {
        "executed": False,
        "dataset_status": ds_status,
        "logged_experiments_count": len(exps),
        "suggestions": [
            {
                "title": "Repeated-Seed Stability Check",
                "rationale": "Test seeds 42, 43, 44 on the 154-sample test split to quantify variance across splits.",
                "requires_approval": True,
            },
            {
                "title": "Isotonic Calibration Comparison",
                "rationale": "Compare isotonic vs. Platt sigmoid calibration on Brier score for SVM and Random Forest.",
                "requires_approval": True,
            },
            {
                "title": "External Cohort Validation",
                "rationale": "Evaluate trained pipelines on an external multi-center cohort using Data Drift Lab + labeled evaluation.",
                "requires_approval": False,
            },
        ],
        "note": "Suggestions are advisory only and are never executed automatically without explicit user approval.",
    }


def check_vision_status(_assets: dict) -> dict[str, Any]:
    import importlib.util
    import os

    has_tv = importlib.util.find_spec("torchvision") is not None
    ds = dataset_status()
    ckpt = CHECKPOINT_PATH.exists()
    is_render = os.getenv("RENDER", "").lower() == "true"
    allow_render = os.getenv("ALLOW_RENDER_VISION_INFERENCE", "0") == "1"
    render_limited = is_render and not allow_render

    training_mode = None
    if EVAL_REPORT_PATH.exists():
        try:
            ev = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            if ev.get("smoke_test"):
                training_mode = "smoke_test"
            elif ev.get("cpu_lite"):
                training_mode = "cpu_lite"
            else:
                training_mode = "full"
        except Exception:
            pass

    dataset_validated = bool(ds.get("validation_passed"))
    inference_ready = bool(ckpt and has_tv and not render_limited)
    if not dataset_validated and not ckpt:
        v_status = "dataset_unavailable"
    elif render_limited:
        v_status = "inference_unavailable_render_memory_limit"
    elif ckpt and has_tv and dataset_validated:
        v_status = "ready"
    elif ckpt and has_tv:
        v_status = "checkpoint_loaded_dataset_unavailable"
    else:
        v_status = "pending_dataset_and_training"

    return {
        "dataset_available": ds["available"],
        "dataset_validated": dataset_validated,
        "checkpoint_exists": ckpt,
        "training_mode": training_mode,
        "torchvision_installed": has_tv,
        "render_memory_limited": render_limited,
        "inference_ready": inference_ready,
        "status": v_status,
    }


def get_vision_evaluation(_assets: dict) -> dict[str, Any]:
    if not EVAL_REPORT_PATH.exists():
        return {
            "status": "pending",
            "message": "No trained EfficientNet-B0 evaluation report exists yet. Grad-CAM and test metrics are pending APTOS 2019 training.",
        }
    return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))


def compile_experiment_summary(assets: dict) -> dict[str, Any]:
    exps = experiments.load_experiments()
    latest = exps[0] if exps else {}
    return {
        "active_dataset_id": assets.get("dataset_id"),
        "active_dataset_name": assets.get("dataset_name"),
        "total_logged_experiments": len(exps),
        "latest_experiment_id": latest.get("experiment_id"),
        "timestamp_utc": latest.get("timestamp_utc"),
        "random_state": latest.get("random_state"),
        "dataset_sha256": latest.get("dataset_sha256"),
        "split": latest.get("split"),
    }


def generate_structured_report(assets: dict) -> dict[str, Any]:
    """Generate a grounded research report from active dataset/models or the latest saved experiment."""
    has_active = bool(
        assets.get("df") is not None
        and assets.get("models")
        and assets.get("report")
        and assets["report"].get("dataset_sha256") == assets.get("dataset_sha256")
    )

    if has_active:
        df, feats, target, models, rep = _require_active_models(assets)
        X_test, y_test = assets["X_test"], assets["y_test"]
        use_cached = all("test_metrics" in rm for rm in rep.get("models", {}).values())
        evals = {
            name: (rep["models"][name]["test_metrics"] if use_cached else evaluate_model(m, X_test, y_test, threshold=0.5))
            for name, m in models.items()
        }
        best_model = max(evals, key=lambda k: evals[k]["roc_auc"])
        exp_id = experiments._make_experiment_id(rep)
        ds_name = assets.get("dataset_name") or "active_dataset"
        ds_id = assets.get("dataset_id")
        header_line = f"- **Dataset ID:** `{ds_id}` (`{len(df)}` rows, `{len(feats)}` features, target `{target}`)"
        split_line = f"- **Experiment ID:** `{exp_id}` (seed={rep['random_state']}, split={rep['n_train']}/{rep['n_test']}, CV={rep['cv_folds']}-fold)"
        source_label = "Active In-Memory Dataset & Trained Models"
    else:
        exps = experiments.load_experiments()
        if not exps:
            raise ValueError(
                "No active trained models are loaded and no saved experiments exist in models/experiments.json. "
                "Load a dataset and train models in Dataset Explorer / Research Overview first."
            )
        latest = exps[0]
        exp_models = latest.get("models") or {}
        evals = {
            name: m_info["test_metrics"]
            for name, m_info in exp_models.items()
            if isinstance(m_info, dict) and isinstance(m_info.get("test_metrics"), dict)
        }
        if not evals:
            raise ValueError(
                f"Latest saved experiment '{latest.get('experiment_id')}' contains no held-out test_metrics."
            )
        best_model = max(evals, key=lambda k: evals[k].get("roc_auc", 0.0))
        exp_id = latest.get("experiment_id", "unknown")
        ds_sha = str(latest.get("dataset_sha256", ""))[:12]
        split_info = latest.get("split") or {}
        ds_name = f"Saved Experiment ({exp_id})"
        ds_id = None
        header_line = f"- **Dataset SHA-256:** `{ds_sha}...` (from Saved Experiment Registry; no active dataset in RAM)"
        split_line = (
            f"- **Experiment ID:** `{exp_id}` (seed={latest.get('random_state')}, "
            f"split={split_info.get('n_train')}/{split_info.get('n_test')}, CV={split_info.get('cv_folds')}-fold)"
        )
        source_label = "Saved Experiment Registry (models/experiments.json)"

    lines = [
        f"# DiaPredict Research Report — {ds_name}",
        f"- **Source:** {source_label}",
        header_line,
        split_line,
        "",
        "## Model Evaluation (Held-Out Test Set, Threshold = 0.50)",
    ]
    for name, ev in evals.items():
        lines.append(
            f"- **{name}**: ROC-AUC={ev['roc_auc']:.3f}, Recall={ev['recall']:.3f}, "
            f"Precision={ev['precision']:.3f}, F1={ev['f1']:.3f}, Accuracy={ev['accuracy']:.3f}"
        )
    lines.extend([
        "",
        f"## Best Model by ROC-AUC: {best_model} ({evals[best_model]['roc_auc']:.3f})",
        "",
        "## Limitations & Future Work",
        "- Single-cohort tabular study without external clinical validation.",
        "- Feature importance and Shapley values reflect model reliance, not medical causation.",
        "- Future work: external dataset validation, conformal uncertainty intervals, and multi-center drift auditing.",
    ])

    return {
        "title": f"DiaPredict Research Report ({ds_name})",
        "source": source_label,
        "dataset_id": ds_id,
        "experiment_id": exp_id,
        "best_model": best_model,
        "metrics": evals,
        "markdown": "\n".join(lines),
        "export_links": get_report_export_links(assets),
    }


def get_report_export_links(_assets: dict) -> dict[str, Any]:
    return {
        "csv_report": "/api/report/export?format=csv",
        "pdf_report": "/api/report/export?format=pdf",
        "model_card_pdf": "/api/model-card/export?format=pdf",
        "research_profile_pdf": "/api/research-profile/export?format=pdf",
        "experiments_json": "/api/experiments/export",
    }


def log_isolated_experiment(_assets: dict) -> dict[str, Any]:
    """State-changing tool: runs an isolated fast experiment without overwriting production models."""
    rec = experiments.run_logged_experiment(seed=42, fast_mode=True, confirm_overwrite=False)
    return {
        "experiment_id": rec["experiment_id"],
        "timestamp_utc": rec["timestamp_utc"],
        "random_state": rec["random_state"],
        "artifact_references": rec["artifact_references"],
    }


TOOL_REGISTRY = {
    "inspect_dataset_schema": ("Dataset Analysis Agent", "read_only", inspect_dataset_schema),
    "analyze_missing_values": ("Dataset Analysis Agent", "read_only", analyze_missing_values),
    "get_dataset_summary": ("Dataset Analysis Agent", "read_only", get_dataset_summary),
    "compare_models": ("Model Evaluation Agent", "read_only", compare_models),
    "get_cv_results": ("Model Evaluation Agent", "read_only", get_cv_results),
    "analyze_confusion_tradeoffs": ("Model Evaluation Agent", "read_only", analyze_confusion_tradeoffs),
    "get_feature_importance": ("Explainability Agent", "read_only", get_feature_importance),
    "get_calibration_uncertainty": ("Explainability Agent", "read_only", get_calibration_uncertainty),
    "explain_individual_prediction": ("Explainability Agent", "read_only", explain_individual_prediction),
    "list_historical_experiments": ("Research Experiment Agent", "read_only", list_historical_experiments),
    "compare_historical_experiments": ("Research Experiment Agent", "read_only", compare_historical_experiments),
    "suggest_next_experiments": ("Research Experiment Agent", "read_only", suggest_next_experiments),
    "check_vision_status": ("Computer Vision Research Agent", "read_only", check_vision_status),
    "get_vision_evaluation": ("Computer Vision Research Agent", "read_only", get_vision_evaluation),
    "compile_experiment_summary": ("Research Reporting Agent", "read_only", compile_experiment_summary),
    "generate_structured_report": ("Research Reporting Agent", "read_only", generate_structured_report),
    "get_report_export_links": ("Research Reporting Agent", "read_only", get_report_export_links),
    "log_isolated_experiment": ("Research Reporting Agent", "state_changing", log_isolated_experiment),
}
