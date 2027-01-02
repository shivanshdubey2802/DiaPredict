"""FastAPI REST API routes for DiaPredict."""
from __future__ import annotations

import gc
import math
import threading
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from src import analytics, brfss, drift, efficiency, experiments, explainability as xai, research, robustness
from src.config import CV_FOLDS, DATA_PATH, DISCLAIMER, FEATURES, MODEL_FILES, OUTCOME_LABELS, PROJECT_ROOT, RANDOM_STATE, TARGET, ZERO_INVALID
from src.evaluate import comparison_table, evaluate_model, roc_points
from src.predict import FEATURE_SPECS, InputValidationError, load_all_models, predict_all, predict_one
from src.preprocessing import (
    data_quality_report, dataset_sha256, feature_ranges, load_data, split_data, validate_uploaded_csv,
)
from src.train import models_are_usable, read_training_report, train_all

from .schemas import LocalExplainRequest, PredictRequest

router = APIRouter(prefix="/api", tags=["diapredict"])
_TRAIN_LOCK = threading.Lock()
_XAI_GLOBAL_LOCK = threading.Lock()
_XAI_LOCAL_LOCK = threading.Lock()
_ANALYTICS_LOCK = threading.Lock()
_EVAL_LOCK = threading.Lock()
_ROBUSTNESS_LOCK = threading.Lock()
_EFFICIENCY_LOCK = threading.Lock()
_PROFILE_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 8


def _cache_get(cache: dict, key):
    """Retrieve a cached payload and refresh its LRU position."""
    with _CACHE_LOCK:
        if key not in cache:
            return None
        val = cache.pop(key)
        cache[key] = val
        return val


def _cache_set(cache: dict, key, value, max_entries: int = _MAX_CACHE_ENTRIES) -> None:
    """Store a payload in the bounded LRU cache and trigger GC."""
    with _CACHE_LOCK:
        cache.pop(key, None)
        cache[key] = value
        while len(cache) > max_entries:
            oldest = next(iter(cache))
            cache.pop(oldest, None)
    gc.collect()


def _state(request: Request) -> dict:
    return request.app.state.assets


def _models_match_active_dataset(s: dict) -> bool:
    return bool(
        s.get("df") is not None
        and s.get("models")
        and s.get("report")
        and s["report"].get("dataset_sha256") == s.get("dataset_sha256")
    )


def _dataset_status_payload(s: dict) -> dict:
    df = s.get("df")
    if df is None:
        return {
            "status": "no_dataset",
            "dataset_id": None,
            "dataset_name": None,
            "dataset_sha256": None,
            "source_file": None,
            "is_sample": False,
            "n_rows": 0,
            "n_features": 0,
            "features": [],
            "target": None,
            "models_match_dataset": False,
            "trained_at_utc": None,
            "uploaded_at_utc": None,
            "activated_at_utc": None,
        }
    matched = _models_match_active_dataset(s)
    return {
        "status": "trained" if matched else "training_required",
        "dataset_id": s.get("dataset_id"),
        "dataset_name": s.get("dataset_name"),
        "dataset_sha256": s.get("dataset_sha256"),
        "source_file": s.get("source_file"),
        "is_sample": bool(s.get("is_sample")),
        "n_rows": int(len(df)),
        "n_features": int(len(s.get("features") or [])),
        "features": list(s.get("features") or []),
        "target": s.get("target") or TARGET,
        "models_match_dataset": matched,
        "trained_at_utc": s["report"]["trained_at_utc"] if matched and s.get("report") else None,
        "uploaded_at_utc": s.get("uploaded_at_utc"),
        "activated_at_utc": s.get("activated_at_utc"),
    }


def _require_dataset(s: dict) -> pd.DataFrame:
    if s.get("df") is None:
        raise HTTPException(
            status_code=409,
            detail="No active dataset is loaded. Upload a CSV dataset or load the sample dataset in Dataset Explorer.",
        )
    return s["df"]


def _require_trained_models(s: dict) -> dict:
    _require_dataset(s)
    if not _models_match_active_dataset(s):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Models have not been trained on the active dataset "
                f"'{s.get('dataset_name')}' ({s.get('dataset_id')}). "
                "Train models in Dataset Explorer or Research Overview first."
            ),
        )
    return s


def _require_pima_schema(s: dict, feature_name: str) -> dict:
    _require_trained_models(s)
    feats = list(s.get("features") or [])
    if feats != list(FEATURES):
        raise HTTPException(
            status_code=409,
            detail=(
                f"{feature_name} requires the 8-feature Pima clinical schema "
                f"({', '.join(FEATURES)}), but '{s.get('dataset_name')}' has {len(feats)} features. "
                "Load and train the Pima dataset in Dataset Explorer to use this feature."
            ),
        )
    return s


def _clean_float(v):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return float(v)


def _histogram_bins(df: pd.DataFrame, column: str, nbins: int = 24, target: str = TARGET) -> list[dict]:
    if column in ZERO_INVALID:
        clean = df.assign(**{column: df[column].replace(0, np.nan)}).dropna(subset=[column])
    else:
        clean = df.dropna(subset=[column])
    vals = clean[column].to_numpy(dtype=float)
    if len(vals) == 0:
        return []
    lo_all, hi_all = float(vals.min()), float(vals.max())
    if lo_all == hi_all:
        hi_all = lo_all + 1.0
    edges = np.linspace(lo_all, hi_all, nbins + 1)
    neg_vals = clean.loc[clean[target] == 0, column].to_numpy(dtype=float)
    pos_vals = clean.loc[clean[target] == 1, column].to_numpy(dtype=float)
    neg_counts, _ = np.histogram(neg_vals, bins=edges)
    pos_counts, _ = np.histogram(pos_vals, bins=edges)
    bins = []
    for i in range(nbins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        bins.append({
            "bin_label": f"{lo:.0f}-{hi:.0f}" if hi - lo >= 2 else f"{lo:.2f}-{hi:.2f}",
            "bin_start": lo,
            "bin_end": hi,
            "negative": int(neg_counts[i]),
            "positive": int(pos_counts[i]),
        })
    return bins


@router.get("/health")
def health(request: Request):
    s = _state(request)
    matched = _models_match_active_dataset(s)
    return {
        "status": "ok",
        "dataset_status": _dataset_status_payload(s)["status"],
        "models": list(s["models"].keys()) if matched else [],
        "trained_at_utc": s["report"]["trained_at_utc"] if matched and s.get("report") else None,
        "n_records": len(s["df"]) if s.get("df") is not None else 0,
    }


@router.get("/ready")
def readiness(request: Request):
    """Report backend readiness distinguishing starting, ready, training_required, and unavailable."""
    startup_phase = getattr(request.app.state, "startup_phase", "ready")
    s = getattr(request.app.state, "assets", None)
    if startup_phase == "unavailable" or s is None:
        return {
            "state": "unavailable",
            "startup_phase": startup_phase,
            "backend_reachable": True,
            "dataset_loaded": False,
            "dataset_id": None,
            "dataset_name": None,
            "models_trained": False,
            "models": [],
            "trained_at_utc": None,
        }
    matched = _models_match_active_dataset(s)
    if startup_phase == "starting":
        state = "starting"
    elif matched:
        state = "ready"
    else:
        state = "training_required"
    return {
        "state": state,
        "startup_phase": startup_phase,
        "backend_reachable": True,
        "dataset_loaded": s.get("df") is not None,
        "dataset_id": s.get("dataset_id"),
        "dataset_name": s.get("dataset_name"),
        "models_trained": matched,
        "models": list(s["models"].keys()) if matched else [],
        "trained_at_utc": s["report"]["trained_at_utc"] if matched and s.get("report") else None,
    }


@router.get("/dataset/status")
def get_dataset_status(request: Request):
    return _dataset_status_payload(_state(request))


@router.post("/dataset/upload")
async def upload_dataset(
    request: Request,
    file: UploadFile = File(...),
    target_column: str = Form(TARGET),
):
    s = _state(request)
    raw = await file.read()
    try:
        parsed = validate_uploaded_csv(raw, file.filename or "uploaded.csv", target_column=target_column.strip() or TARGET)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    s["df"] = parsed["df"]
    s["dataset_id"] = parsed["dataset_id"]
    s["dataset_name"] = parsed["dataset_name"]
    s["source_file"] = f"uploaded:{parsed['dataset_name']}"
    s["dataset_sha256"] = parsed["sha256"]
    s["features"] = parsed["features"]
    s["target"] = parsed["target"]
    now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    s["is_sample"] = False
    s["uploaded_at_utc"] = now_utc
    s["activated_at_utc"] = now_utc
    s["ranges"] = feature_ranges(parsed["df"], features=parsed["features"])

    # Invalidate stale models, splits, and caches from any previous dataset
    s["models"] = {}
    s["report"] = None
    s["X_train"] = None
    s["X_test"] = None
    s["y_train"] = None
    s["y_test"] = None
    s["cache"] = {}
    return _dataset_status_payload(s)


@router.post("/dataset/clear")
def clear_dataset(request: Request):
    s = _state(request)
    s["df"] = None
    s["dataset_id"] = None
    s["dataset_name"] = None
    s["source_file"] = None
    s["dataset_sha256"] = None
    s["features"] = []
    s["target"] = TARGET
    s["is_sample"] = False
    s["uploaded_at_utc"] = None
    s["activated_at_utc"] = None
    s["ranges"] = {}
    s["models"] = {}
    s["report"] = None
    s["X_train"] = None
    s["X_test"] = None
    s["y_train"] = None
    s["y_test"] = None
    s["cache"] = {}
    return _dataset_status_payload(s)


@router.post("/dataset/load-sample")
def load_sample_dataset(request: Request):
    s = _state(request)
    df = load_data()
    ds_sha = dataset_sha256()
    s["df"] = df
    s["dataset_id"] = f"ds-{ds_sha[:12]}"
    s["dataset_name"] = "Pima Indians Diabetes Database (NIDDK)"
    s["source_file"] = str(DATA_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/")
    s["dataset_sha256"] = ds_sha
    s["features"] = list(FEATURES)
    s["target"] = TARGET
    s["is_sample"] = True
    s["uploaded_at_utc"] = None
    s["activated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    s["ranges"] = feature_ranges(df, features=list(FEATURES))
    s["cache"] = {}

    if models_are_usable():
        rep = read_training_report()
        if rep.get("dataset_sha256") == ds_sha:
            X_train, X_test, y_train, y_test = split_data(df, features=list(FEATURES), target=TARGET)
            s["models"] = load_all_models()
            s["report"] = rep
            s["X_train"] = X_train
            s["X_test"] = X_test
            s["y_train"] = y_train
            s["y_test"] = y_test
            return _dataset_status_payload(s)

    s["models"] = {}
    s["report"] = None
    s["X_train"] = None
    s["X_test"] = None
    s["y_train"] = None
    s["y_test"] = None
    return _dataset_status_payload(s)


@router.post("/dataset/load-brfss")
def load_brfss_dataset(request: Request):
    s = _state(request)
    brfss.populate_brfss_state(s, feature_ranges)
    return _dataset_status_payload(s)


@router.post("/dataset/train")
def train_active_dataset(request: Request, fast: bool = Query(True)):
    if not _TRAIN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Model training is already in progress for the active dataset.")
    try:
        s = _state(request)
        df = _require_dataset(s)
        feats = list(s.get("features") or FEATURES)
        target = s.get("target") or TARGET

        if s.get("source_file") == "data/brfss2015_diabetes_binary.csv" or (
            target == brfss.BRFSS_TARGET and feats == brfss.BRFSS_FEATURES
        ):
            report = brfss.train_brfss_all(df=df, fast=fast)
            X_train, _X_val, X_test, y_train, _y_val, y_test, _meta = brfss.stratified_group_split_70_15_15(df)
            fitted = brfss.load_brfss_models()
        else:
            report, fitted, X_train, X_test, y_train, y_test = train_all(
                df=df,
                fast=fast,
                verbose=False,
                save_figures=False,
                features=feats,
                target=target,
                dataset_sha256_override=s["dataset_sha256"],
                dataset_id=s["dataset_id"],
                dataset_name=s["dataset_name"],
                source_file=s["source_file"],
                save_artifacts=bool(s.get("is_sample")),
                return_bundle=True,
            )
        s["models"] = fitted
        s["report"] = report
        s["X_train"] = X_train
        s["X_test"] = X_test
        s["y_train"] = y_train
        s["y_test"] = y_test
        s["cache"] = {}
        gc.collect()
        return {
            **_dataset_status_payload(s),
            "n_train": report["n_train"],
            "n_test": report["n_test"],
            "models": {name: rm["test_metrics"] for name, rm in report["models"].items()},
        }
    finally:
        _TRAIN_LOCK.release()


@router.get("/overview")
def get_overview(request: Request):
    s = _state(request)
    df = s.get("df")
    if df is None:
        return {
            "status": "no_dataset",
            "disclaimer": DISCLAIMER,
            "provenance": None,
            "dataset": None,
            "best_model": None,
            "best_metrics": None,
            "models": [],
            "trained_at_utc": None,
            "experiment_id": None,
        }

    feats = list(s.get("features") or FEATURES)
    target = s.get("target") or TARGET
    matched = _models_match_active_dataset(s)
    report = s.get("report") if matched else None

    cache = s.setdefault("cache", {})
    ckey = ("overview", s.get("dataset_sha256"), matched, report["trained_at_utc"] if report else None)
    cached_ov = _cache_get(cache, ckey)
    if cached_ov is not None:
        return cached_ov

    total = int(len(df))
    n_pos = int((df[target] == 1).sum())
    n_neg = int((df[target] == 0).sum())
    pos_pct = round(100.0 * n_pos / total, 2) if total else 0.0
    neg_pct = round(100.0 * n_neg / total, 2) if total else 0.0

    q = data_quality_report(df, features=feats, target=target)
    explicit_nans = int(sum(q["missing_values"].values()))
    invalid_zero_total = int(sum(q["invalid_zero_counts"].values()))
    warnings_list: list[str] = []
    if explicit_nans > 0:
        warnings_list.append(f"{explicit_nans} explicit NaN cells detected (imputed via training medians).")
    for col, zcnt in q["invalid_zero_counts"].items():
        if total and (zcnt / total) >= 0.20:
            warnings_list.append(f"{col} has {zcnt} physiologically invalid zeros ({100.0 * zcnt / total:.1f}%).")
    if q["duplicate_rows"] > 0:
        warnings_list.append(f"{q['duplicate_rows']} duplicate rows present.")
    if min(n_pos, n_neg) > 0 and max(n_pos, n_neg) / min(n_pos, n_neg) >= 1.8:
        warnings_list.append(f"Class imbalance ({neg_pct:.1f}% negative vs {pos_pct:.1f}% positive); models use class_weight='balanced'.")

    quality_summary = {
        "explicit_nans": explicit_nans,
        "duplicate_rows": q["duplicate_rows"],
        "invalid_zero_total": invalid_zero_total,
        "invalid_zero_counts": q["invalid_zero_counts"],
        "warnings": warnings_list,
    }
    preprocessing_info = {
        "version": experiments.PREPROCESSING_VERSION,
        "zero_invalid": [c for c in ZERO_INVALID if c in feats],
        "zero_valid": [c for c in feats if c not in ZERO_INVALID],
        "summary": "Stratified train/test split; training-split median imputation and StandardScaler inside sklearn Pipeline.",
    }
    split_info = {
        "strategy": (
            f"Stratified {int((1 - report['test_size']) * 100)}/{int(report['test_size'] * 100)} train/test"
            if report
            else "Stratified 80/20 train/test (pending)"
        ),
        "random_state": report["random_state"] if report else RANDOM_STATE,
        "n_train": report["n_train"] if report else None,
        "n_test": report["n_test"] if report else None,
        "cv_folds": report["cv_folds"] if report else CV_FOLDS,
    }

    source_type = "Built-in" if s.get("is_sample") else "Uploaded"
    class_distribution = [
        {
            "class_value": 0,
            "label": "No diabetes (0)" if (s.get("is_sample") or target == "Outcome") else f"{target} (0)",
            "count": n_neg,
            "pct": round(neg_pct, 1),
        },
        {
            "class_value": 1,
            "label": "Diabetes (1)" if (s.get("is_sample") or target == "Outcome") else f"{target} (1)",
            "count": n_pos,
            "pct": round(pos_pct, 1),
        },
    ]

    provenance = {
        "dataset_id": s.get("dataset_id"),
        "dataset_name": s.get("dataset_name") or "Uploaded Dataset",
        "source_type": source_type,
        "uploaded_at_utc": s.get("uploaded_at_utc"),
        "activated_at_utc": s.get("activated_at_utc"),
        "citation": (
            "Smith et al. (1988), Proc. Symp. on Computer Applications and Medical Care"
            if s.get("is_sample")
            else f"User-uploaded CSV ({s.get('dataset_name')})"
        ),
        "source_file": s.get("source_file") or "uploaded.csv",
        "records": total,
        "features": len(feats),
        "feature_names": feats,
        "target": target,
        "sha256": s.get("dataset_sha256"),
        "population": "Women aged 21+ of Pima Indian heritage" if s.get("is_sample") else "User-provided tabular cohort",
        "is_sample": bool(s.get("is_sample")),
    }

    dataset_info = {
        "dataset_id": s.get("dataset_id"),
        "dataset_name": s.get("dataset_name") or "Uploaded Dataset",
        "source_type": source_type,
        "uploaded_at_utc": s.get("uploaded_at_utc"),
        "activated_at_utc": s.get("activated_at_utc"),
        "total": total,
        "positive": n_pos,
        "negative": n_neg,
        "positive_pct": pos_pct,
        "negative_pct": neg_pct,
        "class_distribution": class_distribution,
        "n_features": len(feats),
        "features": feats,
        "target": target,
        "n_train": report["n_train"] if report else None,
        "n_test": report["n_test"] if report else None,
        "random_state": report["random_state"] if report else None,
        "cv_folds": report["cv_folds"] if report else None,
    }

    if not matched:
        payload = {
            "status": "training_required",
            "disclaimer": DISCLAIMER,
            "provenance": provenance,
            "dataset": dataset_info,
            "quality": quality_summary,
            "preprocessing": preprocessing_info,
            "split": split_info,
            "best_model": None,
            "best_metrics": None,
            "models": [],
            "trained_at_utc": None,
            "experiment_id": None,
        }
        _cache_set(cache, ckey, payload)
        return payload

    with _EVAL_LOCK:
        cached_ov = _cache_get(cache, ckey)
        if cached_ov is not None:
            return cached_ov
        models, X_test, y_test = s["models"], s["X_test"], s["y_test"]
        table = comparison_table(models, X_test, y_test, threshold=0.5)
        best_model = str(table["roc_auc"].idxmax())
        model_rows = [{"model": name, **evaluate_model(models[name], X_test, y_test, threshold=0.5)} for name in models]

        payload = {
            "status": "trained",
            "disclaimer": DISCLAIMER,
            "provenance": provenance,
            "dataset": dataset_info,
            "quality": quality_summary,
            "preprocessing": preprocessing_info,
            "split": split_info,
            "best_model": best_model,
            "best_metrics": evaluate_model(models[best_model], X_test, y_test, threshold=0.5),
            "models": model_rows,
            "trained_at_utc": report["trained_at_utc"],
            "experiment_id": experiments._make_experiment_id(report),
        }
        _cache_set(cache, ckey, payload)
        return payload


@router.get("/dataset/explorer")
def get_dataset_explorer(
    request: Request,
    feature: str | None = Query(None),
    outcome: Literal["all", "0", "1"] = Query("all"),
    limit: int = Query(25, ge=5, le=200),
    offset: int = Query(0, ge=0),
):
    s = _state(request)
    meta = _dataset_status_payload(s)
    df = s.get("df")
    if df is None:
        return {"status": "no_dataset", "dataset_meta": meta}

    feats = list(s.get("features") or FEATURES)
    target = s.get("target") or TARGET
    selected_feature = feature if feature is not None else ("Glucose" if "Glucose" in feats else feats[0])
    if selected_feature not in feats:
        raise HTTPException(status_code=400, detail=f"Unknown feature '{selected_feature}'.")

    filtered = df if outcome == "all" else df[df[target] == int(outcome)]
    page_df = filtered.iloc[offset: offset + limit]

    cache = s.setdefault("cache", {})
    exp_key = ("explorer_static", s.get("dataset_id"), s.get("activated_at_utc"))
    static_stats = _cache_get(cache, exp_key)
    if static_stats is None:
        with _ANALYTICS_LOCK:
            static_stats = _cache_get(cache, exp_key)
            if static_stats is None:
                q = data_quality_report(df, features=feats, target=target)
                desc = df.describe().T.round(3)
                descriptive_stats = [
                    {
                        "feature": idx,
                        "count": int(row["count"]),
                        "mean": float(row["mean"]),
                        "std": float(row["std"]),
                        "min": float(row["min"]),
                        "q25": float(row["25%"]),
                        "median": float(row["50%"]),
                        "q75": float(row["75%"]),
                        "max": float(row["max"]),
                    }
                    for idx, row in desc.iterrows()
                ]

                z_inv = [c for c in ZERO_INVALID if c in feats]
                invalid_zeros = [
                    {
                        "feature": c,
                        "zero_count": int((df[c] == 0).sum()),
                        "zero_pct": round(100.0 * float((df[c] == 0).sum()) / len(df), 4),
                    }
                    for c in z_inv
                ]
                if z_inv:
                    c_clean = df[feats + [target]].copy()
                    c_clean[z_inv] = c_clean[z_inv].replace(0, np.nan)
                else:
                    c_clean = df[feats + [target]]
                corr = c_clean.corr().fillna(0.0).round(3)
                corr_matrix = [
                    {"feature": row_name, **{col: float(corr.loc[row_name, col]) for col in corr.columns}}
                    for row_name in corr.index
                ]

                top_zero = max(invalid_zeros, key=lambda r: r["zero_pct"]) if invalid_zeros else None
                g_pos = g_neg = None
                if "Glucose" in feats:
                    g_means = c_clean.groupby(target)["Glucose"].mean()
                    g_pos = round(float(g_means.get(1, 0.0)), 1)
                    g_neg = round(float(g_means.get(0, 0.0)), 1)

                static_stats = {
                    "quality": q,
                    "descriptive_stats": descriptive_stats,
                    "invalid_zeros": invalid_zeros,
                    "corr_matrix": corr_matrix,
                    "observations": {
                        "positive_pct": round(q["class_pct"].get(1, 0.0), 1),
                        "top_zero_feature": top_zero,
                        "mean_glucose_pos": g_pos,
                        "mean_glucose_neg": g_neg,
                        "age_min": int(df["Age"].min()) if "Age" in feats else None,
                        "age_max": int(df["Age"].max()) if "Age" in feats else None,
                        "age_median": float(df["Age"].median()) if "Age" in feats else None,
                    },
                }
                _cache_set(cache, exp_key, static_stats)

    return {
        "status": "ready",
        "dataset_meta": meta,
        "features": feats,
        "target": target,
        "quality": static_stats["quality"],
        "feature_specs": {f: FEATURE_SPECS.get(f, {"label": f, "unit": "", "help": f"Numeric feature {f}"}) for f in feats},
        "feature_ranges": s["ranges"],
        "descriptive_stats": static_stats["descriptive_stats"],
        "invalid_zeros": static_stats["invalid_zeros"],
        "selected_feature": selected_feature,
        "histogram": _histogram_bins(df, selected_feature, nbins=24, target=target),
        "correlation_matrix": static_stats["corr_matrix"],
        "observations": static_stats["observations"],
        "preview": {
            "total_filtered": int(len(filtered)),
            "limit": limit,
            "offset": offset,
            "rows": page_df.replace({np.nan: None}).to_dict(orient="records"),
        },
    }


@router.get("/analytics")
def get_health_analytics(request: Request):
    s = _state(request)
    df = _require_dataset(s)
    cache = s.setdefault("cache", {})
    ckey = ("analytics", s.get("dataset_id"), s.get("activated_at_utc"))
    cached = _cache_get(cache, ckey)
    if cached is not None:
        return cached
    with _ANALYTICS_LOCK:
        cached = _cache_get(cache, ckey)
        if cached is not None:
            return cached
        return _compute_health_analytics(s, df, cache, ckey)


def _compute_health_analytics(s: dict, df: pd.DataFrame, cache: dict, ckey: tuple) -> dict:
    active_target = s.get("target") or TARGET
    active_features = list(s.get("features") or [c for c in df.columns if c != active_target])
    required_pima = set(ZERO_INVALID + ["Age"])

    if required_pima.issubset(df.columns) and active_target == TARGET:
        summary = analytics.summary_metrics(df)
        by_outcome = summary["by_outcome"].round(2).reset_index()
        by_outcome["outcome_label"] = by_outcome[TARGET].map(OUTCOME_LABELS)

        age_df = analytics.age_group_table(df).round(2)
        corr = analytics.correlation_matrix(df).round(3)
        corr_matrix = [
            {"feature": row_name, **{col: float(corr.loc[row_name, col]) for col in corr.columns}}
            for row_name in corr.index
        ]
        corr_outcome = [
            {"feature": feat, "correlation": round(float(val), 4)}
            for feat, val in analytics.correlation_with_outcome(df).items()
        ]

        clean = analytics.clean_for_analysis(df).dropna(subset=["Glucose", "BMI"])
        scatter = [
            {
                "glucose": float(r["Glucose"]),
                "bmi": float(r["BMI"]),
                "outcome": int(r[TARGET]),
                "label": OUTCOME_LABELS[int(r[TARGET])],
            }
            for _, r in clean.iterrows()
        ]

        payload = {
            "schema_mode": "pima",
            "dataset_name": s.get("dataset_name"),
            "target": active_target,
            "display_features": ["Glucose", "BMI", "Age", "BloodPressure", "Insulin"],
            "summary": {
                "total": summary["total"],
                "positive": summary["positive"],
                "negative": summary["negative"],
                "positive_pct": round(summary["positive_pct"], 2),
                "avg_glucose": round(summary["avg_glucose"], 1),
                "avg_bmi": round(summary["avg_bmi"], 1),
                "avg_age": round(summary["avg_age"], 1),
            },
            "by_outcome": by_outcome.to_dict(orient="records"),
            "age_groups": age_df.to_dict(orient="records"),
            "glucose_histogram": _histogram_bins(df, "Glucose", nbins=24, target=TARGET),
            "bmi_histogram": _histogram_bins(df, "BMI", nbins=24, target=TARGET),
            "glucose_bmi_scatter": scatter,
            "correlation_matrix": corr_matrix,
            "correlation_with_outcome": corr_outcome,
        }
        _cache_set(cache, ckey, payload)
        return payload

    # Dynamic cohort analytics for CDC BRFSS 2015 or custom numeric binary datasets
    total = int(len(df))
    pos = int((df[active_target] == 1).sum())
    neg = int((df[active_target] == 0).sum())
    preferred = [c for c in ("BMI", "Age", "GenHlth", "MentHlth", "PhysHlth") if c in active_features]
    display_features = preferred or active_features[:5]
    if len(display_features) < 5:
        for c in active_features:
            if c not in display_features:
                display_features.append(c)
            if len(display_features) >= 5:
                break

    by_out = df.groupby(active_target)[display_features].mean().round(2).reset_index()
    by_out["outcome_label"] = by_out[active_target].map({0: "No diabetes (0)", 1: "Diabetes (1)"}).fillna(
        by_out[active_target].astype(str)
    )

    age_groups_list: list[dict] = []
    if "Age" in df.columns:
        n_uniq_age = int(df["Age"].nunique())
        if n_uniq_age <= 15:
            grp_series = df["Age"].astype(int).astype(str)
            order = [str(v) for v in sorted(df["Age"].dropna().unique())]
        else:
            bins = pd.qcut(df["Age"], q=min(6, n_uniq_age), duplicates="drop")
            grp_series = bins.astype(str)
            order = [str(c) for c in grp_series.cat.categories] if hasattr(grp_series, "cat") else sorted(grp_series.unique())
        agg_cols = [active_target] + (["BMI"] if "BMI" in df.columns else [])
        grouped = df[agg_cols].groupby(grp_series, observed=True)
        counts_s = grouped[active_target].count()
        pos_s = grouped[active_target].sum()
        bmi_s = grouped["BMI"].mean() if "BMI" in df.columns else None
        for g_label in order:
            cnt = int(counts_s.get(g_label, 0))
            if cnt == 0:
                continue
            positives = int(pos_s.get(g_label, 0))
            age_groups_list.append({
                "Age group": g_label,
                "records": cnt,
                "positives": positives,
                "positive_rate_pct": round(100.0 * positives / cnt, 2),
                "avg_glucose": None,
                "avg_bmi": round(float(bmi_s.get(g_label)), 2) if bmi_s is not None and g_label in bmi_s.index else None,
            })

    target_corrs = df[active_features].corrwith(df[active_target]).dropna()
    corr_outcome = [
        {"feature": feat, "correlation": round(float(val), 4)}
        for feat, val in target_corrs.reindex(target_corrs.abs().sort_values(ascending=False).index).items()
    ]
    top_corr_feats = [c["feature"] for c in corr_outcome[:10]]
    corr_cols = top_corr_feats + [active_target]
    corr_df = df[corr_cols].corr().round(3)
    corr_matrix = [
        {"feature": row_name, **{col: float(corr_df.loc[row_name, col]) for col in corr_df.columns}}
        for row_name in corr_df.index
    ]

    hist_col = "BMI" if "BMI" in df.columns else (display_features[0] if display_features else None)
    payload = {
        "schema_mode": "dynamic",
        "dataset_name": s.get("dataset_name"),
        "target": active_target,
        "display_features": display_features,
        "summary": {
            "total": total,
            "positive": pos,
            "negative": neg,
            "positive_pct": round(100.0 * pos / max(total, 1), 2),
            "avg_glucose": None,
            "avg_bmi": round(float(df["BMI"].mean()), 1) if "BMI" in df.columns else None,
            "avg_age": round(float(df["Age"].mean()), 1) if "Age" in df.columns else None,
        },
        "by_outcome": by_out.to_dict(orient="records"),
        "age_groups": age_groups_list,
        "glucose_histogram": [],
        "bmi_histogram": _histogram_bins(df, hist_col, nbins=24, target=active_target) if hist_col else [],
        "bmi_histogram_label": hist_col,
        "glucose_bmi_scatter": [],
        "correlation_matrix": corr_matrix,
        "correlation_with_outcome": corr_outcome,
    }
    _cache_set(cache, ckey, payload)
    return payload


@router.get("/models/evaluate")
def evaluate_models(
    request: Request,
    threshold: float = Query(0.5, gt=0.0, lt=1.0),
):
    s = _require_trained_models(_state(request))
    report = s["report"]
    cache = s.setdefault("cache", {})
    ckey = ("evaluate", report["trained_at_utc"], round(threshold, 4))
    cached = _cache_get(cache, ckey)
    if cached is not None:
        return cached

    with _EVAL_LOCK:
        cached = _cache_get(cache, ckey)
        if cached is not None:
            return cached
        models = s["models"]
        X_train, y_train = s["X_train"], s["y_train"]
        X_test, y_test = s["X_test"], s["y_test"]

        metrics_list = []
        roc_curves = {}
        for name, m in models.items():
            ev = evaluate_model(m, X_test, y_test, threshold=threshold)
            metrics_list.append({
                "model": name,
                **ev,
                "best_params": report["models"][name]["best_params"],
                "cv_mean": report["models"][name]["cv_mean"],
                "cv_std": report["models"][name]["cv_std"],
            })
            fpr, tpr, auc = roc_points(m, X_test, y_test)
            roc_curves[name] = {
                "auc": auc,
                "points": [{"fpr": float(x), "tpr": float(y)} for x, y in zip(fpr, tpr)],
            }

        cal_key = ("calibration", report["trained_at_utc"])
        calibration = _cache_get(cache, cal_key)
        if calibration is None:
            calibration = research.calibration_analysis(models, X_test, y_test, n_bins=8)
            _cache_set(cache, cal_key, calibration)
        fairness = (
            research.subgroup_fairness_analysis(models, X_test, y_test, threshold=threshold)
            if "Age" in X_test.columns
            else {"subgroups": [], "note": "Age column is not present in the active dataset; age-subgroup fairness is skipped."}
        )
        rob = research.train_vs_test_comparison(models, X_train, y_train, X_test, y_test, threshold=threshold)

        payload = {
            "threshold": threshold,
            "n_train": report["n_train"],
            "n_test": report["n_test"],
            "cv_folds": report["cv_folds"],
            "random_state": report["random_state"],
            "models": metrics_list,
            "roc_curves": roc_curves,
            "calibration": calibration,
            "fairness": fairness,
            "robustness": rob,
            "disclaimer": DISCLAIMER,
        }
        _cache_set(cache, ckey, payload)
        return payload


class DynamicPredictRequest(BaseModel):
    values: dict[str, float]
    model_name: str = "Random Forest"
    threshold: float = 0.5


@router.get("/predict/schema")
def predict_schema(request: Request):
    s = _state(request)
    if s.get("df") is None:
        return {"status": "no_dataset", "is_pima": False, "features": [], "models": [], "ranges": {}}
    if not _models_match_active_dataset(s):
        return {
            "status": "training_required",
            "is_pima": list(s.get("features") or FEATURES) == FEATURES and (s.get("target") or TARGET) == TARGET,
            "dataset_name": s.get("dataset_name"),
            "target": s.get("target") or TARGET,
            "features": list(s.get("features") or []),
            "models": [],
            "ranges": s.get("ranges") or {},
        }
    feats = list(s.get("features") or FEATURES)
    target = s.get("target") or TARGET
    return {
        "status": "ready",
        "is_pima": feats == FEATURES and target == TARGET,
        "dataset_name": s.get("dataset_name"),
        "target": target,
        "features": feats,
        "models": list(s["models"].keys()),
        "ranges": s.get("ranges") or {},
    }


@router.post("/predict/dynamic")
def predict_dynamic_endpoint(request: Request, body: DynamicPredictRequest):
    import math as _math
    s = _require_trained_models(_state(request))
    feats = list(s.get("features") or FEATURES)
    target = s.get("target") or TARGET
    models, ranges, df = s["models"], s["ranges"], s["df"]

    if body.model_name not in models:
        raise HTTPException(status_code=400, detail=f"Unknown model '{body.model_name}'. Choose from {list(models)}.")
    if not (0.0 < body.threshold < 1.0):
        raise HTTPException(status_code=422, detail="threshold must be between 0 and 1.")

    missing = [f for f in feats if f not in body.values]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"errors": [f"Missing required features for '{s.get('dataset_name')}': {missing[:8]}"]},
        )

    clean_row: dict[str, float] = {}
    errors: list[str] = []
    for f in feats:
        val = body.values[f]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not _math.isfinite(float(val)):
            errors.append(f"{f} must be a finite number.")
        else:
            clean_row[f] = float(val)
    if errors:
        raise HTTPException(status_code=422, detail={"errors": errors})

    row_df = pd.DataFrame([clean_row], columns=feats)
    chosen = models[body.model_name]
    prob = float(chosen.predict_proba(row_df)[0, 1])
    pred = int(prob >= body.threshold)
    label = "High predicted risk" if pred == 1 else "Low predicted risk"

    all_models = []
    for m_name, mdl in models.items():
        mp = float(mdl.predict_proba(row_df)[0, 1])
        all_models.append({
            "model": m_name,
            "probability": mp,
            "prediction": int(mp >= body.threshold),
            "label": "High predicted risk" if mp >= body.threshold else "Low predicted risk",
        })

    med = df.groupby(target)[feats].median()
    dataset_comparison = [
        {
            "feature": f,
            "label": f,
            "unit": "",
            "patient_value": clean_row[f],
            "median_negative": round(float(med.loc[0, f]), 2) if 0 in med.index else 0.0,
            "median_positive": round(float(med.loc[1, f]), 2) if 1 in med.index else 0.0,
            "dataset_min": round(float(ranges[f]["min"]), 2) if f in ranges else 0.0,
            "dataset_max": round(float(ranges[f]["max"]), 2) if f in ranges else 0.0,
        }
        for f in feats[:12]
    ]

    return {
        "model_name": body.model_name,
        "prediction": pred,
        "label": label,
        "probability": prob,
        "threshold": body.threshold,
        "warnings": [],
        "inputs": clean_row,
        "all_models": all_models,
        "dataset_comparison": dataset_comparison,
        "local_explanation": None,
        "disclaimer": DISCLAIMER,
    }


@router.post("/predict")
def predict_endpoint(request: Request, body: PredictRequest):
    s = _require_trained_models(_state(request))
    if list(s.get("features") or FEATURES) != FEATURES or (s.get("target") or TARGET) != TARGET:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Diabetes Risk Prediction form requires the 8-feature Pima clinical schema. "
                f"Active dataset '{s.get('dataset_name')}' uses a custom schema."
            ),
        )
    models, ranges, df = s["models"], s["ranges"], s["df"]
    if body.model_name not in models:
        raise HTTPException(status_code=400, detail=f"Unknown model '{body.model_name}'. Choose from {list(models)}.")

    raw_values = body.patient.model_dump()
    try:
        res = predict_one(models[body.model_name], raw_values, threshold=body.threshold, ranges=ranges)
        all_df = predict_all(models, raw_values, threshold=body.threshold, ranges=ranges)
        ref = xai.reference_values(ranges)
        shap = research.exact_shapley_values(models[body.model_name], raw_values, ref, ranges=ranges)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors})

    c_clean = analytics.clean_for_analysis(df)
    med = c_clean.groupby(TARGET)[FEATURES].median()
    dataset_comparison = [
        {
            "feature": f,
            "label": FEATURE_SPECS[f]["label"],
            "unit": FEATURE_SPECS[f]["unit"],
            "patient_value": _clean_float(res["inputs"][f]),
            "median_negative": round(float(med.loc[0, f]), 2),
            "median_positive": round(float(med.loc[1, f]), 2),
            "dataset_min": round(float(ranges[f]["min"]), 2),
            "dataset_max": round(float(ranges[f]["max"]), 2),
        }
        for f in FEATURES
    ]

    return {
        "model_name": body.model_name,
        "prediction": res["prediction"],
        "label": res["label"],
        "probability": res["probability"],
        "threshold": res["threshold"],
        "warnings": res["warnings"],
        "inputs": {k: _clean_float(v) for k, v in res["inputs"].items()},
        "all_models": all_df.to_dict(orient="records"),
        "dataset_comparison": dataset_comparison,
        "local_explanation": shap,
        "disclaimer": DISCLAIMER,
    }


@router.get("/explainability/global")
def explainability_global(
    request: Request,
    model_name: str = Query("Random Forest"),
    n_repeats: int = Query(20, ge=5, le=50),
):
    s = _require_trained_models(_state(request))
    models, X_test, y_test, report = s["models"], s["X_test"], s["y_test"], s["report"]
    if model_name not in models:
        raise HTTPException(status_code=400, detail=f"Unknown model '{model_name}'.")

    cache = s.setdefault("cache", {})
    eff_repeats = min(n_repeats, 6) if len(X_test) > 2000 else n_repeats
    comp_key = ("xai_global_comp", report["trained_at_utc"], report["dataset_sha256"], eff_repeats)
    cached_bundle = _cache_get(cache, comp_key)
    was_cached = cached_bundle is not None
    if cached_bundle is None:
        with _XAI_GLOBAL_LOCK:
            cached_bundle = _cache_get(cache, comp_key)
            if cached_bundle is None:
                eval_n = min(len(X_test), 500)
                comp = xai.importance_comparison(models, X_test, y_test, n_repeats=eff_repeats, max_samples=500)
                lr_coef = xai.lr_coefficients(models["Logistic Regression"]).to_dict(orient="records")
                pivot = comp.pivot(index="feature", columns="model", values="importance_mean").reset_index()
                order = comp.groupby("feature")["importance_mean"].mean().sort_values(ascending=False).index.tolist()
                pivot["order"] = pivot["feature"].map({f: i for i, f in enumerate(order)})
                pivot = pivot.sort_values("order").drop(columns="order")
                per_model = {
                    m: comp[comp["model"] == m][["feature", "importance_mean", "importance_std"]]
                    .sort_values("importance_mean", ascending=False)
                    .to_dict(orient="records")
                    for m in models
                }
                cached_bundle = {
                    "per_model": per_model,
                    "cross_model_comparison": pivot.to_dict(orient="records"),
                    "lr_coefficients": lr_coef,
                    "eval_n_samples": int(eval_n),
                    "effective_repeats": int(eff_repeats),
                }
                _cache_set(cache, comp_key, cached_bundle)
    eval_n = cached_bundle.get("eval_n_samples", len(X_test))
    used_repeats = cached_bundle.get("effective_repeats", eff_repeats)
    n_total_test = int(len(X_test))
    return {
        "model_name": model_name,
        "n_repeats": used_repeats,
        "cached": was_cached,
        "eval_n_samples": eval_n,
        "n_total_test": n_total_test,
        "sampled": eval_n < n_total_test,
        "selected_importance": cached_bundle["per_model"][model_name],
        "cross_model_comparison": cached_bundle["cross_model_comparison"],
        "lr_coefficients": cached_bundle["lr_coefficients"],
        "note": (
            f"Permutation importance measures the drop in held-out test ROC-AUC (n={eval_n}, repeats={used_repeats}) when a feature is "
            "randomly shuffled. It reflects model reliance on this dataset, not biological causation."
        ),
    }


@router.get("/explainability/coefficients")
def explainability_coefficients(request: Request):
    """Return standardized Logistic Regression coefficients without running permutation importance."""
    s = _require_trained_models(_state(request))
    models, report = s["models"], s["report"]
    if "Logistic Regression" not in models:
        raise HTTPException(status_code=400, detail="Logistic Regression model is not available for the active dataset.")
    cache = s.setdefault("cache", {})
    ckey = ("xai_lr_coef", report["trained_at_utc"], report["dataset_sha256"])
    coefs = _cache_get(cache, ckey)
    if coefs is None:
        coefs = xai.lr_coefficients(models["Logistic Regression"]).to_dict(orient="records")
        _cache_set(cache, ckey, coefs)
    return {
        "dataset_id": s.get("dataset_id"),
        "dataset_name": s.get("dataset_name"),
        "lr_coefficients": coefs,
    }


@router.get("/explainability/test-records")
def get_explainability_test_records(
    request: Request,
    limit: int = Query(30, ge=5, le=154),
):
    """Return actual held-out test records (X_test, y_test) for local XAI inspection."""
    s = _require_trained_models(_state(request))
    X_test, y_test = s["X_test"], s["y_test"]
    feats = list(s.get("features") or FEATURES)
    models = s["models"]
    records = []
    for idx in X_test.index[:limit]:
        row = X_test.loc[idx]
        actual = int(y_test.loc[idx])
        records.append({
            "test_index": int(idx),
            "actual_outcome": actual,
            "actual_label": OUTCOME_LABELS[actual],
            "features": {f: float(row[f]) for f in feats},
        })
    return {
        "dataset_id": s.get("dataset_id"),
        "dataset_name": s.get("dataset_name"),
        "features_schema": feats,
        "models": list(models.keys()),
        "ranges": s.get("ranges", {}),
        "n_total_test": int(len(X_test)),
        "records": records,
    }


@router.post("/explainability/local")
def explainability_local(request: Request, body: LocalExplainRequest):
    s = _require_trained_models(_state(request))
    models, ranges, report = s["models"], s["ranges"], s["report"]
    feats = list(s.get("features") or FEATURES)
    if body.model_name not in models:
        raise HTTPException(status_code=400, detail=f"Unknown model '{body.model_name}'.")
    what_if_feat = body.what_if_feature or feats[0]
    if what_if_feat not in feats:
        raise HTTPException(status_code=400, detail=f"Unknown feature '{what_if_feat}'.")

    raw_values = dict(body.patient)
    cache = s.setdefault("cache", {})
    lkey = (
        "xai_local",
        report["trained_at_utc"],
        report["dataset_sha256"],
        body.model_name,
        round(body.threshold, 4),
        what_if_feat,
        body.n_points,
        tuple((f, _clean_float(raw_values.get(f))) for f in feats),
    )
    cached_local = _cache_get(cache, lkey)
    if cached_local is not None:
        return cached_local

    with _XAI_LOCAL_LOCK:
        cached_local = _cache_get(cache, lkey)
        if cached_local is not None:
            return cached_local
        try:
            agree = xai.model_agreement(models, raw_values, threshold=body.threshold, ranges=ranges, features=feats)
            ref = xai.reference_values(ranges, features=feats)
            eff = xai.local_effects(models[body.model_name], raw_values, ref, ranges=ranges, features=feats)
            shap = research.exact_shapley_values(models[body.model_name], raw_values, ref, ranges=ranges, features=feats)
            curve = xai.what_if_curve(
                models[body.model_name], raw_values, what_if_feat, ranges, n_points=body.n_points, features=feats
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=422, detail={"errors": exc.errors})

        payload = {
            "model_name": body.model_name,
            "threshold": body.threshold,
            "model_agreement": agree.to_dict(orient="records"),
            "unanimous": int(agree["prediction"].nunique()) == 1,
            "local_effects": [
                {
                    "feature": row["feature"],
                    "value": _clean_float(row["value"]),
                    "reference": float(row["reference"]),
                    "delta_probability": float(row["delta_probability"]),
                }
                for _, row in eff.iterrows()
            ],
            "probability": float(eff.attrs["probability"]),
            "shapley": shap,
            "what_if": {
                "feature": what_if_feat,
                "unit": FEATURE_SPECS.get(what_if_feat, {}).get("unit", "value"),
                "current_value": _clean_float(raw_values.get(what_if_feat)),
                "points": [{"x": float(r["x"]), "probability": float(r["probability"])} for _, r in curve.iterrows()],
                "note": (
                    "What-if sensitivity varies one model input across its observed range while holding "
                    "all other inputs fixed. It illustrates model behavior only and does not imply a "
                    "medical intervention or treatment recommendation."
                ),
            },
            "disclaimer": DISCLAIMER,
        }
        _cache_set(cache, lkey, payload)
        return payload


@router.get("/model-card")
def get_model_card(request: Request):
    s = _state(request)
    if _models_match_active_dataset(s):
        active_exp = experiments._report_to_record(
            s["report"],
            artifact_prefix="models" if s.get("is_sample") else "in_memory",
        )
        return research.model_card_data(
            s["models"], s["X_test"], s["y_test"], s["report"], active_experiment=active_exp
        )
    return research.model_card_untrained(s)


@router.get("/model-card/export")
def export_model_card(request: Request, format: Literal["json", "pdf"] = Query("json")):
    import json
    s = _require_trained_models(_state(request))
    card = research.model_card_data(s["models"], s["X_test"], s["y_test"], s["report"])
    if format == "pdf":
        pdf_bytes = research.model_card_pdf(card)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=diapredict_model_card.pdf"},
        )
    return Response(
        content=json.dumps(card, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_model_card.json"},
    )


@router.get("/research-profile")
def get_research_profile(request: Request):
    s = _state(request)
    if _models_match_active_dataset(s):
        with _PROFILE_LOCK:
            return research.research_profile_data(s)
    return research.research_profile_untrained(s)


@router.get("/research-profile/export")
def export_research_profile(request: Request, format: Literal["json", "pdf"] = Query("json")):
    import json
    s = _require_trained_models(_state(request))
    profile = research.research_profile_data(s)
    if format == "pdf":
        pdf_bytes = research.research_profile_pdf(profile)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=diapredict_research_profile.pdf"},
        )
    return Response(
        content=json.dumps(profile, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_research_profile.json"},
    )


@router.get("/report/export")
def export_report(request: Request, format: Literal["csv", "pdf"] = Query("csv")):
    s = _require_trained_models(_state(request))
    models = s["models"]
    X_train, X_test, y_test, report = s["X_train"], s["X_test"], s["y_test"], s["report"]
    calibration = research.calibration_analysis(models, X_test, y_test, n_bins=8)
    rob_noise = robustness.noise_perturbation_experiment(models, X_train, X_test, y_test)
    eff = efficiency.benchmark_models(models, X_test, y_test, single_runs=15, batch_runs=10)
    drift_base = drift.analyze_drift(X_train, X_test, "Training Split (n=614)", "Held-out Test Split (n=154)")

    if format == "csv":
        content = research.generate_csv_report(
            models, X_test, y_test, report, calibration, rob_noise, eff, drift_base
        )
        return Response(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=diapredict_research_report.csv"},
        )

    pdf_bytes = research.generate_pdf_report(
        models, X_test, y_test, report, calibration, rob_noise, eff, drift_base
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=diapredict_research_report.pdf"},
    )


def _parse_float_list(raw: str, lo: float, hi: float, label: str) -> list[float]:
    try:
        vals = sorted({round(float(x.strip()), 4) for x in raw.split(",") if x.strip()})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid {label} list: {exc}")
    if not vals or any(v < lo or v > hi for v in vals):
        raise HTTPException(status_code=422, detail=f"{label} values must be between {lo} and {hi}.")
    return vals


@router.get("/robustness")
def get_robustness(
    request: Request,
    threshold: float = Query(0.5, gt=0.0, lt=1.0),
    n_seeds: int = Query(5, ge=1, le=10),
    noise_levels: str = Query("0.0,0.05,0.10,0.20,0.35,0.50"),
    missing_rates: str = Query("0.0,0.10,0.20,0.30,0.50"),
):
    s = _require_trained_models(_state(request))
    report = s["report"]
    n_lvls = _parse_float_list(noise_levels, 0.0, 2.0, "noise_levels")
    m_lvls = _parse_float_list(missing_rates, 0.0, 0.9, "missing_rates")
    seeds = [42 + i for i in range(n_seeds)]

    cache = s.setdefault("cache", {})
    ckey = ("robustness", report["trained_at_utc"], report["dataset_sha256"], round(threshold, 4), tuple(seeds), tuple(n_lvls), tuple(m_lvls))
    cached = _cache_get(cache, ckey)
    if cached is not None:
        return cached

    with _ROBUSTNESS_LOCK:
        cached = _cache_get(cache, ckey)
        if cached is not None:
            return cached
        models, X_train, X_test, y_test = s["models"], s["X_train"], s["X_test"], s["y_test"]
        suite = robustness.run_robustness_suite(
            models,
            X_train,
            X_test,
            y_test,
            report,
            threshold=threshold,
            noise_levels=n_lvls,
            missing_rates=m_lvls,
            seeds=seeds,
        )
        payload = {**suite, "disclaimer": DISCLAIMER}
        _cache_set(cache, ckey, payload)
        return payload


@router.get("/robustness/export")
def export_robustness(
    request: Request,
    format: Literal["csv", "json"] = Query("csv"),
    threshold: float = Query(0.5, gt=0.0, lt=1.0),
    n_seeds: int = Query(5, ge=1, le=10),
    noise_levels: str = Query("0.0,0.05,0.10,0.20,0.35,0.50"),
    missing_rates: str = Query("0.0,0.10,0.20,0.30,0.50"),
):
    import json
    suite = get_robustness(request, threshold=threshold, n_seeds=n_seeds, noise_levels=noise_levels, missing_rates=missing_rates)
    if format == "csv":
        csv_text = robustness.robustness_to_csv(suite)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=diapredict_robustness_report.csv"},
        )
    return Response(
        content=json.dumps(suite, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_robustness_report.json"},
    )


@router.get("/efficiency")
def get_efficiency(
    request: Request,
    refresh: bool = Query(False),
    warmup_runs: int = Query(5, ge=1, le=20),
    single_runs: int = Query(40, ge=10, le=200),
    batch_runs: int = Query(20, ge=5, le=100),
):
    s = _require_trained_models(_state(request))
    report = s["report"]
    cache = s.setdefault("cache", {})
    ckey = ("efficiency", report["trained_at_utc"], warmup_runs, single_runs, batch_runs)
    if not refresh:
        cached = _cache_get(cache, ckey)
        if cached is not None:
            return cached
    with _EFFICIENCY_LOCK:
        if not refresh:
            cached = _cache_get(cache, ckey)
            if cached is not None:
                return cached
        res = efficiency.benchmark_models(
            s["models"],
            s["X_test"],
            s["y_test"],
            warmup_runs=warmup_runs,
            single_runs=single_runs,
            batch_runs=batch_runs,
        )
        _cache_set(cache, ckey, res)
        return res


@router.get("/efficiency/export")
def export_efficiency(
    request: Request,
    format: Literal["csv", "json"] = Query("csv"),
    warmup_runs: int = Query(5, ge=1, le=20),
    single_runs: int = Query(40, ge=10, le=200),
    batch_runs: int = Query(20, ge=5, le=100),
):
    import json
    bench = get_efficiency(
        request,
        refresh=False,
        warmup_runs=warmup_runs,
        single_runs=single_runs,
        batch_runs=batch_runs,
    )
    if format == "csv":
        return Response(
            content=efficiency.efficiency_to_csv(bench),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=diapredict_efficiency_benchmark.csv"},
        )
    return Response(
        content=json.dumps(bench, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_efficiency_benchmark.json"},
    )


@router.get("/explainability/uncertainty")
def get_uncertainty(request: Request, band: float = Query(0.10, gt=0.0, lt=0.45)):
    s = _require_trained_models(_state(request))
    report = s["report"]
    cache = s.setdefault("cache", {})
    ckey = ("uncertainty", report["trained_at_utc"], round(band, 4))
    if ckey in cache:
        return cache[ckey]
    models, X_test, y_test = s["models"], s["X_test"], s["y_test"]
    cal_key = ("calibration", report["trained_at_utc"])
    if cal_key not in cache:
        cache[cal_key] = research.calibration_analysis(models, X_test, y_test, n_bins=8)
    payload = {
        "calibration": cache[cal_key],
        "uncertainty": research.uncertainty_analysis(models, X_test, y_test, uncertainty_band=band),
        "disclaimer": DISCLAIMER,
    }
    _cache_set(cache, ckey, payload)
    return payload


@router.get("/experiments")
def get_experiments():
    return {"experiments": experiments.load_experiments()}


@router.post("/experiments/run")
def run_new_experiment(
    seed: int = Query(42, ge=0, le=999999),
    fast_mode: bool = Query(True),
):
    """Run and log a new isolated experiment without overwriting production models."""
    record = experiments.run_logged_experiment(seed=seed, fast_mode=fast_mode, confirm_overwrite=False)
    return {"experiment": record}


@router.get("/experiments/compare")
def compare_saved_experiments(
    exp_a: str = Query(...),
    exp_b: str = Query(...),
):
    try:
        return experiments.compare_experiments(exp_a, exp_b)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/experiments/compare/export")
def export_experiment_comparison(
    exp_a: str = Query(...),
    exp_b: str = Query(...),
    format: Literal["csv", "json"] = Query("csv"),
):
    import json
    try:
        comp = experiments.compare_experiments(exp_a, exp_b)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if format == "csv":
        return Response(
            content=experiments.comparison_to_csv(comp),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=diapredict_experiment_comparison.csv"},
        )
    return Response(
        content=json.dumps(comp, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_experiment_comparison.json"},
    )


@router.post("/experiments/verify")
def verify_experiment_reproducibility(
    request: Request,
    experiment_id: str | None = Query(None),
):
    s = _state(request)
    try:
        return experiments.verify_reproducibility(s["models"], experiment_id=experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/experiments/export")
def export_experiments(
    format: Literal["json", "csv"] = Query("json"),
    experiment_id: str | None = Query(None),
):
    import json
    records = experiments.load_experiments()
    if experiment_id:
        records = [r for r in records if r["experiment_id"] == experiment_id]
        if not records:
            raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
    if format == "csv":
        return Response(
            content=experiments.experiments_to_csv(records),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=diapredict_experiments.csv"},
        )
    payload = records[0] if (experiment_id and len(records) == 1) else records
    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_experiments.json"},
    )


@router.get("/drift/baseline")
def get_baseline_drift(
    request: Request,
    reference_preset: Literal["train", "full"] = Query("train"),
    psi_moderate: float = Query(0.10, gt=0.0, lt=1.0),
    psi_significant: float = Query(0.25, gt=0.0, lt=2.0),
    ks_alpha: float = Query(0.05, gt=0.0, lt=1.0),
):
    if psi_moderate >= psi_significant:
        raise HTTPException(status_code=422, detail="psi_moderate must be strictly less than psi_significant.")
    s = _require_trained_models(_state(request))
    active_features = list(s.get("features") or FEATURES)
    ref_df = s["X_train"] if reference_preset == "train" else s["df"][active_features]
    ref_name = f"Training Split (n={len(s['X_train'])})" if reference_preset == "train" else f"Full Dataset (n={len(s['df'])})"
    return drift.analyze_drift(
        ref_df,
        s["X_test"],
        ref_name,
        f"Held-out Test Split (n={len(s['X_test'])})",
        psi_moderate=psi_moderate,
        psi_significant=psi_significant,
        ks_alpha=ks_alpha,
        features=active_features,
    )


@router.post("/drift/analyze")
async def analyze_uploaded_drift(
    request: Request,
    comparison_file: UploadFile = File(...),
    reference_file: UploadFile | None = File(None),
    reference_preset: Literal["train", "full"] = Query("train"),
    psi_moderate: float = Query(0.10, gt=0.0, lt=1.0),
    psi_significant: float = Query(0.25, gt=0.0, lt=2.0),
    ks_alpha: float = Query(0.05, gt=0.0, lt=1.0),
):
    if psi_moderate >= psi_significant:
        raise HTTPException(status_code=422, detail="psi_moderate must be strictly less than psi_significant.")
    s = _state(request)
    active_features = list(s.get("features") or FEATURES) if s.get("df") is not None else FEATURES
    try:
        if reference_file is not None:
            ref_bytes = await reference_file.read()
            # When both files are uploaded, determine numeric feature columns from reference CSV (or active features if Pima)
            import pandas as pd, io as _io
            ref_preview = pd.read_csv(_io.BytesIO(ref_bytes), nrows=5, encoding="utf-8-sig")
            ref_cols = [str(c).lstrip("\ufeff").strip() for c in ref_preview.columns if c not in ("Outcome", "Diabetes_binary")]
            active_features = ref_cols or active_features
            ref_df = drift.parse_and_validate_csv(ref_bytes, label=reference_file.filename or "reference CSV", features=active_features)
            ref_name = reference_file.filename or "Uploaded Reference"
        elif s.get("df") is None:
            raise drift.DriftSchemaError("No active reference dataset loaded. Load a dataset in Dataset Explorer or upload a Reference CSV.")
        elif reference_preset == "full":
            ref_df = s["df"][active_features]
            ref_name = f"Full {s.get('dataset_name', 'Dataset')} (n={len(s['df'])})"
        else:
            ref_df = s["X_train"] if s.get("X_train") is not None else s["df"][active_features]
            ref_name = f"Training Split (n={len(ref_df)})"

        comp_bytes = await comparison_file.read()
        comp_df = drift.parse_and_validate_csv(comp_bytes, label=comparison_file.filename or "comparison CSV", features=active_features)
        comp_name = comparison_file.filename or "Uploaded Comparison"
    except drift.DriftSchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return drift.analyze_drift(
        ref_df,
        comp_df,
        ref_name,
        comp_name,
        psi_moderate=psi_moderate,
        psi_significant=psi_significant,
        ks_alpha=ks_alpha,
        features=active_features,
    )


@router.get("/drift/export")
def export_baseline_drift(
    request: Request,
    format: Literal["csv", "json"] = Query("csv"),
    reference_preset: Literal["train", "full"] = Query("train"),
    psi_moderate: float = Query(0.10, gt=0.0, lt=1.0),
    psi_significant: float = Query(0.25, gt=0.0, lt=2.0),
    ks_alpha: float = Query(0.05, gt=0.0, lt=1.0),
):
    import json
    report = get_baseline_drift(
        request,
        reference_preset=reference_preset,
        psi_moderate=psi_moderate,
        psi_significant=psi_significant,
        ks_alpha=ks_alpha,
    )
    if format == "csv":
        return Response(
            content=drift.drift_to_csv(report),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=diapredict_drift_report.csv"},
        )
    return Response(
        content=json.dumps(report, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_drift_report.json"},
    )
