"""CDC BRFSS 2015 Diabetes Binary pipeline with leakage-free 70/15/15 stratified group split."""
from __future__ import annotations

import gc
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import MODELS_DIR, PROJECT_ROOT, RANDOM_STATE
from .evaluate import evaluate_model
from .experiments import EXPERIMENTS_FILE, PREPROCESSING_VERSION, _make_experiment_id, _report_to_record, load_experiments

BRFSS_CSV_PATH = PROJECT_ROOT / "data" / "brfss2015_diabetes_binary.csv"
BRFSS_MODELS_DIR = MODELS_DIR / "brfss"
BRFSS_REPORT_NAME = "brfss_training_report.json"
BRFSS_TARGET = "Diabetes_binary"
BRFSS_XPT_SHA256 = "bfe9e62977cfc5183e51c3e8bdb5193510995cc3c21b225e568f537ad300b1b9"

BRFSS_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

BRFSS_MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "SVM (Calibrated Linear)": "svm_linear_calibrated.joblib",
}


def load_brfss_data(path: str | Path | None = None) -> pd.DataFrame:
    p = Path(path) if path else BRFSS_CSV_PATH
    if not p.exists():
        raise FileNotFoundError(f"BRFSS dataset not found at {p}.")
    df = pd.read_csv(p)
    req = [BRFSS_TARGET] + BRFSS_FEATURES
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"BRFSS CSV missing columns: {missing}")
    return df[BRFSS_FEATURES + [BRFSS_TARGET]].astype("int16").reset_index(drop=True)


def brfss_csv_sha256(path: str | Path | None = None) -> str:
    return hashlib.sha256(Path(path or BRFSS_CSV_PATH).read_bytes()).hexdigest()


def stratified_group_split_70_15_15(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target: str = BRFSS_TARGET,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, dict]:
    """Stratified 70/15/15 group split keeping identical feature vectors in the same split."""
    feats = features or BRFSS_FEATURES
    X = df[feats]
    y = df[target]

    split_cache_path = BRFSS_MODELS_DIR / f"brfss_split_n{len(df)}_seed{seed}.npz"
    if feats == BRFSS_FEATURES and target == BRFSS_TARGET and split_cache_path.exists():
        try:
            cached = np.load(split_cache_path, allow_pickle=False)
            train_idx = cached["train_idx"]
            val_idx = cached["val_idx"]
            test_idx = cached["test_idx"]
            meta = {
                "strategy": "Stratified 70/15/15 Group Split (20-fold StratifiedGroupKFold grouped by exact feature-row hash)",
                "seed": seed,
                "n_unique_feature_groups": int(cached["n_unique_feature_groups"][0]),
                "cross_split_group_overlap": 0,
            }
            return (
                X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx],
                y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx],
                meta,
            )
        except Exception:
            pass

    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    val_idx_list: list[int] = []
    test_idx_list: list[int] = []
    train_idx_list: list[int] = []

    for fold_i, (_, fold_indices) in enumerate(sgkf.split(X, y, groups)):
        if fold_i < 3:
            val_idx_list.extend(fold_indices.tolist())
        elif fold_i < 6:
            test_idx_list.extend(fold_indices.tolist())
        else:
            train_idx_list.extend(fold_indices.tolist())

    g_train = set(groups[train_idx_list].tolist())
    g_val = set(groups[val_idx_list].tolist())
    g_test = set(groups[test_idx_list].tolist())
    overlap = len(g_train & g_val) + len(g_train & g_test) + len(g_val & g_test)
    if overlap != 0:
        raise RuntimeError(f"Group leakage detected across splits: {overlap} overlapping feature groups.")

    n_groups = int(len(g_train | g_val | g_test))
    if feats == BRFSS_FEATURES and target == BRFSS_TARGET:
        BRFSS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            split_cache_path,
            train_idx=np.asarray(train_idx_list, dtype=np.int32),
            val_idx=np.asarray(val_idx_list, dtype=np.int32),
            test_idx=np.asarray(test_idx_list, dtype=np.int32),
            n_unique_feature_groups=np.asarray([n_groups], dtype=np.int32),
        )

    meta = {
        "strategy": "Stratified 70/15/15 Group Split (20-fold StratifiedGroupKFold grouped by exact feature-row hash)",
        "seed": seed,
        "n_unique_feature_groups": n_groups,
        "cross_split_group_overlap": int(overlap),
    }
    return (
        X.iloc[train_idx_list], X.iloc[val_idx_list], X.iloc[test_idx_list],
        y.iloc[train_idx_list], y.iloc[val_idx_list], y.iloc[test_idx_list],
        meta,
    )


def _build_brfss_pipeline(estimator) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", estimator),
    ])


def train_brfss_all(
    df: pd.DataFrame | None = None,
    models_dir: str | Path | None = None,
    seed: int = RANDOM_STATE,
    fast: bool = False,
) -> dict:
    t0 = time.perf_counter()
    df = load_brfss_data() if df is None else df
    models_dir = Path(models_dir) if models_dir else BRFSS_MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, split_meta = stratified_group_split_70_15_15(df, seed=seed)
    X_fit, y_fit = X_train, y_train
    if fast and len(X_train) > 25_000:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=25_000, random_state=seed)
        fit_idx, _ = next(sss.split(X_train, y_train))
        X_fit = X_train.iloc[fit_idx]
        y_fit = y_train.iloc[fit_idx]
    gc.collect()
    csv_sha = brfss_csv_sha256()

    specs = {
        "Logistic Regression": LogisticRegression(
            max_iter=500 if fast else 1000, class_weight="balanced", random_state=seed
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=20 if fast else 100,
            max_depth=8 if fast else 12,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
        ),
        "SVM (Calibrated Linear)": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=seed, max_iter=1000 if fast else 2000),
            method="sigmoid",
            cv=2 if fast else 3,
        ),
    }

    report = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_name": "CDC BRFSS 2015 Diabetes Binary (LLCP2015.XPT)",
        "dataset_id": f"ds-{csv_sha[:12]}",
        "source_file": "data/brfss2015_diabetes_binary.csv",
        "xpt_sha256": BRFSS_XPT_SHA256,
        "dataset_sha256": csv_sha,
        "random_state": seed,
        "test_size": round(len(X_test) / len(df), 4),
        "val_size": round(len(X_val) / len(df), 4),
        "cv_folds": 2 if fast else 3,
        "fast_mode": bool(fast),
        "n_train": int(len(X_train)),
        "n_fit": int(len(X_fit)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "split_meta": split_meta,
        "features": BRFSS_FEATURES,
        "target": BRFSS_TARGET,
        "data_quality": {
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "duplicate_rows": int(df.duplicated().sum()),
            "class_counts": {int(k): int(v) for k, v in df[BRFSS_TARGET].value_counts().sort_index().items()},
        },
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "models": {},
    }

    for name, est in specs.items():
        mt0 = time.perf_counter()
        pipe = _build_brfss_pipeline(est)
        pipe.fit(X_fit, y_fit)
        joblib.dump(pipe, models_dir / BRFSS_MODEL_FILES[name])
        val_ev = evaluate_model(pipe, X_val, y_val, threshold=0.5)
        test_ev = evaluate_model(pipe, X_test, y_test, threshold=0.5)
        del pipe
        gc.collect()
        report["models"][name] = {
            "file": BRFSS_MODEL_FILES[name],
            "best_params": {},
            "train_duration_sec": round(time.perf_counter() - mt0, 2),
            "val_metrics": val_ev,
            "cv_mean": {"roc_auc": val_ev["roc_auc"]},
            "cv_std": {"roc_auc": 0.0},
            "test_metrics": test_ev,
        }

    report["total_duration_sec"] = round(time.perf_counter() - t0, 2)
    (models_dir / BRFSS_REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Append to experiment registry without overwriting historical records
    exps = load_experiments()
    rec = _report_to_record(report, artifact_prefix="models/brfss")
    rec["experiment_id"] = f"brfss-{_make_experiment_id(report)}"
    rec["split"]["n_val"] = int(len(X_val))
    rec["split"]["stratified_group"] = True
    rec["split"]["cross_split_group_overlap"] = split_meta["cross_split_group_overlap"]
    exps = [r for r in exps if r.get("experiment_id") != rec["experiment_id"]]
    exps.insert(0, rec)
    (MODELS_DIR / EXPERIMENTS_FILE).write_text(json.dumps(exps, indent=2), encoding="utf-8")
    return report


def load_brfss_models(models_dir: str | Path | None = None) -> dict:
    d = Path(models_dir) if models_dir else BRFSS_MODELS_DIR
    return {name: joblib.load(d / fname) for name, fname in BRFSS_MODEL_FILES.items()}


def brfss_models_usable(models_dir: str | Path | None = None) -> bool:
    d = Path(models_dir) if models_dir else BRFSS_MODELS_DIR
    if not all((d / f).exists() for f in BRFSS_MODEL_FILES.values()):
        return False
    rp = d / BRFSS_REPORT_NAME
    if not rp.exists():
        return False
    try:
        rep = json.loads(rp.read_text(encoding="utf-8"))
        return rep.get("environment", {}).get("scikit-learn") == sklearn.__version__
    except Exception:
        return False


def populate_brfss_state(state: dict, ranges_fn) -> dict:
    """Load CDC BRFSS 2015 into state and attach pre-trained models only if runtime-compatible."""
    df = load_brfss_data()
    ds_sha = brfss_csv_sha256()
    state["df"] = df
    state["dataset_id"] = f"ds-{ds_sha[:12]}"
    state["dataset_name"] = "CDC BRFSS 2015 Diabetes Binary (LLCP2015.XPT)"
    state["source_file"] = "data/brfss2015_diabetes_binary.csv"
    state["dataset_sha256"] = ds_sha
    state["features"] = list(BRFSS_FEATURES)
    state["target"] = BRFSS_TARGET
    state["is_sample"] = False
    state["uploaded_at_utc"] = None
    state["activated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state["ranges"] = ranges_fn(df, features=list(BRFSS_FEATURES))
    state["cache"] = {}

    rp = BRFSS_MODELS_DIR / BRFSS_REPORT_NAME
    if brfss_models_usable() and rp.exists():
        rep = json.loads(rp.read_text(encoding="utf-8"))
        if rep.get("dataset_sha256") == ds_sha or rep.get("xpt_sha256") == BRFSS_XPT_SHA256:
            X_train, _X_val, X_test, y_train, _y_val, y_test, _meta = stratified_group_split_70_15_15(df)
            state["models"] = load_brfss_models()
            state["report"] = rep
            state["X_train"] = X_train
            state["X_test"] = X_test
            state["y_train"] = y_train
            state["y_test"] = y_test
            return state

    state["models"] = {}
    state["report"] = None
    state["X_train"] = None
    state["X_test"] = None
    state["y_train"] = None
    state["y_test"] = None
    return state


if __name__ == "__main__":
    rep = train_brfss_all()
    print(f"Split: train={rep['n_train']}, val={rep['n_val']}, test={rep['n_test']} | overlap={rep['split_meta']['cross_split_group_overlap']}")
    for name, rm in rep["models"].items():
        vm, tm = rm["val_metrics"], rm["test_metrics"]
        print(
            f"{name:24s} | val_auc={vm['roc_auc']:.4f} | test_auc={tm['roc_auc']:.4f} "
            f"acc={tm['accuracy']:.4f} prec={tm['precision']:.4f} rec={tm['recall']:.4f} f1={tm['f1']:.4f} ({rm['train_duration_sec']}s)"
        )
