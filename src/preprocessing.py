"""Data loading, validation and leakage-free preprocessing for DiaPredict."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DATA_PATH, FEATURES, RANDOM_STATE, TARGET, TEST_SIZE, ZERO_INVALID, ZERO_VALID,
)


def _check_duplicate_csv_headers(raw_bytes: bytes) -> None:
    first_line = raw_bytes.decode("utf-8-sig", errors="replace").splitlines()[0] if raw_bytes else ""
    headers = [h.strip().strip('"').strip("'") for h in first_line.split(",")]
    seen: set[str] = set()
    dupes: list[str] = []
    for h in headers:
        if h in seen and h not in dupes:
            dupes.append(h)
        seen.add(h)
    if dupes:
        raise ValueError(f"Duplicate column names detected in CSV header: {dupes}")


def validate_uploaded_csv(
    raw_bytes: bytes,
    filename: str,
    target_column: str = TARGET,
) -> dict:
    """Validate an uploaded CSV dataset and return DataFrame + schema + SHA-256 metadata."""
    if not raw_bytes or not raw_bytes.strip():
        raise ValueError("Uploaded CSV file is empty.")
    _check_duplicate_csv_headers(raw_bytes)
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV '{filename}': {exc}") from exc

    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]

    if df.empty or len(df.columns) < 2:
        raise ValueError("Dataset must contain at least 1 feature column, 1 target column, and non-empty rows.")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found. Available columns: {list(df.columns)}")

    features = [c for c in df.columns if c != target_column]
    if not features:
        raise ValueError("Dataset must contain at least one input feature column.")

    non_numeric: list[str] = []
    for col in features:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError):
            non_numeric.append(f"{col} ({df[col].dtype})")
    if non_numeric:
        raise ValueError(f"Unsupported non-numeric feature columns: {', '.join(non_numeric)}")

    try:
        target_vals = pd.to_numeric(df[target_column], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Target column '{target_column}' must be numeric binary (0/1).") from exc

    if target_vals.isna().any():
        raise ValueError(f"Target column '{target_column}' contains missing values.")
    unique_targets = set(target_vals.unique())
    if not unique_targets <= {0, 1} or len(unique_targets) < 2:
        raise ValueError(f"Target column '{target_column}' must contain both binary classes 0 and 1 (found: {sorted(unique_targets)}).")

    df[target_column] = target_vals.astype(int)
    counts = df[target_column].value_counts()
    if len(df) < 20 or int(counts.min()) < 5:
        raise ValueError(
            f"Dataset is too small for stratified 5-fold CV and train/test splitting "
            f"(rows={len(df)}, min_class_count={int(counts.min())}; require >=20 rows and >=5 per class)."
        )

    sha = hashlib.sha256(raw_bytes).hexdigest()
    zero_invalid = [c for c in ZERO_INVALID if c in features]
    zero_valid = [c for c in features if c not in zero_invalid]
    return {
        "df": df[features + [target_column]].reset_index(drop=True),
        "features": features,
        "target": target_column,
        "zero_invalid": zero_invalid,
        "zero_valid": zero_valid,
        "sha256": sha,
        "dataset_id": f"ds-{sha[:12]}",
        "dataset_name": filename,
    }


# --------------------------------------------------------------------------- loading
def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate the diabetes CSV."""
    path = Path(path) if path else DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Place diabetes.csv in the data/ folder.")
    df = pd.read_csv(path)
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    df = df[FEATURES + [TARGET]].copy()
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Column '{col}' contains non-numeric values.") from exc
    if df[TARGET].isna().any() or not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"Target column '{TARGET}' must contain only 0/1 values.")
    df[TARGET] = df[TARGET].astype(int)
    return df.reset_index(drop=True)


def dataset_sha256(path: str | Path | None = None) -> str:
    return hashlib.sha256(Path(path or DATA_PATH).read_bytes()).hexdigest()


def data_quality_report(
    df: pd.DataFrame,
    features: list[str] | None = None,
    target: str = TARGET,
) -> dict:
    """Row/column counts, dtypes, NaNs, invalid zeros, duplicates, class balance."""
    feats = features if features is not None else [c for c in FEATURES if c in df.columns]
    z_inv = [c for c in ZERO_INVALID if c in feats]
    z_val = [c for c in ZERO_VALID if c in feats]
    counts = df[target].value_counts().sort_index()
    n = len(df)
    return {
        "n_rows": int(n),
        "n_cols": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "invalid_zero_counts": {c: int((df[c] == 0).sum()) for c in z_inv},
        "valid_zero_counts": {c: int((df[c] == 0).sum()) for c in z_val},
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {int(k): int(v) for k, v in counts.items()},
        "class_pct": {int(k): round(100 * v / n, 2) for k, v in counts.items()},
    }


def feature_ranges(df: pd.DataFrame, features: list[str] | None = None) -> dict:
    """Min / median / max of VALID observations per feature (invalid zeros excluded)."""
    feats = features if features is not None else [c for c in FEATURES if c in df.columns]
    out = {}
    for f in feats:
        s = df[f].replace(0, np.nan) if f in ZERO_INVALID else df[f]
        if s.dropna().empty:
            out[f] = {"min": 0.0, "median": 0.0, "max": 0.0}
        else:
            out[f] = {"min": float(s.min()), "median": float(s.median()), "max": float(s.max())}
    return out


# ------------------------------------------------------------------------ splitting
def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_STATE,
    features: list[str] | None = None,
    target: str = TARGET,
):
    """Stratified, reproducible train/test split. Returns X_train, X_test, y_train, y_test."""
    feats = features if features is not None else FEATURES
    X, y = df[feats], df[target]
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


# ------------------------------------------------------------------- preprocessing
class ZeroToNaN(BaseEstimator, TransformerMixin):
    """Convert 0 -> NaN (used only on columns where 0 means 'not measured')."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X, dtype=float).shape[1]
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[X == 0] = np.nan
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(
    zero_invalid: list[str] | None = None,
    zero_valid: list[str] | None = None,
) -> ColumnTransformer:
    """ColumnTransformer: invalid zeros -> NaN -> median impute -> scale. All statistics
    are learned from the training data only when fitted inside a Pipeline (no leakage)."""
    z_inv = ZERO_INVALID if zero_invalid is None else zero_invalid
    z_val = ZERO_VALID if zero_valid is None else zero_valid
    transformers = []
    if z_inv:
        invalid_zero_pipe = Pipeline([
            ("zero_to_nan", ZeroToNaN()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("invalid_zero", invalid_zero_pipe, z_inv))
    if z_val:
        valid_zero_pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        transformers.append(("valid_zero", valid_zero_pipe, z_val))
    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(
    model,
    zero_invalid: list[str] | None = None,
    zero_valid: list[str] | None = None,
) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(zero_invalid, zero_valid)), ("model", model)])
