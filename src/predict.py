"""Input validation, model loading and prediction for DiaPredict."""
from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import DISCLAIMER, FEATURES, MODEL_FILES, MODELS_DIR


class InputValidationError(ValueError):
    """Raised when patient input is missing, non-numeric or outside plausible limits."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


# hard_min/hard_max: plausibility limits for accepting input (wider than the training data).
# optional=True -> 0/blank means "not measured" and is imputed with the training median.
FEATURE_SPECS = {
    "Pregnancies": dict(label="Pregnancies", unit="count", hard_min=0, hard_max=20, step=1,
                        integer=True, optional=False, default=3,
                        help="Number of times pregnant."),
    "Glucose": dict(label="Glucose", unit="mg/dL", hard_min=20, hard_max=600, step=1,
                    integer=False, optional=True, default=120,
                    help="Plasma glucose concentration (2 h oral glucose tolerance test)."),
    "BloodPressure": dict(label="Blood pressure", unit="mm Hg", hard_min=20, hard_max=250, step=1,
                          integer=False, optional=True, default=70,
                          help="Diastolic blood pressure."),
    "SkinThickness": dict(label="Skin thickness", unit="mm", hard_min=1, hard_max=100, step=1,
                          integer=False, optional=True, default=25,
                          help="Triceps skin-fold thickness."),
    "Insulin": dict(label="Insulin", unit="mu U/ml", hard_min=1, hard_max=1500, step=1,
                    integer=False, optional=True, default=100,
                    help="2-hour serum insulin."),
    "BMI": dict(label="BMI", unit="kg/m²", hard_min=10, hard_max=80, step=0.1,
                integer=False, optional=True, default=30.0, help="Body mass index."),
    "DiabetesPedigreeFunction": dict(label="Diabetes pedigree function", unit="score",
                                     hard_min=0.0, hard_max=5.0, step=0.01, integer=False,
                                     optional=False, default=0.37,
                                     help="Score summarising diabetes family history."),
    "Age": dict(label="Age", unit="years", hard_min=1, hard_max=120, step=1,
                integer=True, optional=False, default=30,
                help="Age in years (training data: women aged 21+)."),
}


def validate_input(values, ranges: dict | None = None):
    """Validate one patient record. Returns (clean_dict, warnings). Raises
    InputValidationError listing every problem found."""
    if not isinstance(values, Mapping):
        raise InputValidationError(["Input must be a mapping of feature name -> value."])
    errors, warnings, clean = [], [], {}

    for key in values:
        if key not in FEATURES:
            warnings.append(f"Unknown field '{key}' was ignored.")

    for f in FEATURES:
        spec = FEATURE_SPECS[f]
        label = spec["label"]
        v = values.get(f)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            if spec["optional"]:
                clean[f] = np.nan
                warnings.append(f"{label} not provided: the training median will be used.")
            else:
                errors.append(f"{label} is required.")
            continue
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
            errors.append(f"{label} must be a number (got {v!r}).")
            continue
        v = float(v)
        if not math.isfinite(v):
            errors.append(f"{label} must be a finite number.")
            continue
        if spec["optional"] and v == 0:
            clean[f] = np.nan
            warnings.append(f"{label} = 0 is not physiologically valid; treated as 'not measured' "
                            "and imputed with the training median.")
            continue
        if v < spec["hard_min"] or v > spec["hard_max"]:
            errors.append(f"{label} must be between {spec['hard_min']} and {spec['hard_max']} "
                          f"{spec['unit']} (got {v:g}).")
            continue
        if spec["integer"] and v != int(v):
            errors.append(f"{label} must be a whole number (got {v:g}).")
            continue
        clean[f] = v
        if ranges and f in ranges and not (ranges[f]["min"] <= v <= ranges[f]["max"]):
            warnings.append(f"{label} = {v:g} is outside the range seen in the training data "
                            f"({ranges[f]['min']:g}–{ranges[f]['max']:g}); the estimate is an extrapolation.")
    if errors:
        raise InputValidationError(errors)
    return clean, warnings


def to_frame(clean: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: clean[f] for f in FEATURES}], columns=FEATURES)


def load_model(name: str, models_dir: str | Path | None = None):
    """Load one serialized pipeline. Only load artifacts you trained yourself (joblib = pickle)."""
    if name not in MODEL_FILES:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_FILES)}.")
    path = Path(models_dir or MODELS_DIR) / MODEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Model file {path} not found. Run: python -m src.train")
    return joblib.load(path)


def load_all_models(models_dir: str | Path | None = None) -> dict:
    return {name: load_model(name, models_dir) for name in MODEL_FILES}


def predict_one(model, values, threshold: float = 0.5, ranges: dict | None = None) -> dict:
    """Predict for one patient record with a fitted pipeline."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1 (exclusive).")
    clean, warnings = validate_input(values, ranges)
    proba = float(model.predict_proba(to_frame(clean))[0, 1])
    pred = int(proba >= threshold)
    return {
        "prediction": pred,
        "label": "Higher estimated diabetes risk" if pred else "Lower estimated diabetes risk",
        "probability": proba,
        "threshold": float(threshold),
        "warnings": warnings,
        "inputs": clean,
        "disclaimer": DISCLAIMER,
    }


def predict_all(models: dict, values, threshold: float = 0.5, ranges: dict | None = None) -> pd.DataFrame:
    rows = []
    for name, m in models.items():
        r = predict_one(m, values, threshold, ranges)
        rows.append({"model": name, "probability": r["probability"],
                     "prediction": r["prediction"], "label": r["label"]})
    return pd.DataFrame(rows)
