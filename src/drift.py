"""Data drift monitoring: schema validation, Population Stability Index (PSI),
two-sample Kolmogorov-Smirnov (KS) tests, edge-case handling, and CSV/JSON export."""
from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import FEATURES, ZERO_INVALID


class DriftSchemaError(ValueError):
    """Raised when an uploaded comparison/reference CSV fails schema validation."""


def parse_and_validate_csv(
    raw_bytes: bytes,
    label: str = "dataset",
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Parse CSV bytes and validate that all required input features exist and are numeric."""
    active_features = list(features or FEATURES)
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8-sig")
    except Exception as exc:
        raise DriftSchemaError(f"Unable to parse {label} as CSV: {exc}") from exc

    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    if df.empty:
        raise DriftSchemaError(f"{label} CSV contains 0 rows.")

    missing = [f for f in active_features if f not in df.columns]
    if missing:
        raise DriftSchemaError(f"{label} is missing required feature columns: {missing}")

    out = df[active_features].copy()
    for col in active_features:
        try:
            out[col] = pd.to_numeric(out[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise DriftSchemaError(f"{label} column '{col}' contains non-numeric values.") from exc
        if not np.isfinite(out[col].dropna()).all():
            raise DriftSchemaError(f"{label} column '{col}' contains infinite values.")

    return out


def _frame_sha256(df: pd.DataFrame, features: list[str] | None = None) -> str:
    cols = [c for c in (features or list(df.columns)) if c in df.columns]
    sample = df[cols].head(5000) if len(df) > 5000 else df[cols]
    return hashlib.sha256(sample.to_csv(index=False).encode("utf-8")).hexdigest()


def _clean_series(s: pd.Series, feature: str) -> tuple[np.ndarray, int]:
    """Return (valid_numeric_array, excluded_missing_or_invalid_zero_count)."""
    total = len(s)
    if feature in ZERO_INVALID:
        s = s.replace(0, np.nan)
    clean = s.dropna().to_numpy(dtype=float)
    excluded = int(total - len(clean))
    return clean, excluded


def compute_psi(ref_vals: np.ndarray, cur_vals: np.ndarray, n_bins: int = 10) -> tuple[float | None, str | None]:
    """Compute Population Stability Index using reference quantile bin edges.

    Returns (psi_value, edge_case_reason_or_None).
    """
    if len(ref_vals) < 5 or len(cur_vals) < 5:
        return None, "insufficient_samples"
    if float(np.ptp(ref_vals)) == 0.0:
        return None, "constant_reference"

    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(ref_vals, quantiles))
    if len(edges) < 3:
        return None, "insufficient_unique_bins"
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / len(ref_vals), eps, None)
    cur_pct = np.clip(cur_counts / len(cur_vals), eps, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), None


def _psi_status(psi: float | None, edge_note: str | None, psi_moderate: float, psi_significant: float) -> str:
    if psi is None:
        return edge_note or "insufficient_samples"
    if psi < psi_moderate:
        return "no_significant_drift"
    if psi < psi_significant:
        return "moderate_drift"
    return "significant_drift"


def analyze_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    ref_name: str = "Reference",
    cur_name: str = "Comparison",
    psi_moderate: float = 0.10,
    psi_significant: float = 0.25,
    ks_alpha: float = 0.05,
    ref_id: str | None = None,
    cur_id: str | None = None,
    features: list[str] | None = None,
) -> dict:
    """Compare reference and comparison datasets across all compatible input features."""
    if not (0.0 < psi_moderate < psi_significant):
        raise ValueError("PSI thresholds must satisfy 0 < psi_moderate < psi_significant.")
    if not (0.0 < ks_alpha < 1.0):
        raise ValueError("ks_alpha must be between 0 and 1.")

    active_features = list(features or [c for c in ref_df.columns if c in cur_df.columns])
    if not active_features:
        raise DriftSchemaError("No common feature columns found between reference and comparison datasets.")

    feature_results = []
    distributions = {}

    for f in active_features:
        r_vals, r_excluded = _clean_series(ref_df[f], f)
        c_vals, c_excluded = _clean_series(cur_df[f], f)

        if len(r_vals) >= 5 and len(c_vals) >= 5:
            ks_res = ks_2samp(r_vals, c_vals)
            ks_stat = float(ks_res.statistic)
            ks_p = float(ks_res.pvalue)
            ks_sig = bool(ks_p < ks_alpha)
        else:
            ks_stat, ks_p, ks_sig = None, None, False

        psi, edge_note = compute_psi(r_vals, c_vals, n_bins=10)
        psi_stat = _psi_status(psi, edge_note, psi_moderate, psi_significant)

        # Shared histogram bins for visual comparison (handle constant arrays safely)
        if len(r_vals) and len(c_vals):
            combined = np.concatenate([r_vals, c_vals])
            lo, hi = float(combined.min()), float(combined.max())
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
        else:
            lo, hi = 0.0, 1.0

        edges = np.linspace(lo, hi, 16)
        r_hist, _ = np.histogram(r_vals, bins=edges)
        c_hist, _ = np.histogram(c_vals, bins=edges)
        r_norm = r_hist / max(len(r_vals), 1)
        c_norm = c_hist / max(len(c_vals), 1)

        distributions[f] = [
            {
                "bin": f"{edges[i]:.1f}",
                "reference_pct": round(float(r_norm[i] * 100), 2),
                "comparison_pct": round(float(c_norm[i] * 100), 2),
            }
            for i in range(len(edges) - 1)
        ]

        feature_results.append({
            "feature": f,
            "ref_n": int(len(r_vals)),
            "cur_n": int(len(c_vals)),
            "ref_excluded": r_excluded,
            "cur_excluded": c_excluded,
            "ref_mean": round(float(np.mean(r_vals)), 3) if len(r_vals) else None,
            "cur_mean": round(float(np.mean(c_vals)), 3) if len(c_vals) else None,
            "ref_std": round(float(np.std(r_vals, ddof=1)), 3) if len(r_vals) > 1 else None,
            "cur_std": round(float(np.std(c_vals, ddof=1)), 3) if len(c_vals) > 1 else None,
            "psi": round(psi, 4) if psi is not None else None,
            "psi_status": psi_stat,
            "ks_statistic": round(ks_stat, 4) if ks_stat is not None else None,
            "ks_pvalue": round(ks_p, 4) if ks_p is not None else None,
            "ks_significant": ks_sig,
        })

    n_moderate = sum(1 for r in feature_results if r["psi_status"] == "moderate_drift")
    n_significant = sum(1 for r in feature_results if r["psi_status"] == "significant_drift")
    n_insufficient = sum(1 for r in feature_results if r["psi_status"] in ("insufficient_samples", "constant_reference", "insufficient_unique_bins"))
    n_ks_sig = sum(1 for r in feature_results if r["ks_significant"])

    return {
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_name": ref_name,
        "comparison_name": cur_name,
        "reference_sha256": ref_id or _frame_sha256(ref_df, active_features),
        "comparison_sha256": cur_id or _frame_sha256(cur_df, active_features),
        "reference_rows": int(len(ref_df)),
        "comparison_rows": int(len(cur_df)),
        "thresholds": {
            "psi_moderate": float(psi_moderate),
            "psi_significant": float(psi_significant),
            "ks_alpha": float(ks_alpha),
        },
        "summary": {
            "total_features": len(active_features),
            "moderate_psi_features": n_moderate,
            "significant_psi_features": n_significant,
            "insufficient_or_constant_features": n_insufficient,
            "ks_significant_features": n_ks_sig,
        },
        "features": feature_results,
        "distributions": distributions,
        "caveat": (
            "Covariate drift (PSI / KS test) measures shifts in input feature distributions P(X) only, "
            "whereas concept drift refers to changes in the input-to-outcome relationship P(Y|X). "
            "Detecting input drift does NOT prove model performance has degraded, and unlabeled comparison "
            "datasets cannot be used to compute accuracy or recall."
        ),
    }


def drift_to_csv(report: dict) -> str:
    """Serialize a drift analysis report to CSV."""
    t = report["thresholds"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["DiaPredict Covariate Drift Report"])
    w.writerow(["Analyzed UTC", report["analyzed_at_utc"]])
    w.writerow(["Reference Dataset", report["reference_name"], f"rows={report['reference_rows']}", f"sha256={report['reference_sha256'][:16]}..."])
    w.writerow(["Comparison Dataset", report["comparison_name"], f"rows={report['comparison_rows']}", f"sha256={report['comparison_sha256'][:16]}..."])
    w.writerow(["Thresholds", f"PSI moderate>={t['psi_moderate']}", f"PSI significant>={t['psi_significant']}", f"KS alpha={t['ks_alpha']}"])
    w.writerow(["Caveat", report["caveat"]])
    w.writerow([])

    w.writerow([
        "Feature", "Ref Valid N", "Ref Excluded", "Comp Valid N", "Comp Excluded",
        "Ref Mean", "Ref SD", "Comp Mean", "Comp SD", "PSI", "PSI Status",
        "KS Statistic", "KS p-value", "KS Significant",
    ])
    for f in report["features"]:
        w.writerow([
            f["feature"], f["ref_n"], f["ref_excluded"], f["cur_n"], f["cur_excluded"],
            f["ref_mean"], f["ref_std"], f["cur_mean"], f["cur_std"],
            f["psi"], f["psi_status"], f["ks_statistic"], f["ks_pvalue"], f["ks_significant"],
        ])
    return buf.getvalue()
