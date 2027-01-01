"""Model explanations: permutation importance, local what-if analysis, model agreement.

These are explanations of how the MODELS behave, not medical or causal conclusions."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance

from .config import FEATURES, RANDOM_STATE, ZERO_INVALID
from .predict import predict_all, to_frame, validate_input


def permutation_importance_table(model, X, y, n_repeats: int = 30, scoring: str = "roc_auc",
                                 seed: int = RANDOM_STATE, max_samples: int | None = 2500) -> pd.DataFrame:
    """Drop in test ROC-AUC when one feature is randomly shuffled (higher = model relies on it more)."""
    X_eval, y_eval = X, y
    if max_samples is not None and len(X) > max_samples:
        from sklearn.model_selection import StratifiedShuffleSplit
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=seed)
        idx, _ = next(sss.split(X, y))
        X_eval = X.iloc[idx]
        y_eval = y.iloc[idx] if hasattr(y, "iloc") else y[idx]
    with joblib.parallel_config(n_jobs=1):
        r = permutation_importance(model, X_eval, y_eval, scoring=scoring, n_repeats=n_repeats,
                                   random_state=seed, n_jobs=1)
    return (pd.DataFrame({"feature": list(X.columns), "importance_mean": r.importances_mean,
                          "importance_std": r.importances_std})
            .sort_values("importance_mean", ascending=False).reset_index(drop=True))


def importance_comparison(models: dict, X, y, n_repeats: int = 30, max_samples: int | None = 2500) -> pd.DataFrame:
    frames = []
    for name, m in models.items():
        t = permutation_importance_table(m, X, y, n_repeats, max_samples=max_samples)
        t.insert(0, "model", name)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def importance_fig(table: pd.DataFrame, title: str = "Permutation importance (drop in test ROC-AUC)") -> go.Figure:
    t = table.sort_values("importance_mean")
    fig = px.bar(t, x="importance_mean", y="feature", error_x="importance_std", orientation="h",
                 template="plotly_white", title=title)
    fig.update_traces(marker_color="#264653")
    fig.update_xaxes(title="Mean decrease in ROC-AUC")
    fig.update_yaxes(title="")
    return fig


def importance_comparison_fig(comp: pd.DataFrame) -> go.Figure:
    order = comp.groupby("feature")["importance_mean"].mean().sort_values(ascending=False).index
    fig = px.bar(comp, x="feature", y="importance_mean", color="model", barmode="group",
                 error_y="importance_std", category_orders={"feature": list(order)},
                 template="plotly_white", title="Permutation importance across models")
    fig.update_yaxes(title="Mean decrease in ROC-AUC")
    return fig


def reference_values(ranges: dict, features: list[str] | None = None) -> dict:
    """Reference 'typical' profile = training median of valid observations."""
    feats = list(features) if features else list(FEATURES)
    return {f: float(ranges[f]["median"]) if f in ranges else 0.0 for f in feats}


def _sanitize_dynamic_values(values: dict, reference: dict, features: list[str]) -> dict[str, float]:
    clean: dict[str, float] = {}
    for f in features:
        v = values.get(f)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            clean[f] = float(reference[f])
        else:
            clean[f] = float(v)
    return clean


def local_effects(
    model,
    values,
    reference: dict,
    ranges: dict | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """For each feature: change in predicted probability when that feature alone is
    replaced by its reference (median) value. Positive = this value raises the estimate."""
    feats = list(features) if features else list(FEATURES)
    if feats == list(FEATURES):
        clean, _ = validate_input(values, ranges)
        p_full = float(model.predict_proba(to_frame(clean))[0, 1])
        rows = []
        for f in feats:
            alt = dict(clean)
            alt[f] = reference[f]
            p_alt = float(model.predict_proba(to_frame(alt))[0, 1])
            rows.append({"feature": f, "value": clean[f], "reference": reference[f],
                         "delta_probability": p_full - p_alt})
    else:
        clean = _sanitize_dynamic_values(values, reference, feats)
        batch = [clean] + [{**clean, f: float(reference[f])} for f in feats]
        preds = model.predict_proba(pd.DataFrame(batch, columns=feats))[:, 1]
        p_full = float(preds[0])
        rows = [
            {"feature": f, "value": clean[f], "reference": float(reference[f]),
             "delta_probability": p_full - float(preds[i + 1])}
            for i, f in enumerate(feats)
        ]
    out = pd.DataFrame(rows)
    out["abs_delta"] = out["delta_probability"].abs()
    out = out.sort_values("abs_delta", ascending=False).drop(columns="abs_delta").reset_index(drop=True)
    out.attrs["probability"] = p_full
    return out


def local_effects_fig(table: pd.DataFrame) -> go.Figure:
    t = table.sort_values("delta_probability")
    colors = np.where(t["delta_probability"] >= 0, "#e76f51", "#2a9d8f")
    fig = go.Figure(go.Bar(x=t["delta_probability"], y=t["feature"], orientation="h",
                           marker_color=colors))
    fig.update_layout(template="plotly_white", title="Effect on estimated probability vs. a typical (median) value",
                      xaxis_title="Change in P(diabetes)", yaxis_title="")
    return fig


def what_if_curve(
    model,
    values,
    feature: str,
    ranges: dict,
    n_points: int = 40,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Predicted probability as one feature varies over its training range (others fixed)."""
    feats = list(features) if features else list(FEATURES)
    if feature not in feats:
        raise ValueError(f"Unknown feature '{feature}'.")
    if feats == list(FEATURES):
        clean, _ = validate_input(values, ranges)
        base_frame = to_frame(clean)
    else:
        ref = reference_values(ranges, feats)
        clean = _sanitize_dynamic_values(values, ref, feats)
        base_frame = pd.DataFrame([clean], columns=feats)
    lo, hi = ranges[feature]["min"], ranges[feature]["max"]
    if lo == hi:
        grid = np.asarray([lo], dtype=float)
    else:
        grid = np.linspace(lo, hi, n_points)
        if feature in ("Pregnancies", "Age"):
            grid = np.unique(np.round(grid))
    frame = pd.concat([base_frame] * len(grid), ignore_index=True)
    frame[feature] = grid
    return pd.DataFrame({"x": grid, "probability": model.predict_proba(frame)[:, 1]})


def what_if_fig(curve: pd.DataFrame, feature: str, current_value) -> go.Figure:
    fig = px.line(curve, x="x", y="probability", template="plotly_white",
                  title=f"What-if: estimated probability as {feature} varies (other inputs fixed)")
    if current_value is not None and not (isinstance(current_value, float) and np.isnan(current_value)):
        fig.add_vline(x=current_value, line_dash="dash", line_color="#e76f51",
                      annotation_text="current input")
    fig.update_yaxes(range=[0, 1], title="P(diabetes)")
    fig.update_xaxes(title=feature)
    return fig


def model_agreement(
    models: dict,
    values,
    threshold: float = 0.5,
    ranges: dict | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    feats = list(features) if features else list(FEATURES)
    if feats == list(FEATURES):
        t = predict_all(models, values, threshold, ranges)
    else:
        ref = reference_values(ranges or {}, feats)
        clean = _sanitize_dynamic_values(values, ref, feats)
        frame = pd.DataFrame([clean], columns=feats)
        rows = []
        for name, m in models.items():
            proba = float(m.predict_proba(frame)[0, 1])
            pred = int(proba >= threshold)
            rows.append({
                "model": name,
                "probability": proba,
                "prediction": pred,
                "label": "Higher estimated diabetes risk" if pred == 1 else "Lower estimated diabetes risk",
                "threshold": threshold,
            })
        t = pd.DataFrame(rows)
    t["agrees_with_majority"] = t["prediction"] == int(t["prediction"].mean() >= 0.5)
    return t


def lr_coefficients(pipeline) -> pd.DataFrame:
    """Standardised logistic-regression coefficients (per 1 SD of each feature)."""
    if "preprocess" in pipeline.named_steps:
        names = pipeline.named_steps["preprocess"].get_feature_names_out()
    elif hasattr(pipeline, "feature_names_in_"):
        names = np.asarray(pipeline.feature_names_in_, dtype=str)
    else:
        names = np.asarray([f"f{i}" for i in range(len(pipeline.named_steps["model"].coef_[0]))], dtype=str)
    coef = pipeline.named_steps["model"].coef_[0]
    t = pd.DataFrame({"feature": names, "coefficient": coef, "odds_ratio_per_SD": np.exp(coef)})
    return t.sort_values("coefficient", key=np.abs, ascending=False).reset_index(drop=True)
