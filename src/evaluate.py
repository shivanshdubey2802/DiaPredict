"""Model evaluation: metrics, comparison table, ROC / confusion-matrix figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                 "f1": "F1-score", "roc_auc": "ROC-AUC"}


def positive_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def evaluate_model(model, X, y, threshold: float = 0.5) -> dict:
    """Metrics for one fitted pipeline. Class = (P(diabetes) >= threshold)."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1 (exclusive).")
    proba = positive_proba(model, X)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "threshold": float(threshold),
    }


def comparison_table(models: dict, X, y, threshold: float = 0.5) -> pd.DataFrame:
    rows = {name: evaluate_model(m, X, y, threshold) for name, m in models.items()}
    df = pd.DataFrame(rows).T
    df = df.rename(columns={"fn": "false_negatives", "fp": "false_positives"})
    cols = METRICS + ["specificity", "false_negatives", "false_positives"]
    df = df[cols].astype({"false_negatives": int, "false_positives": int})
    df.index.name = "model"
    return df


def roc_points(model, X, y):
    proba = positive_proba(model, X)
    fpr, tpr, _ = roc_curve(y, proba)
    return fpr, tpr, float(roc_auc_score(y, proba))


# ------------------------------------------------------------------- plotly figures
def comparison_bar_fig(table: pd.DataFrame, metrics=None) -> go.Figure:
    metrics = metrics or METRICS
    long = table[metrics].reset_index().melt(id_vars="model", var_name="metric", value_name="score")
    long["metric"] = long["metric"].map(METRIC_LABELS)
    fig = px.bar(long, x="metric", y="score", color="model", barmode="group",
                 text=long["score"].round(3), template="plotly_white",
                 title="Model comparison on the held-out test set")
    fig.update_yaxes(range=[0, 1.05], title="Score")
    fig.update_xaxes(title="")
    fig.update_traces(textposition="outside")
    return fig


def roc_fig(models: dict, X, y) -> go.Figure:
    fig = go.Figure()
    for name, m in models.items():
        fpr, tpr, auc = roc_points(m, X, y)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                             line=dict(dash="dash", color="grey")))
    fig.update_layout(template="plotly_white", title="ROC curves (test set)",
                      xaxis_title="False positive rate", yaxis_title="True positive rate (recall)")
    return fig


def confusion_fig(metrics: dict, title: str = "") -> go.Figure:
    z = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    fig = px.imshow(z, text_auto=True, color_continuous_scale="Blues",
                    x=["Pred: No diabetes", "Pred: Diabetes"],
                    y=["Actual: No diabetes", "Actual: Diabetes"], title=title)
    fig.update_layout(template="plotly_white", coloraxis_showscale=False, height=330,
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


# ----------------------------------------------------------- static (matplotlib) PNGs
def save_static_figures(models: dict, X, y, out_dir: str | Path, threshold: float = 0.5) -> list[Path]:
    """Save ROC and confusion-matrix PNGs (matplotlib) for the README."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, m in models.items():
        fpr, tpr, auc = roc_points(m, X, y)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(loc="lower right")
    p = out_dir / "roc_curves.png"
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, models.items()):
        r = evaluate_model(m, X, y, threshold)
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=13)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"]); ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        ax.set_title(name)
    fig.tight_layout()
    p = out_dir / "confusion_matrices.png"
    fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    return paths
