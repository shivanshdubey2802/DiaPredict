"""Descriptive health analytics and interactive Plotly figures (all computed from the data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import COLORS, FEATURES, OUTCOME_LABELS, TARGET, ZERO_INVALID

AGE_BINS = [20, 30, 40, 50, 60, 120]
AGE_LABELS = ["21-30", "31-40", "41-50", "51-60", "61+"]
_COLOR_MAP = {OUTCOME_LABELS[0]: COLORS[0], OUTCOME_LABELS[1]: COLORS[1]}


def clean_for_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of df with invalid zeros set to NaN (so averages use measured values only)."""
    out = df.copy()
    out[ZERO_INVALID] = out[ZERO_INVALID].replace(0, np.nan)
    return out


def _labelled(df: pd.DataFrame) -> pd.DataFrame:
    out = clean_for_analysis(df)
    out["Outcome label"] = out[TARGET].map(OUTCOME_LABELS)
    return out


def summary_metrics(df: pd.DataFrame) -> dict:
    c = clean_for_analysis(df)
    n_pos = int((df[TARGET] == 1).sum())
    n_neg = int((df[TARGET] == 0).sum())
    return {
        "total": int(len(df)), "positive": n_pos, "negative": n_neg,
        "positive_pct": 100 * n_pos / len(df),
        "avg_glucose": float(c["Glucose"].mean()), "avg_bmi": float(c["BMI"].mean()),
        "avg_age": float(df["Age"].mean()),
        "by_outcome": c.groupby(TARGET)[["Glucose", "BMI", "Age", "BloodPressure", "Insulin"]].mean(),
    }


def age_group_table(df: pd.DataFrame) -> pd.DataFrame:
    c = clean_for_analysis(df)
    c["Age group"] = pd.cut(c["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    g = c.groupby("Age group", observed=True)
    out = g.agg(records=(TARGET, "size"), positives=(TARGET, "sum"),
                avg_glucose=("Glucose", "mean"), avg_bmi=("BMI", "mean")).reset_index()
    out["positive_rate_pct"] = 100 * out["positives"] / out["records"]
    return out


def invalid_zero_table(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({"feature": ZERO_INVALID,
                      "zero_count": [int((df[f] == 0).sum()) for f in ZERO_INVALID]})
    t["zero_pct"] = 100 * t["zero_count"] / len(df)
    return t


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return clean_for_analysis(df)[FEATURES + [TARGET]].corr()  # pairwise, invalid zeros excluded


def correlation_with_outcome(df: pd.DataFrame) -> pd.Series:
    return correlation_matrix(df)[TARGET].drop(TARGET).sort_values(ascending=False)


# ------------------------------------------------------------------------ figures
def class_distribution_fig(df: pd.DataFrame) -> go.Figure:
    counts = df[TARGET].map(OUTCOME_LABELS).value_counts().reindex(list(OUTCOME_LABELS.values()))
    fig = px.pie(values=counts.values, names=counts.index, hole=0.45, color=counts.index,
                 color_discrete_map=_COLOR_MAP, template="plotly_white",
                 title="Class distribution")
    fig.update_traces(textinfo="value+percent")
    return fig


def histogram_fig(df: pd.DataFrame, column: str, nbins: int = 30) -> go.Figure:
    d = _labelled(df).dropna(subset=[column])
    fig = px.histogram(d, x=column, color="Outcome label", nbins=nbins, barmode="overlay",
                       opacity=0.65, marginal="box", color_discrete_map=_COLOR_MAP,
                       template="plotly_white", title=f"{column} distribution by outcome")
    return fig


def box_fig(df: pd.DataFrame, column: str) -> go.Figure:
    d = _labelled(df).dropna(subset=[column])
    return px.box(d, x="Outcome label", y=column, color="Outcome label", points="outliers",
                  color_discrete_map=_COLOR_MAP, template="plotly_white",
                  title=f"{column} by outcome").update_layout(showlegend=False)


def age_group_fig(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=table["Age group"], y=table["positive_rate_pct"], name="Diabetes-positive rate (%)",
                marker_color=COLORS[1], text=table["positive_rate_pct"].round(1), textposition="outside")
    fig.add_scatter(x=table["Age group"], y=table["records"], name="Records", yaxis="y2",
                    mode="lines+markers", line=dict(color="#264653"))
    fig.update_layout(template="plotly_white", title="Age-group analysis",
                      yaxis=dict(title="Positive rate (%)", range=[0, max(100, table['positive_rate_pct'].max() + 10)]),
                      yaxis2=dict(title="Records", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=-0.2))
    return fig


def correlation_fig(df: pd.DataFrame) -> go.Figure:
    fig = px.imshow(correlation_matrix(df), text_auto=".2f", color_continuous_scale="RdBu_r",
                    zmin=-1, zmax=1, aspect="auto", template="plotly_white",
                    title="Feature correlation matrix (Pearson; invalid zeros excluded)")
    return fig


def scatter_fig(df: pd.DataFrame, x: str = "Glucose", y: str = "BMI") -> go.Figure:
    d = _labelled(df).dropna(subset=[x, y])
    return px.scatter(d, x=x, y=y, color="Outcome label", color_discrete_map=_COLOR_MAP,
                      opacity=0.7, template="plotly_white", title=f"{y} vs {x}")


def invalid_zero_fig(df: pd.DataFrame) -> go.Figure:
    t = invalid_zero_table(df)
    fig = px.bar(t, x="feature", y="zero_count", text=t["zero_pct"].round(1).astype(str) + "%",
                 template="plotly_white", title="Zero values in columns where 0 is physiologically invalid")
    fig.update_traces(marker_color="#e9c46a", textposition="outside")
    fig.update_yaxes(title="Rows with value 0")
    return fig
