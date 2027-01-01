import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, TARGET, ZERO_INVALID
from src.preprocessing import (
    ZeroToNaN, build_pipeline, build_preprocessor, data_quality_report, load_data, split_data,
)
from sklearn.linear_model import LogisticRegression


def test_load_data_shape_and_columns(df):
    assert df.shape == (768, 9)
    assert list(df.columns) == FEATURES + [TARGET]
    assert set(df[TARGET].unique()) == {0, 1}


def test_quality_report_matches_data(df):
    q = data_quality_report(df)
    assert q["n_rows"] == 768 and q["n_cols"] == 9
    assert sum(q["missing_values"].values()) == 0
    assert q["duplicate_rows"] == 0
    assert q["class_counts"] == {0: 500, 1: 268}
    assert q["invalid_zero_counts"]["Insulin"] == int((df["Insulin"] == 0).sum()) > 0
    assert "Pregnancies" not in q["invalid_zero_counts"]


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")


def test_load_missing_columns_raises(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"Glucose": [1, 2]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_data(p)


def test_load_non_numeric_raises(tmp_path, df):
    bad = df.copy().astype(object)
    bad.loc[0, "Glucose"] = "abc"
    p = tmp_path / "bad.csv"
    bad.to_csv(p, index=False)
    with pytest.raises(ValueError, match="non-numeric"):
        load_data(p)


def test_split_is_stratified_and_disjoint(split, df):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) + len(X_test) == len(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_is_reproducible(df):
    a = split_data(df)[1].index
    b = split_data(df)[1].index
    assert list(a) == list(b)


def test_zero_to_nan_only_zero():
    out = ZeroToNaN().fit_transform(np.array([[0.0, 5.0], [3.0, 0.0]]))
    assert np.isnan(out[0, 0]) and np.isnan(out[1, 1]) and out[0, 1] == 5.0


def test_pregnancy_zero_is_not_imputed(split):
    X_train, _, y_train, _ = split
    prep = build_preprocessor().fit(X_train)
    row = X_train.iloc[[0]].copy()
    row["Pregnancies"] = 0
    out = prep.transform(row)
    assert not np.isnan(out).any()
    names = list(prep.get_feature_names_out())
    preg_scaled = out[0, names.index("Pregnancies")]
    expected = (0 - X_train["Pregnancies"].mean()) / X_train["Pregnancies"].std(ddof=0)
    assert preg_scaled == pytest.approx(expected)


def test_invalid_zero_imputed_with_train_median(split):
    X_train, _, _, _ = split
    prep = build_preprocessor().fit(X_train)
    row = X_train.iloc[[0]].copy()
    row["Glucose"] = 0
    med_row = row.copy()
    med_row["Glucose"] = X_train["Glucose"].replace(0, np.nan).median()
    names = list(prep.get_feature_names_out())
    assert prep.transform(row)[0, names.index("Glucose")] == pytest.approx(
        prep.transform(med_row)[0, names.index("Glucose")])


def test_no_leakage_statistics_come_from_train_only(split, df):
    X_train, X_test, y_train, _ = split
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X_train, y_train)
    scaler = pipe.named_steps["preprocess"].named_transformers_["valid_zero"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(X_train["Pregnancies"].mean())
    assert scaler.mean_[0] != pytest.approx(df["Pregnancies"].mean(), abs=1e-9)
    imp = pipe.named_steps["preprocess"].named_transformers_["invalid_zero"].named_steps["impute"]
    assert imp.statistics_[0] == pytest.approx(X_train["Glucose"].replace(0, np.nan).median())
