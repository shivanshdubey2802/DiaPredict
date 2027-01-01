import json

import numpy as np
import pytest

from src.config import MODEL_FILES, REPORT_NAME
from src.evaluate import comparison_table, evaluate_model
from src.train import models_are_usable, train_all


def test_training_creates_artifacts(trained):
    d, report = trained
    for f in MODEL_FILES.values():
        assert (d / f).exists()
    assert (d / REPORT_NAME).exists()
    assert set(report["models"]) == set(MODEL_FILES)
    assert report["n_train"] + report["n_test"] == 768
    assert models_are_usable(d)


def test_report_metrics_are_valid_probabilities(trained):
    _, report = trained
    for r in report["models"].values():
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert 0.0 <= r["test_metrics"][k] <= 1.0
        assert r["test_metrics"]["roc_auc"] > 0.6  # clearly better than chance


def test_report_json_matches_fresh_evaluation(trained, models, split):
    d, _ = trained
    saved = json.loads((d / REPORT_NAME).read_text())
    _, X_test, _, y_test = split
    for name, m in models.items():
        fresh = evaluate_model(m, X_test, y_test)
        assert saved["models"][name]["test_metrics"]["roc_auc"] == pytest.approx(fresh["roc_auc"])


def test_comparison_table_and_confusion_counts(models, split):
    _, X_test, _, y_test = split
    t = comparison_table(models, X_test, y_test)
    assert list(t.index) == list(MODEL_FILES)
    r = evaluate_model(models["Random Forest"], X_test, y_test)
    assert r["tn"] + r["fp"] + r["fn"] + r["tp"] == len(y_test)


def test_lower_threshold_does_not_reduce_recall(models, split):
    _, X_test, _, y_test = split
    m = models["Logistic Regression"]
    assert evaluate_model(m, X_test, y_test, 0.3)["recall"] >= evaluate_model(m, X_test, y_test, 0.7)["recall"]


def test_invalid_threshold_rejected(models, split):
    _, X_test, _, y_test = split
    with pytest.raises(ValueError):
        evaluate_model(models["Logistic Regression"], X_test, y_test, threshold=1.5)


def test_training_is_reproducible(tmp_path, models, split):
    train_all(models_dir=tmp_path, fast=True, verbose=False, save_figures=False)
    from src.predict import load_all_models
    again = load_all_models(tmp_path)
    _, X_test, _, _ = split
    for name in models:
        assert np.allclose(models[name].predict_proba(X_test), again[name].predict_proba(X_test))
