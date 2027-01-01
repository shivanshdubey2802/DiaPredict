import numpy as np
import pytest

from src.config import FEATURES
from src import explainability as xai


def test_permutation_importance_table(models, split):
    _, X_test, _, y_test = split
    t = xai.permutation_importance_table(models["Random Forest"], X_test, y_test, n_repeats=5)
    assert set(t["feature"]) == set(FEATURES)
    assert t["importance_mean"].is_monotonic_decreasing
    assert t["importance_mean"].iloc[0] > 0
    assert t.iloc[0]["feature"] == "Glucose"  # holds for this dataset; documented in README


def test_importance_is_reproducible(models, split):
    _, X_test, _, y_test = split
    a = xai.permutation_importance_table(models["Logistic Regression"], X_test, y_test, 5)
    b = xai.permutation_importance_table(models["Logistic Regression"], X_test, y_test, 5)
    assert np.allclose(a["importance_mean"], b["importance_mean"])


def test_local_effects(models, valid_patient, ranges):
    ref = xai.reference_values(ranges)
    t = xai.local_effects(models["Logistic Regression"], valid_patient, ref, ranges)
    assert set(t["feature"]) == set(FEATURES)
    assert 0 <= t.attrs["probability"] <= 1
    # Glucose 140 is above median -> raising effect on a logistic model
    assert t.loc[t["feature"] == "Glucose", "delta_probability"].iloc[0] > 0


def test_what_if_curve_monotone_for_logistic_glucose(models, valid_patient, ranges):
    c = xai.what_if_curve(models["Logistic Regression"], valid_patient, "Glucose", ranges)
    assert len(c) > 10 and c["probability"].between(0, 1).all()
    assert c["probability"].iloc[-1] > c["probability"].iloc[0]


def test_what_if_unknown_feature(models, valid_patient, ranges):
    with pytest.raises(ValueError):
        xai.what_if_curve(models["Random Forest"], valid_patient, "Height", ranges)


def test_model_agreement_and_lr_coefficients(models, valid_patient, ranges):
    t = xai.model_agreement(models, valid_patient, ranges=ranges)
    assert len(t) == 3 and "agrees_with_majority" in t
    lr = xai.lr_coefficients(models["Logistic Regression"])
    assert set(lr["feature"]) == set(FEATURES)


def test_xai_api_endpoints_caching_and_compatibility():
    from fastapi.testclient import TestClient
    from backend.main import app

    with TestClient(app) as client:
        # Without a dataset, XAI endpoints must return 409 rather than fabricating results
        assert client.get("/api/explainability/global?model_name=Random%20Forest&n_repeats=5").status_code == 409
        assert client.get("/api/explainability/coefficients").status_code == 409
        assert client.get("/api/explainability/test-records").status_code == 409

        # Load Pima and verify all 4 XAI endpoints + caching
        assert client.post("/api/dataset/load-sample").status_code == 200
        g1 = client.get("/api/explainability/global?model_name=Random%20Forest&n_repeats=5")
        assert g1.status_code == 200
        assert g1.json()["cached"] is False
        assert g1.json()["sampled"] is False

        g2 = client.get("/api/explainability/global?model_name=Random%20Forest&n_repeats=5")
        assert g2.status_code == 200
        assert g2.json()["cached"] is True

        coef = client.get("/api/explainability/coefficients")
        assert coef.status_code == 200
        assert len(coef.json()["lr_coefficients"]) == 8

        assert client.get("/api/explainability/global?model_name=UnknownModel&n_repeats=5").status_code == 400

        tr = client.get("/api/explainability/test-records?limit=5")
        assert tr.status_code == 200
        rec = tr.json()["records"][0]["features"]
        loc = client.post(
            "/api/explainability/local",
            json={"patient": rec, "model_name": "Random Forest", "threshold": 0.5, "what_if_feature": "Glucose"},
        )
        assert loc.status_code == 200
        assert len(loc.json()["shapley"]["contributions"]) == 8
        assert client.get("/api/explainability/uncertainty?band=0.1").status_code == 200
