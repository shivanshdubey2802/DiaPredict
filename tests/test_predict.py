import math

import numpy as np
import pytest

from src.config import MODEL_FILES
from src.predict import (
    InputValidationError, load_model, predict_all, predict_one, validate_input,
)


def test_prediction_output_structure(models, valid_patient, ranges):
    r = predict_one(models["Random Forest"], valid_patient, ranges=ranges)
    assert r["prediction"] in (0, 1)
    assert 0.0 <= r["probability"] <= 1.0
    assert r["label"].endswith("diabetes risk")
    assert "not be used for diagnosis" in r["disclaimer"].lower()


@pytest.mark.parametrize("name", list(MODEL_FILES))
def test_every_model_predicts(models, name, valid_patient):
    assert 0 <= predict_one(models[name], valid_patient)["probability"] <= 1


def test_high_risk_profile_scores_higher_than_low_risk(models):
    low = {"Pregnancies": 1, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 25,
           "Insulin": 80, "BMI": 23, "DiabetesPedigreeFunction": 0.2, "Age": 24}
    high = {"Pregnancies": 8, "Glucose": 190, "BloodPressure": 90, "SkinThickness": 40,
            "Insulin": 250, "BMI": 40, "DiabetesPedigreeFunction": 1.2, "Age": 55}
    m = models["Logistic Regression"]
    assert predict_one(m, high)["probability"] > predict_one(m, low)["probability"]


def test_threshold_changes_class_not_probability(models, valid_patient):
    a = predict_one(models["Logistic Regression"], valid_patient, threshold=0.05)
    b = predict_one(models["Logistic Regression"], valid_patient, threshold=0.95)
    assert a["probability"] == pytest.approx(b["probability"])
    assert a["prediction"] == 1 and b["prediction"] == 0


def test_zero_in_invalid_column_treated_as_missing(models, valid_patient):
    zero = dict(valid_patient, Insulin=0)
    none = dict(valid_patient, Insulin=None)
    nan = dict(valid_patient, Insulin=float("nan"))
    p0 = predict_one(models["Random Forest"], zero)
    assert any("not physiologically valid" in w for w in p0["warnings"])
    assert p0["probability"] == pytest.approx(predict_one(models["Random Forest"], none)["probability"])
    assert p0["probability"] == pytest.approx(predict_one(models["Random Forest"], nan)["probability"])


def test_zero_pregnancies_is_valid(models, valid_patient):
    r = predict_one(models["Random Forest"], dict(valid_patient, Pregnancies=0))
    assert r["inputs"]["Pregnancies"] == 0


@pytest.mark.parametrize("field,bad", [
    ("Glucose", -5), ("Glucose", 9999), ("BMI", 0.5), ("Age", 0), ("Age", 200),
    ("Pregnancies", -1), ("Pregnancies", 2.5), ("Glucose", "abc"), ("BMI", True),
    ("Glucose", float("inf")), ("BloodPressure", [80]),
])
def test_invalid_values_rejected(models, valid_patient, field, bad):
    with pytest.raises(InputValidationError):
        predict_one(models["Random Forest"], dict(valid_patient, **{field: bad}))


@pytest.mark.parametrize("field", ["Pregnancies", "DiabetesPedigreeFunction", "Age"])
def test_required_fields_missing_rejected(valid_patient, field):
    v = dict(valid_patient)
    v.pop(field)
    with pytest.raises(InputValidationError, match="required"):
        validate_input(v)


def test_all_errors_reported_together(valid_patient):
    with pytest.raises(InputValidationError) as e:
        validate_input(dict(valid_patient, Glucose=-1, Age=500))
    assert len(e.value.errors) == 2


def test_non_mapping_input_rejected():
    with pytest.raises(InputValidationError):
        validate_input([1, 2, 3])


def test_unknown_field_warns_but_works(valid_patient):
    _, warnings = validate_input(dict(valid_patient, Foo=1))
    assert any("Foo" in w for w in warnings)


def test_out_of_training_range_warns(valid_patient, ranges):
    _, warnings = validate_input(dict(valid_patient, Glucose=500), ranges)
    assert any("outside the range" in w for w in warnings)


def test_invalid_threshold_rejected(models, valid_patient):
    with pytest.raises(ValueError):
        predict_one(models["Random Forest"], valid_patient, threshold=0)


def test_predict_all_returns_row_per_model(models, valid_patient):
    t = predict_all(models, valid_patient)
    assert list(t["model"]) == list(MODEL_FILES)


def test_unknown_model_name_rejected(trained):
    with pytest.raises(ValueError, match="Unknown model"):
        load_model("Magic Model", trained[0])
