import joblib
import numpy as np
import pytest

from src.config import MODEL_FILES
from src.predict import load_all_models, load_model


def test_models_load_and_match_original_predictions(trained, models, split):
    d, _ = trained
    _, X_test, _, _ = split
    reloaded = load_all_models(d)
    for name in MODEL_FILES:
        assert np.array_equal(models[name].predict(X_test), reloaded[name].predict(X_test))


def test_joblib_roundtrip(tmp_path, models, split):
    _, X_test, _, _ = split
    p = tmp_path / "m.joblib"
    joblib.dump(models["Random Forest"], p)
    again = joblib.load(p)
    assert np.allclose(models["Random Forest"].predict_proba(X_test), again.predict_proba(X_test))


def test_loading_missing_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model("Random Forest", tmp_path)


def test_shipped_models_load():
    """The committed models/ folder must load in this environment."""
    from src.config import MODELS_DIR
    from src.train import models_are_usable
    assert models_are_usable(MODELS_DIR)
    assert len(load_all_models(MODELS_DIR)) == 3
