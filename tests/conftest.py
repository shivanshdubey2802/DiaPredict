import pytest

from src.preprocessing import feature_ranges, load_data, split_data
from src.predict import load_all_models
from src.train import train_all


@pytest.fixture(scope="session")
def df():
    return load_data()


@pytest.fixture(scope="session")
def split(df):
    return split_data(df)


@pytest.fixture(scope="session")
def ranges(df):
    return feature_ranges(df)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Fast-mode training into a temp dir (never touches the shipped models/)."""
    d = tmp_path_factory.mktemp("models")
    report = train_all(models_dir=d, fast=True, verbose=False, save_figures=False)
    return d, report


@pytest.fixture(scope="session")
def models(trained):
    return load_all_models(trained[0])


@pytest.fixture()
def valid_patient():
    return {"Pregnancies": 2, "Glucose": 140, "BloodPressure": 80, "SkinThickness": 30,
            "Insulin": 120, "BMI": 32.5, "DiabetesPedigreeFunction": 0.5, "Age": 45}
