"""Central configuration for DiaPredict (paths, feature lists, constants)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ALT_DATA_PATH = PROJECT_ROOT / "data" / "diabetes" / "diabetes.csv"
_DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "diabetes.csv"
DATA_PATH = _ALT_DATA_PATH if _ALT_DATA_PATH.exists() else _DEFAULT_DATA_PATH
MODELS_DIR = PROJECT_ROOT / "models"
REPORT_NAME = "training_report.json"

TARGET = "Outcome"
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# A value of 0 is physiologically impossible for these columns, so it is a
# missing-value code. Pregnancies = 0 is a valid value and is NOT treated as missing.
ZERO_INVALID = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
ZERO_VALID = ["Pregnancies", "DiabetesPedigreeFunction", "Age"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "SVM (RBF)": "svm_rbf.joblib",
}

COLORS = {0: "#2a9d8f", 1: "#e76f51"}
OUTCOME_LABELS = {0: "No diabetes (0)", 1: "Diabetes (1)"}

DISCLAIMER = (
    "Educational research tool only. Model outputs are not clinically validated and must not be "
    "used for diagnosis or treatment decisions. Consult a qualified healthcare professional."
)
