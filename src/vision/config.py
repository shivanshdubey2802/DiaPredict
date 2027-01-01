"""Configuration and governance metadata for DiaPredict Vision Lab."""
from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APTOS_DIR = PROJECT_ROOT / "data" / "aptos2019"

VISION_MODELS_DIR = PROJECT_ROOT / "models" / "vision"
VISION_CONFIG_PATH = VISION_MODELS_DIR / "vision_config.json"
CHECKPOINT_PATH = VISION_MODELS_DIR / "efficientnet_b0_aptos.pt"
EVAL_REPORT_PATH = VISION_MODELS_DIR / "vision_evaluation.json"
EXPERIMENTS_PATH = VISION_MODELS_DIR / "vision_experiments.json"
TRAINING_STATUS_PATH = VISION_MODELS_DIR / "training_status.json"


def get_aptos_dir(override: str | Path | None = None) -> Path:
    """Resolve APTOS 2019 dataset directory from override -> env var -> saved config -> default."""
    if override:
        return Path(override)
    env_dir = os.getenv("APTOS_DATASET_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if VISION_CONFIG_PATH.exists():
        try:
            cfg = json.loads(VISION_CONFIG_PATH.read_text(encoding="utf-8"))
            if cfg.get("dataset_dir"):
                return Path(cfg["dataset_dir"])
        except Exception:
            pass
    return DEFAULT_APTOS_DIR


def save_aptos_dir(dataset_dir: str | Path) -> Path:
    """Persist user-selected APTOS 2019 dataset directory."""
    VISION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    p = Path(dataset_dir).resolve()
    VISION_CONFIG_PATH.write_text(json.dumps({"dataset_dir": str(p)}, indent=2), encoding="utf-8")
    return p


APTOS_DIR = DEFAULT_APTOS_DIR
APTOS_CSV = APTOS_DIR / "train.csv"
APTOS_IMAGES_DIR = APTOS_DIR / "train_images"

DR_CLASSES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR",
}

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VISION_SEED = 42

VISION_DISCLAIMER = (
    "Educational computer vision tool only. Retinal image classification estimates diabetic "
    "retinopathy severity and does NOT diagnose diabetes. Outputs are not clinically validated "
    "for diagnosis or treatment decisions; consult a qualified healthcare professional."
)

APTOS_GOVERNANCE = {
    "dataset_name": "APTOS 2019 Blindness Detection",
    "source": "Asia Pacific Tele-Ophthalmology Society (APTOS) / Aravind Eye Hospital (Kaggle, 2019)",
    "url": "https://www.kaggle.com/competitions/aptos2019-blindness-detection",
    "terms_and_restrictions": (
        "Distributed under the Kaggle APTOS 2019 competition rules (non-commercial research and "
        "educational use; redistribution of raw dataset files is not permitted). Users must accept "
        "the competition terms on Kaggle and place train.csv and train_images/ locally."
    ),
    "population_limitations": (
        "Images were collected in rural screening clinics in India using multiple fundus camera "
        "models with varying illumination and artifacts; class distribution is heavily imbalanced "
        "(dominated by Class 0 and Class 2). Performance may not generalize to other cameras or cohorts."
    ),
}
