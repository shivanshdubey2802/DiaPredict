"""Tests for DiaPredict Vision Lab (image validation, quality checks, evaluation math,
Grad-CAM hooks, and FastAPI endpoints)."""
import io

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from src.vision.evaluate import compute_vision_metrics
from src.vision.gradcam import generate_gradcam
from src.vision.model import preprocess_pil_to_tensor
from src.vision.quality import ImageValidationError, apply_perturbation, assess_image_quality, validate_and_load_image


def _make_png_bytes(w: int = 256, h: int = 256) -> bytes:
    arr = np.random.default_rng(42).integers(40, 200, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_image_validation_and_quality():
    raw = _make_png_bytes(300, 300)
    img = validate_and_load_image(raw, "retina.png")
    q = assess_image_quality(img)
    assert q["width"] == 300 and q["height"] == 300
    assert q["resolution_ok"] is True
    assert q["blur_laplacian_var"] > 0

    blurred = apply_perturbation(img, "gaussian_blur", 9)
    assert assess_image_quality(blurred)["blur_laplacian_var"] < q["blur_laplacian_var"]

    with pytest.raises(ImageValidationError):
        validate_and_load_image(raw, "bad.gif")
    with pytest.raises(ImageValidationError):
        validate_and_load_image(b"not-an-image", "corrupt.png")


def test_vision_evaluation_metrics():
    y_true = np.array([0, 1, 2, 3, 4, 0, 2, 4])
    y_proba = np.eye(5)[[0, 1, 2, 3, 4, 0, 2, 4]]
    m = compute_vision_metrics(y_true, y_proba)
    assert m["accuracy"] == 1.0
    assert m["balanced_accuracy"] == 1.0
    assert m["quadratic_weighted_kappa"] == 1.0
    assert m["macro_f1"] == 1.0
    assert len(m["confusion_matrix"]) == 5


def test_gradcam_real_pytorch_hooks():
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1), nn.ReLU())
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(8, 5)

        def forward(self, x):
            x = self.features(x)
            x = self.pool(x).flatten(1)
            return self.fc(x)

    img = validate_and_load_image(_make_png_bytes(224, 224), "test.png")
    tensor = preprocess_pil_to_tensor(img)
    net = TinyNet()
    net.eval()
    res = generate_gradcam(net, tensor, img, target_class=2)
    assert res["target_class"] == 2
    assert res["heatmap_data_url"].startswith("data:image/png;base64,")
    assert res["overlay_data_url"].startswith("data:image/png;base64,")


def test_vision_api_endpoints(tmp_path, monkeypatch):
    with TestClient(app) as client:
        r_status = client.get("/api/vision/status")
        assert r_status.status_code == 200
        st = r_status.json()
        assert "classes" in st
        assert "missing_files" in st["dataset"]

        r_train = client.get("/api/vision/training-status")
        assert r_train.status_code == 200
        assert r_train.json()["status"] in ("idle", "running", "completed", "failed")

        raw = _make_png_bytes(256, 256)
        r_qual = client.post("/api/vision/inspect-quality", files={"file": ("eye.png", raw, "image/png")})
        assert r_qual.status_code == 200
        assert r_qual.json()["quality"]["width"] == 256

        r_pred = client.post("/api/vision/predict", files={"file": ("eye.png", raw, "image/png")})
        assert r_pred.status_code == 200
        # Since APTOS checkpoint is not present, must honestly report pending_model
        pred_d = r_pred.json()
        assert pred_d["status"] in ("pending_model", "ready")
        assert pred_d["preprocessing"]["target_size"] == "224x224"
        assert pred_d["preview_data_url"].startswith("data:image/png;base64,")

        r_bad = client.post("/api/vision/predict", files={"file": ("eye.txt", b"hello", "text/plain")})
        assert r_bad.status_code == 422

        r_rob = client.post("/api/vision/robustness", files={"file": ("eye.png", raw, "image/png")})
        assert r_rob.status_code == 200
        assert len(r_rob.json()["conditions"]) == 6

        r_eval = client.get("/api/vision/evaluation")
        assert r_eval.status_code == 200

        r_exp = client.get("/api/vision/experiments")
        assert r_exp.status_code == 200

        # Non-existent folder rejected
        r_bad_dir = client.post("/api/vision/dataset-path", json={"dataset_dir": "Z:/no_such_aptos_dir_123"})
        assert r_bad_dir.status_code == 422

        # Training blocked when dataset validation fails
        monkeypatch.setenv("APTOS_DATASET_DIR", str(tmp_path / "missing_aptos"))
        r_train_block = client.post("/api/vision/train", json={"epochs": 1, "batch_size": 8, "cpu_lite": True})
        assert r_train_block.status_code == 422


def test_aptos_dataset_deep_validation_counts(tmp_path):
    from src.vision.dataset import validate_aptos_dataset

    img_dir = tmp_path / "train_images"
    img_dir.mkdir()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(img_dir / "img_ok.png")

    csv_text = (
        "id_code,diagnosis\n"
        "img_ok,2\n"
        "img_ok,2\n"
        "img_missing,1\n"
        "img_badlabel,9\n"
    )
    (tmp_path / "train.csv").write_text(csv_text, encoding="utf-8")

    res = validate_aptos_dataset(tmp_path)
    assert res["n_rows"] == 4
    assert res["duplicate_entries"] == 1
    assert res["invalid_labels"] == 1
    assert res["missing_images"] == 2  # img_missing + img_badlabel have no files
    assert res["valid_images"] == 2    # both img_ok rows have valid file & label
    assert res["corrupt_images"] == 0
    assert res["duplicate_files"] == 0
    assert res["validation_passed"] is False

    # Add a corrupt image + duplicate extension file -> both must be flagged
    (img_dir / "img_ok.jpg").write_bytes(b"corrupt-bytes")
    (tmp_path / "train.csv").write_text("id_code,diagnosis\nimg_ok,2\n", encoding="utf-8")
    res2 = validate_aptos_dataset(tmp_path)
    assert res2["duplicate_files"] == 1
    assert res2["validation_passed"] is False


def test_aptos_5_item_validation_and_resolve_local_folder(tmp_path):
    from src.vision.config import VISION_CONFIG_PATH
    from src.vision.dataset import validate_aptos_dataset

    aptos = tmp_path / "aptos2019"
    (aptos / "train_images").mkdir(parents=True)
    (aptos / "test_images").mkdir(parents=True)
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(aptos / "train_images" / "t1.png")
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(aptos / "test_images" / "q1.png")
    (aptos / "train.csv").write_text("id_code,diagnosis\nt1,2\n", encoding="utf-8")
    (aptos / "test.csv").write_text("id_code\nq1\n", encoding="utf-8")
    (aptos / "sample_submission.csv").write_text("id_code,diagnosis\nq1,0\n", encoding="utf-8")

    res = validate_aptos_dataset(aptos)
    assert res["validation_passed"] is True
    assert res["n_rows"] == 1 and res["n_test_rows"] == 1 and res["n_sample_submission_rows"] == 1
    assert res["n_images"] == 1 and res["n_test_images"] == 1
    assert len(res["required_items"]) == 5

    # Missing test image reference in test.csv must trigger validation failure
    (aptos / "test.csv").write_text("id_code\nq1\nq_missing\n", encoding="utf-8")
    res_bad_test = validate_aptos_dataset(aptos)
    assert res_bad_test["validation_passed"] is False
    assert any("test_images/" in msg for msg in res_bad_test["validation_errors"])
    (aptos / "test.csv").write_text("id_code\nq1\n", encoding="utf-8")

    prev_cfg = VISION_CONFIG_PATH.read_text(encoding="utf-8") if VISION_CONFIG_PATH.exists() else None
    try:
        with TestClient(app) as client:
            r_res = client.post(
                "/api/vision/resolve-local-folder",
                json={"folder_name": "aptos2019", "candidate_path": str(aptos)},
            )
            assert r_res.status_code == 200
            d = r_res.json()
            assert d["matched"] is True
            assert d["dataset"]["validation_passed"] is True

            r_samp = client.get("/api/vision/sample-images?limit=2")
            assert r_samp.status_code == 200
            samples = r_samp.json()["samples"]
            assert len(samples) == 1
            assert samples[0]["id_code"] == "t1"
            assert samples[0]["diagnosis"] == 2
    finally:
        if prev_cfg is not None:
            VISION_CONFIG_PATH.write_text(prev_cfg, encoding="utf-8")
        elif VISION_CONFIG_PATH.exists():
            VISION_CONFIG_PATH.unlink()
