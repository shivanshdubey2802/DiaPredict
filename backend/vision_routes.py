"""Independent FastAPI routes for DiaPredict Vision Lab (retinal DR severity grading)."""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.vision.config import (
    APTOS_GOVERNANCE,
    CHECKPOINT_PATH,
    DEFAULT_APTOS_DIR,
    DR_CLASSES,
    EVAL_REPORT_PATH,
    EXPERIMENTS_PATH,
    PROJECT_ROOT,
    TRAINING_STATUS_PATH,
    VISION_DISCLAIMER,
    get_aptos_dir,
    save_aptos_dir,
)
from src.vision.dataset import dataset_status, run_dataset_integrity_report, validate_aptos_dataset

vision_router = APIRouter(prefix="/api/vision", tags=["vision-lab"])


class DatasetPathRequest(BaseModel):
    dataset_dir: str


class LocalFolderResolveRequest(BaseModel):
    folder_name: str
    candidate_path: str | None = None


class VisionTrainRequest(BaseModel):
    epochs: int = Field(5, ge=1, le=50)
    batch_size: int = Field(16, ge=2, le=128)
    lr: float = Field(3e-4, gt=1e-6, le=1e-1)
    seed: int = Field(42, ge=0, le=999999)
    cpu_lite: bool = True
    smoke_test: bool = False


def _img_to_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _external_inference_url() -> str:
    return os.getenv("VISION_INFERENCE_URL", "").strip().rstrip("/")


def _is_render_memory_limited() -> bool:
    return (
        os.getenv("RENDER", "").lower() == "true"
        and os.getenv("ALLOW_RENDER_VISION_INFERENCE", "0") != "1"
        and not _external_inference_url()
    )


async def _forward_to_external_vision(endpoint: str, raw: bytes, filename: str, content_type: str) -> dict:
    import httpx

    base = _external_inference_url()
    api_key = os.getenv("VISION_INFERENCE_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = f"{base}/{endpoint.lstrip('/')}"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                url,
                files={"file": (filename or "retinal.png", raw, content_type or "image/png")},
                headers=headers,
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail=f"External vision inference service timed out ({exc}).")
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"External vision inference service unreachable ({exc}).")
    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"External vision inference error ({resp.status_code}).")
    try:
        data = resp.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Invalid JSON from external vision inference service ({exc}).")
    if not isinstance(data, dict):
        raise HTTPException(status_code=502, detail="Unexpected response format from external vision inference service.")
    return data


def _read_training_mode() -> str | None:
    if not EVAL_REPORT_PATH.exists():
        return None
    try:
        ev = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        if ev.get("smoke_test"):
            return "smoke_test"
        if ev.get("cpu_lite"):
            return "cpu_lite"
        return "full"
    except Exception:
        return None


@vision_router.get("/status")
def get_vision_status():
    import importlib.metadata
    import importlib.util
    import sys

    torch_spec = importlib.util.find_spec("torch")
    tv_installed = importlib.util.find_spec("torchvision") is not None
    try:
        torch_ver = importlib.metadata.version("torch") if torch_spec is not None else None
    except importlib.metadata.PackageNotFoundError:
        torch_ver = None
    cuda_avail = bool(sys.modules["torch"].cuda.is_available()) if "torch" in sys.modules else False

    ds = dataset_status()
    ckpt_exists = CHECKPOINT_PATH.exists()
    ext_url = _external_inference_url()
    render_limited = _is_render_memory_limited()
    ready = bool(ext_url) or (ckpt_exists and tv_installed and not render_limited)
    training_mode = _read_training_mode()
    model_version = None
    if EVAL_REPORT_PATH.exists():
        try:
            model_version = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8")).get("model_version")
        except Exception:
            pass
    unavailable_reason = (
        "PyTorch + EfficientNet-B0 inference and Grad-CAM are disabled on Render Free Tier (512 MB RAM) to prevent out-of-memory restarts. Configure VISION_INFERENCE_URL for external PyTorch inference or run locally."
        if render_limited
        else None
    )
    return {
        "inference_ready": ready,
        "external_inference_configured": bool(ext_url),
        "render_memory_limited": render_limited,
        "inference_unavailable_reason": unavailable_reason,
        "dataset_validated": bool(ds.get("validation_passed")),
        "training_mode": training_mode,
        "status": (
            "ready_external_inference"
            if ext_url
            else (
                "ready"
                if ready
                else ("inference_unavailable_memory_limit" if render_limited else "pending_dataset_and_training")
            )
        ),
        "dataset": ds,
        "checkpoint_exists": ckpt_exists,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "model_version": model_version,
        "environment": {
            "torch": torch_ver,
            "torchvision_installed": tv_installed,
            "cuda_available": cuda_avail,
        },
        "classes": DR_CLASSES,
        "governance": APTOS_GOVERNANCE,
        "disclaimer": VISION_DISCLAIMER,
    }


@vision_router.post("/inspect-quality")
async def inspect_quality(file: UploadFile = File(...)):
    from src.vision.quality import ImageValidationError, assess_image_quality, validate_and_load_image

    raw = await file.read()
    try:
        img = validate_and_load_image(raw, filename=file.filename or "upload.png")
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    quality = assess_image_quality(img)
    return {
        "filename": file.filename,
        "quality": quality,
        "preview_data_url": _img_to_data_url(img.resize((224, 224))),
        "disclaimer": VISION_DISCLAIMER,
    }


@vision_router.post("/predict")
async def predict_retinal_image(file: UploadFile = File(...)):
    from src.vision.quality import ImageValidationError, assess_image_quality, validate_and_load_image

    raw = await file.read()
    try:
        img = validate_and_load_image(raw, filename=file.filename or "upload.png")
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    quality = assess_image_quality(img)
    preprocessed_preview = _img_to_data_url(img.resize((224, 224)))
    preprocessing_info = {
        "original_size": f"{img.size[0]}x{img.size[1]}",
        "target_size": "224x224",
        "color_space": "RGB",
        "normalization": "ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]",
        "tensor_shape": "[1, 3, 224, 224]",
    }
    if _external_inference_url():
        ext = await _forward_to_external_vision("/predict", raw, file.filename or "upload.png", file.content_type or "image/png")
        if ext.get("status") != "ready" or "predicted_class" not in ext:
            raise HTTPException(status_code=502, detail="External vision inference service returned an incomplete prediction payload.")
        return ext

    if _is_render_memory_limited():
        raise HTTPException(
            status_code=503,
            detail=(
                "Retinal image EfficientNet-B0 + Grad-CAM inference is unavailable on Render Free Tier (512 MB RAM) "
                "to prevent out-of-memory restarts. Run DiaPredict locally to execute PyTorch inference."
            ),
        )
    try:
        import torch
        from src.vision.gradcam import generate_gradcam
        from src.vision.model import load_trained_checkpoint, preprocess_pil_to_tensor

        loaded = load_trained_checkpoint(CHECKPOINT_PATH, device="cpu")
    except (MemoryError, OSError, ImportError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Retinal image inference is unavailable on this server due to memory or runtime "
                f"constraints ({type(exc).__name__}). PyTorch + EfficientNet-B0 requires >512 MB RAM."
            ),
        )
    if loaded is None:
        return {
            "status": "pending_model",
            "message": (
                "No trained EfficientNet-B0 checkpoint is available at models/vision/efficientnet_b0_aptos.pt. "
                "Place the APTOS 2019 dataset in data/aptos2019/ and run `python -m src.vision.train` to enable "
                "model inference and Grad-CAM. No fake predictions or heatmaps are generated."
            ),
            "quality": quality,
            "preprocessing": preprocessing_info,
            "preview_data_url": preprocessed_preview,
            "disclaimer": VISION_DISCLAIMER,
        }

    model, ckpt = loaded
    t0 = time.perf_counter()
    tensor = preprocess_pil_to_tensor(img)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(probs.argmax())
    gradcam = generate_gradcam(model, tensor, img, target_class=pred_idx)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "status": "ready",
        "model_version": ckpt.get("version", "efficientnet_b0"),
        "processing_time_ms": elapsed_ms,
        "predicted_class": pred_idx,
        "predicted_label": DR_CLASSES[pred_idx],
        "probabilities": [
            {"class_id": i, "class_name": DR_CLASSES[i], "probability": float(probs[i])}
            for i in range(len(DR_CLASSES))
        ],
        "quality": quality,
        "preprocessing": preprocessing_info,
        "preview_data_url": preprocessed_preview,
        "gradcam": gradcam,
        "disclaimer": VISION_DISCLAIMER,
    }


@vision_router.post("/robustness")
async def image_quality_robustness(file: UploadFile = File(...)):
    from src.vision.quality import (
        ImageValidationError,
        apply_perturbation,
        assess_image_quality,
        validate_and_load_image,
    )

    raw = await file.read()
    try:
        img = validate_and_load_image(raw, filename=file.filename or "upload.png")
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    specs = [
        ("original", 0.0, "Original (unperturbed)"),
        ("gaussian_blur", 5.0, "Gaussian Blur (k=5)"),
        ("gaussian_blur", 11.0, "Gaussian Blur (k=11)"),
        ("brightness", 0.6, "Low Brightness (0.6x)"),
        ("contrast", 0.6, "Reduced Contrast (0.6x)"),
        ("jpeg_compression", 20.0, "JPEG Compression (q=20)"),
    ]

    if _external_inference_url():
        ext = await _forward_to_external_vision("/robustness", raw, file.filename or "upload.png", file.content_type or "image/png")
        if not isinstance(ext.get("conditions"), list):
            raise HTTPException(status_code=502, detail="External vision robustness service returned an invalid payload.")
        return ext

    if _is_render_memory_limited():
        raise HTTPException(
            status_code=503,
            detail=(
                "Retinal image robustness inference is unavailable on Render Free Tier (512 MB RAM) "
                "to prevent out-of-memory restarts. Run DiaPredict locally to execute PyTorch inference."
            ),
        )
    try:
        import torch
        from src.vision.model import load_trained_checkpoint, preprocess_pil_to_tensor

        loaded = load_trained_checkpoint(CHECKPOINT_PATH, device="cpu")
    except (MemoryError, OSError, ImportError) as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Retinal image robustness inference is unavailable on this server due to memory or "
                f"runtime constraints ({type(exc).__name__}). PyTorch + EfficientNet-B0 requires >512 MB RAM."
            ),
        )
    base_pred = None
    results = []

    for p_type, level, label in specs:
        perturbed = img.copy() if p_type == "original" else apply_perturbation(img, p_type, level)
        q = assess_image_quality(perturbed)
        entry = {
            "condition": label,
            "blur_laplacian_var": q["blur_laplacian_var"],
            "brightness_mean": q["brightness_mean"],
            "contrast_std": q["contrast_std"],
            "predicted_class": None,
            "predicted_label": None,
            "top_probability": None,
            "stable_vs_original": None,
        }
        if loaded is not None:
            model, _ = loaded
            tensor = preprocess_pil_to_tensor(perturbed)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
            pred_idx = int(probs.argmax())
            if base_pred is None:
                base_pred = pred_idx
            entry["predicted_class"] = pred_idx
            entry["predicted_label"] = DR_CLASSES[pred_idx]
            entry["top_probability"] = round(float(probs[pred_idx]), 4)
            entry["stable_vs_original"] = bool(pred_idx == base_pred)
        results.append(entry)

    return {
        "model_loaded": loaded is not None,
        "conditions": results,
        "note": (
            "Technical quality indicators (blur, brightness, contrast) are measured directly on the "
            "uploaded image. Model prediction stability is populated only when a trained checkpoint is loaded."
        ),
    }


@vision_router.get("/evaluation")
def get_vision_evaluation():
    if not EVAL_REPORT_PATH.exists():
        return {
            "status": "pending",
            "message": (
                "No held-out evaluation report exists yet. Train EfficientNet-B0 on APTOS 2019 "
                "using `python -m src.vision.train` to generate held-out test metrics."
            ),
            "disclaimer": VISION_DISCLAIMER,
        }
    return json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))


@vision_router.get("/experiments")
def get_vision_experiments():
    if not EXPERIMENTS_PATH.exists():
        return {"status": "pending", "experiments": []}
    return {"status": "ready", "experiments": json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8"))}


@vision_router.get("/experiments/compare")
def compare_vision_experiments(exp_a: str, exp_b: str):
    if not EXPERIMENTS_PATH.exists():
        raise HTTPException(status_code=404, detail="No vision experiments recorded yet.")
    records = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8"))
    by_id = {r.get("experiment_id"): r for r in records if r.get("experiment_id")}
    if exp_a not in by_id or exp_b not in by_id:
        raise HTTPException(status_code=404, detail="One or both experiment IDs not found.")
    a, b = by_id[exp_a], by_id[exp_b]
    ta, tb = a.get("test_metrics", {}), b.get("test_metrics", {})
    deltas = {}
    for k in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "quadratic_weighted_kappa", "ovr_roc_auc"):
        va, vb = ta.get(k), tb.get(k)
        deltas[k] = round(float(vb) - float(va), 4) if (va is not None and vb is not None) else None
    return {"exp_a": a, "exp_b": b, "test_metric_deltas_b_minus_a": deltas}


@vision_router.get("/experiments/export")
def export_vision_experiments():
    records = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8")) if EXPERIMENTS_PATH.exists() else []
    return Response(
        content=json.dumps(records, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=diapredict_vision_experiments.json"},
    )


@vision_router.get("/training-status")
def get_vision_training_status():
    ds = dataset_status()
    training_mode = _read_training_mode()
    if not TRAINING_STATUS_PATH.exists():
        return {
            "status": "idle",
            "current_epoch": 0,
            "total_epochs": 0,
            "history": [],
            "dataset_available": bool(ds.get("available")),
            "dataset_validated": bool(ds.get("validation_passed")),
            "training_mode": training_mode,
            "stale_without_dataset": False,
        }
    data = json.loads(TRAINING_STATUS_PATH.read_text(encoding="utf-8"))
    data["dataset_available"] = bool(ds.get("available"))
    data["dataset_validated"] = bool(ds.get("validation_passed"))
    data["training_mode"] = data.get("training_mode") or training_mode
    data["stale_without_dataset"] = bool(data.get("status") == "completed" and not ds.get("validation_passed"))
    return data


@vision_router.post("/dataset-path")
def set_vision_dataset_path(body: DatasetPathRequest):
    raw = body.dataset_dir.strip()
    if os.name != "nt" and len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        raise HTTPException(
            status_code=422,
            detail=(
                f"Windows local path '{raw}' cannot be accessed by the remote Linux cloud server. "
                "Run DiaPredict locally on Windows to validate and train on local APTOS 2019 folders."
            ),
        )
    target = Path(raw) if raw else DEFAULT_APTOS_DIR
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=422, detail=f"Folder does not exist: {target}")
    saved = save_aptos_dir(target)
    return {"dataset": validate_aptos_dataset(saved, deep_image_check=False)}


@vision_router.post("/browse-folder")
def browse_vision_dataset_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Select APTOS 2019 Dataset Folder")
        root.destroy()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Native folder dialog unavailable ({exc}). Enter the folder path manually instead.",
        )

    if not selected:
        return {"cancelled": True}
    saved = save_aptos_dir(selected)
    return {"cancelled": False, "dataset": validate_aptos_dataset(saved, deep_image_check=False)}


@vision_router.post("/resolve-local-folder")
def resolve_local_vision_folder(body: LocalFolderResolveRequest):
    folder_name = Path(body.folder_name.strip()).name
    if not folder_name or folder_name in {".", ".."}:
        raise HTTPException(status_code=422, detail="Invalid folder name.")

    candidates: list[Path] = []
    if body.candidate_path and body.candidate_path.strip():
        p = Path(body.candidate_path.strip())
        candidates.append(p)
        if p.name != folder_name:
            candidates.append(p / folder_name)
    candidates.extend([
        Path("D:/Datasets") / folder_name,
        Path("D:/") / folder_name,
        PROJECT_ROOT / "data" / folder_name,
        Path.home() / "Datasets" / folder_name,
        Path.home() / "Downloads" / folder_name,
    ])

    for cand in candidates:
        try:
            if cand.exists() and cand.is_dir() and ((cand / "train.csv").exists() or (cand / "train_images").is_dir()):
                saved = save_aptos_dir(cand)
                return {
                    "matched": True,
                    "resolved_path": str(saved),
                    "dataset": validate_aptos_dataset(saved, deep_image_check=False),
                }
        except OSError:
            continue

    return {
        "matched": False,
        "resolved_path": None,
        "message": (
            f"Browser directory picker selected '{folder_name}', which does not expose the OS drive path. "
            "Enter or browse the full local folder path (e.g. D:\\Datasets\\aptos2019) to connect the FastAPI backend."
        ),
    }


@vision_router.get("/sample-images")
def get_vision_sample_images(limit: int = 4):
    from PIL import Image
    import pandas as pd

    base = get_aptos_dir()
    img_dir = base / "train_images"
    csv_path = base / "train.csv"
    if not img_dir.exists() or not img_dir.is_dir():
        return {"samples": [], "dataset_dir": str(base)}

    limit = max(1, min(int(limit), 8))
    label_map: dict[str, int] = {}
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path, usecols=["id_code", "diagnosis"])
            label_map = {
                str(r["id_code"]).strip(): int(r["diagnosis"])
                for _, r in df.head(500).iterrows()
                if pd.notna(r["diagnosis"])
            }
        except Exception:
            label_map = {}

    samples = []
    for p in sorted(img_dir.iterdir()):
        if not (p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}):
            continue
        try:
            with Image.open(p) as im:
                thumb = im.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
            diag = label_map.get(p.stem)
            samples.append({
                "id_code": p.stem,
                "filename": p.name,
                "diagnosis": diag,
                "diagnosis_label": DR_CLASSES.get(diag, "Unlabeled") if diag is not None else "Unlabeled",
                "data_url": _img_to_data_url(thumb),
            })
        except Exception:
            continue
        if len(samples) >= limit:
            break

    return {"samples": samples, "dataset_dir": str(base)}


@vision_router.get("/integrity-report")
def get_vision_integrity_report():
    return run_dataset_integrity_report(sample_limit=8)


@vision_router.post("/train")
def start_vision_training(body: VisionTrainRequest):
    from src.vision.model import HAS_TORCHVISION
    from src.vision.train import train_vision_model

    val = validate_aptos_dataset(deep_image_check=False)
    if not val["validation_passed"]:
        reasons = val["missing_files"] + val["validation_errors"]
        raise HTTPException(
            status_code=422,
            detail="Dataset validation failed; training cannot start: " + "; ".join(reasons),
        )
    if not HAS_TORCHVISION:
        raise HTTPException(
            status_code=422,
            detail="torchvision is not installed in this Python environment. Install torchvision first.",
        )
    if TRAINING_STATUS_PATH.exists():
        cur = json.loads(TRAINING_STATUS_PATH.read_text(encoding="utf-8"))
        if cur.get("status") == "running":
            raise HTTPException(status_code=409, detail="A training run is already in progress.")

    t = threading.Thread(
        target=train_vision_model,
        kwargs={
            "epochs": body.epochs,
            "batch_size": body.batch_size,
            "lr": body.lr,
            "seed": body.seed,
            "cpu_lite": body.cpu_lite,
            "smoke_test": body.smoke_test,
        },
        daemon=True,
    )
    t.start()
    return {
        "started": True,
        "epochs": body.epochs,
        "batch_size": body.batch_size,
        "lr": body.lr,
        "seed": body.seed,
        "cpu_lite": body.cpu_lite,
        "smoke_test": body.smoke_test,
    }
