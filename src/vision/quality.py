"""Retinal image validation, technical quality metrics (blur, brightness, contrast,
resolution), and controlled image degradation perturbations."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance, UnidentifiedImageError

from .config import ALLOWED_EXTENSIONS, IMAGE_SIZE


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, extension, or decoding checks."""


def validate_and_load_image(raw_bytes: bytes, filename: str = "upload.png") -> Image.Image:
    """Validate extension and decode bytes into an RGB PIL Image in memory (no disk storage)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file type '{ext}'. Allowed formats: JPG, JPEG, PNG."
        )
    if not raw_bytes:
        raise ImageValidationError("Uploaded image file is empty.")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image file: {exc}") from exc
    return img


def assess_image_quality(img: Image.Image) -> dict:
    """Compute technical image quality indicators (not clinical fundus suitability).

    - Resolution: width, height, min_dim >= 224 check
    - Blur: Laplacian variance on grayscale image
    - Brightness: mean pixel intensity [0, 255]
    - Contrast: RMS standard deviation of grayscale intensity
    """
    w, h = img.size
    arr = np.asarray(img, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    warnings = []
    if min(w, h) < IMAGE_SIZE:
        warnings.append(f"Low resolution ({w}x{h}); model input requires upscaling to {IMAGE_SIZE}x{IMAGE_SIZE}.")
    if lap_var < 35.0:
        warnings.append(f"Low sharpness / possible blur (Laplacian variance {lap_var:.1f} < 35.0).")
    if brightness < 35.0:
        warnings.append(f"Underexposed / dark image (mean brightness {brightness:.1f}/255).")
    elif brightness > 220.0:
        warnings.append(f"Overexposed / bright image (mean brightness {brightness:.1f}/255).")
    if contrast < 20.0:
        warnings.append(f"Low contrast (grayscale std {contrast:.1f} < 20.0).")

    return {
        "width": int(w),
        "height": int(h),
        "resolution_ok": bool(min(w, h) >= IMAGE_SIZE),
        "blur_laplacian_var": round(lap_var, 2),
        "brightness_mean": round(brightness, 2),
        "contrast_std": round(contrast, 2),
        "technical_warnings": warnings,
        "note": (
            "These metrics measure technical image properties (sharpness, exposure, resolution) "
            "and do not determine clinical fundus gradability."
        ),
    }


def apply_perturbation(img: Image.Image, perturbation: str, level: float) -> Image.Image:
    """Apply controlled image degradation for robustness testing."""
    if level <= 0:
        return img.copy()
    if perturbation == "gaussian_blur":
        k = max(3, int(round(level)) | 1)
        arr = cv2.GaussianBlur(np.asarray(img), (k, k), 0)
        return Image.fromarray(arr)
    if perturbation == "brightness":
        return ImageEnhance.Brightness(img).enhance(float(level))
    if perturbation == "contrast":
        return ImageEnhance.Contrast(img).enhance(float(level))
    if perturbation == "jpeg_compression":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=max(5, min(95, int(level))))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"Unknown perturbation '{perturbation}'.")
