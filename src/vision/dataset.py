"""APTOS 2019 dataset verification, deep validation, class weights, and leakage-free splitting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from .config import DR_CLASSES, VISION_SEED, get_aptos_dir


def _resolve_image_path(id_code: str, images_dir: Path) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg"):
        p = images_dir / f"{id_code}{ext}"
        if p.exists():
            return p
    return None


_VALIDATION_CACHE: dict[tuple, dict] = {}


def _count_csv_rows(csv_file: Path) -> int:
    try:
        return int(len(pd.read_csv(csv_file)))
    except Exception:
        return 0


def validate_aptos_dataset(data_dir: str | Path | None = None, deep_image_check: bool = True) -> dict:
    """Validate APTOS 2019 directory: train_images/, test_images/, train.csv, test.csv,
    sample_submission.csv, labels 0..4, duplicates, and optional deep image readability."""
    base = get_aptos_dir(data_dir)
    csv_path = base / "train.csv"
    img_dir = base / "train_images"
    test_csv_path = base / "test.csv"
    test_img_dir = base / "test_images"
    sample_sub_path = base / "sample_submission.csv"

    csv_exists = csv_path.exists()
    img_dir_exists = img_dir.exists() and img_dir.is_dir()
    test_csv_exists = test_csv_path.exists()
    test_img_dir_exists = test_img_dir.exists() and test_img_dir.is_dir()
    sample_sub_exists = sample_sub_path.exists()

    img_files: list[Path] = []
    if img_dir_exists:
        img_files = [
            p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
    test_img_files: list[Path] = []
    if test_img_dir_exists:
        test_img_files = [
            p for p in test_img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]

    cache_key = (
        str(base.resolve()) if base.exists() else str(base),
        csv_path.stat().st_mtime_ns if csv_exists else None,
        test_csv_path.stat().st_mtime_ns if test_csv_exists else None,
        sample_sub_path.stat().st_mtime_ns if sample_sub_exists else None,
        len(img_files),
        len(test_img_files),
        bool(deep_image_check),
    )
    if cache_key in _VALIDATION_CACHE:
        return dict(_VALIDATION_CACHE[cache_key])

    missing_files: list[str] = []
    validation_errors: list[str] = []

    if not base.exists():
        missing_files.append(f"Dataset root directory does not exist: {base}")
    if not csv_exists:
        missing_files.append(f"Missing label CSV: {csv_path}")
    if not img_dir_exists:
        missing_files.append(f"Missing train images directory: {img_dir}")
    if not test_img_dir_exists:
        missing_files.append(f"Missing test images directory: {test_img_dir}")
    if not test_csv_exists:
        missing_files.append(f"Missing test CSV: {test_csv_path}")
    if not sample_sub_exists:
        missing_files.append(f"Missing sample submission CSV: {sample_sub_path}")

    total_rows = 0
    n_test_rows = 0
    n_sample_sub_rows = 0
    n_images_on_disk = len(img_files)
    n_test_images = len(test_img_files)
    valid_images = 0
    missing_images = 0
    corrupt_images = 0
    duplicate_files = 0
    invalid_labels = 0
    duplicate_entries = 0
    class_counts: dict[str, int] = {}
    stem_to_path: dict[str, Path] = {}
    test_stems: set[str] = {p.stem for p in test_img_files}

    if img_dir_exists:
        stems = [p.stem for p in img_files]
        duplicate_files = int(len(stems) - len(set(stems)))
        for p in img_files:
            stem_to_path.setdefault(p.stem, p)
        if duplicate_files > 0:
            validation_errors.append(f"Found {duplicate_files} duplicate image filename stems across extensions in {img_dir}.")
        if n_images_on_disk == 0:
            missing_files.append(f"No .png/.jpg/.jpeg fundus images found inside: {img_dir}")

    if test_img_dir_exists and n_test_images == 0:
        missing_files.append(f"No .png/.jpg/.jpeg fundus images found inside: {test_img_dir}")

    train_test_overlap = int(len(set(stem_to_path.keys()) & test_stems)) if (img_dir_exists and test_img_dir_exists) else 0
    if train_test_overlap > 0:
        validation_errors.append(
            f"Train/test leakage risk: {train_test_overlap} image filename(s) appear in both train_images/ and test_images/."
        )

    if test_csv_exists:
        try:
            test_df = pd.read_csv(test_csv_path)
            n_test_rows = int(len(test_df))
            if "id_code" not in test_df.columns:
                validation_errors.append("test.csv must contain an 'id_code' column.")
            else:
                test_ids = test_df["id_code"].astype(str).str.strip()
                test_dups = int(test_ids.duplicated().sum())
                if test_dups > 0:
                    validation_errors.append(f"Found {test_dups} duplicate id_code entries in test.csv.")
                if test_img_dir_exists:
                    missing_test_imgs = int((~test_ids.isin(test_stems)).sum())
                    if missing_test_imgs > 0:
                        validation_errors.append(
                            f"{missing_test_imgs} id_code entries in test.csv have no matching image in test_images/."
                        )
        except Exception as exc:
            validation_errors.append(f"Failed to read test.csv: {exc}")

    if sample_sub_exists:
        try:
            sub_df = pd.read_csv(sample_sub_path)
            n_sample_sub_rows = int(len(sub_df))
            if not {"id_code", "diagnosis"}.issubset(sub_df.columns):
                validation_errors.append("sample_submission.csv must contain 'id_code' and 'diagnosis' columns.")
        except Exception as exc:
            validation_errors.append(f"Failed to read sample_submission.csv: {exc}")

    if csv_exists:
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            validation_errors.append(f"Failed to read train.csv: {exc}")
            df = None

        if df is not None:
            if not {"id_code", "diagnosis"}.issubset(df.columns):
                validation_errors.append("train.csv must contain 'id_code' and 'diagnosis' columns.")
            else:
                total_rows = int(len(df))
                if total_rows == 0:
                    validation_errors.append("train.csv contains 0 rows.")

                id_series = df["id_code"].astype(str).str.strip()
                duplicate_entries = int(id_series.duplicated().sum())
                if duplicate_entries > 0:
                    validation_errors.append(f"Found {duplicate_entries} duplicate id_code entries in train.csv.")

                diag_num = pd.to_numeric(df["diagnosis"], errors="coerce")
                valid_label_mask = diag_num.notna() & (diag_num == diag_num.fillna(-1).astype(int)) & diag_num.isin(list(DR_CLASSES.keys()))
                invalid_labels = int((~valid_label_mask).sum())
                if invalid_labels > 0:
                    validation_errors.append(f"Found {invalid_labels} rows with invalid diagnosis labels (expected 0..4).")

                if img_dir_exists:
                    resolved_paths = id_series.map(stem_to_path)
                    has_img_mask = resolved_paths.notna()
                    missing_images = int((~has_img_mask).sum())
                    if missing_images > 0:
                        validation_errors.append(f"{missing_images} id_code entries in train.csv have no matching image in train_images/.")

                    # Verify image readability on resolved files only when deep_image_check=True
                    if deep_image_check:
                        readable_mask = pd.Series(False, index=df.index)
                        for idx, p in resolved_paths[has_img_mask].items():
                            try:
                                with Image.open(p) as im:
                                    im.verify()
                                readable_mask.loc[idx] = True
                            except Exception:
                                corrupt_images += 1
                        if corrupt_images > 0:
                            validation_errors.append(f"Found {corrupt_images} unreadable/corrupt image file(s) in train_images/.")
                    else:
                        readable_mask = has_img_mask

                    valid_mask = valid_label_mask & has_img_mask & readable_mask
                    valid_images = int(valid_mask.sum())
                    vc = diag_num[valid_mask].astype(int).value_counts().sort_index()
                    class_counts = {DR_CLASSES[int(k)]: int(v) for k, v in vc.items()}
                else:
                    missing_images = total_rows

    required_items = [
        {"name": "train_images/", "present": img_dir_exists, "count": n_images_on_disk, "kind": "images"},
        {"name": "test_images/", "present": test_img_dir_exists, "count": n_test_images, "kind": "images"},
        {"name": "train.csv", "present": csv_exists, "count": total_rows, "kind": "rows"},
        {"name": "test.csv", "present": test_csv_exists, "count": n_test_rows, "kind": "rows"},
        {"name": "sample_submission.csv", "present": sample_sub_exists, "count": n_sample_sub_rows, "kind": "rows"},
    ]

    available = bool(csv_exists and img_dir_exists and valid_images > 0)
    validation_passed = bool(
        available
        and test_csv_exists
        and test_img_dir_exists
        and sample_sub_exists
        and len(missing_files) == 0
        and len(validation_errors) == 0
        and valid_images > 0
        and missing_images == 0
        and corrupt_images == 0
        and duplicate_files == 0
        and invalid_labels == 0
        and duplicate_entries == 0
    )

    result = {
        "available": available,
        "validation_passed": validation_passed,
        "csv_exists": csv_exists,
        "images_dir_exists": img_dir_exists,
        "test_csv_exists": test_csv_exists,
        "test_images_dir_exists": test_img_dir_exists,
        "sample_submission_exists": sample_sub_exists,
        "expected_path": str(base),
        "n_rows": total_rows,
        "n_test_rows": n_test_rows,
        "n_sample_submission_rows": n_sample_sub_rows,
        "n_images": n_images_on_disk,
        "n_test_images": n_test_images,
        "valid_images": valid_images,
        "missing_images": missing_images,
        "corrupt_images": corrupt_images,
        "duplicate_files": duplicate_files,
        "invalid_labels": invalid_labels,
        "duplicate_entries": duplicate_entries,
        "train_test_filename_overlap": train_test_overlap,
        "deep_check_performed": bool(deep_image_check),
        "class_counts": class_counts,
        "required_items": required_items,
        "missing_files": missing_files,
        "validation_errors": validation_errors,
    }
    _VALIDATION_CACHE[cache_key] = result
    return dict(result)


def dataset_status(data_dir: str | Path | None = None) -> dict:
    """Fast metadata + filename + CSV validation for dashboard status (avoids decoding thousands of images on page load)."""
    return validate_aptos_dataset(data_dir, deep_image_check=False)


def load_aptos_metadata(
    csv_path: Path | None = None,
    images_dir: Path | None = None,
    data_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Validate and load train.csv with resolved image file paths."""
    base = get_aptos_dir(data_dir)
    csv_p = Path(csv_path) if csv_path else (base / "train.csv")
    img_d = Path(images_dir) if images_dir else (base / "train_images")
    val = validate_aptos_dataset(base)
    if not val["validation_passed"]:
        reasons = "; ".join(val["missing_files"] + val["validation_errors"]) or "Dataset validation failed."
        raise ValueError(f"APTOS dataset validation failed: {reasons}")

    df = pd.read_csv(csv_p)[["id_code", "diagnosis"]].copy()
    df["id_code"] = df["id_code"].astype(str).str.strip()
    df["diagnosis"] = df["diagnosis"].astype(int)
    df["image_path"] = df["id_code"].apply(lambda x: str(_resolve_image_path(x, img_d)))
    return df.reset_index(drop=True)


def inspect_image_dimensions(df: pd.DataFrame, sample_limit: int = 200) -> dict:
    """Inspect width/height distribution across a sample of dataset images."""
    subset = df.head(sample_limit)
    widths, heights = [], []
    corrupt = 0
    for p in subset["image_path"]:
        try:
            with Image.open(p) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
        except Exception:
            corrupt += 1
    return {
        "inspected": int(len(subset)),
        "corrupt": int(corrupt),
        "width_min": int(min(widths)) if widths else 0,
        "width_max": int(max(widths)) if widths else 0,
        "height_min": int(min(heights)) if heights else 0,
        "height_max": int(max(heights)) if heights else 0,
    }


def stratified_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = VISION_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create disjoint stratified train / validation / test splits (no data leakage)."""
    train_val, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["diagnosis"]
    )
    rel_val = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val, test_size=rel_val, random_state=seed, stratify=train_val["diagnosis"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def compute_class_weights(train_df: pd.DataFrame, num_classes: int = 5) -> np.ndarray:
    """Inverse-frequency balanced class weights computed strictly on the training split."""
    counts = np.bincount(train_df["diagnosis"].to_numpy(dtype=int), minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights / weights.mean()


def run_dataset_integrity_report(data_dir: str | Path | None = None, sample_limit: int = 8) -> dict:
    """Verify APTOS 2019 integrity, train/test separation, split counts, and tensor preprocessing."""
    from .model import preprocess_pil_to_tensor

    base = get_aptos_dir(data_dir)
    val = validate_aptos_dataset(base, deep_image_check=False)
    if not val["available"]:
        return {
            "status": "pending_dataset",
            "dataset": val,
            "preprocessing_check": None,
            "split_preview": None,
        }

    csv_path = base / "train.csv"
    img_dir = base / "train_images"
    df = pd.read_csv(csv_path)[["id_code", "diagnosis"]].copy()
    df["id_code"] = df["id_code"].astype(str).str.strip()
    df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
    df = df.dropna(subset=["diagnosis"]).copy()
    df["diagnosis"] = df["diagnosis"].astype(int)
    df = df[df["diagnosis"].isin(list(DR_CLASSES.keys()))].reset_index(drop=True)

    stem_map = {
        p.stem: p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    }
    df["image_path"] = df["id_code"].map(stem_map)
    df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    split_preview = None
    if len(df) >= 20 and int(df["diagnosis"].value_counts().min()) >= 3:
        tr, va, te = stratified_splits(df, seed=VISION_SEED)
        split_preview = {"train": len(tr), "val": len(va), "test": len(te), "seed": VISION_SEED}

    checked = 0
    finite_ok = 0
    tensor_shape = None
    for p in df["image_path"].head(max(1, min(sample_limit, 16))):
        try:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            t = preprocess_pil_to_tensor(rgb)
            checked += 1
            tensor_shape = list(t.shape)
            if bool(np.isfinite(t.numpy()).all()):
                finite_ok += 1
        except Exception:
            checked += 1

    return {
        "status": "ready" if val["validation_passed"] else "validation_issues",
        "dataset": val,
        "split_preview": split_preview,
        "preprocessing_check": {
            "samples_checked": checked,
            "samples_finite_ok": finite_ok,
            "tensor_shape": tensor_shape,
            "target_size": "224x224",
            "color_space": "RGB",
            "normalization": "ImageNet mean/std",
        },
    }
