"""Standalone EfficientNet-B0 training pipeline for APTOS 2019 (separate from app startup).

Run:
    python -m src.vision.train --epochs 10 --batch-size 16
    python -m src.vision.train --cpu-lite --epochs 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import (
    CHECKPOINT_PATH,
    EVAL_REPORT_PATH,
    EXPERIMENTS_PATH,
    IMAGE_SIZE,
    TRAINING_STATUS_PATH,
    VISION_MODELS_DIR,
    VISION_SEED,
    get_aptos_dir,
)
from .dataset import (
    compute_class_weights,
    inspect_image_dimensions,
    load_aptos_metadata,
    stratified_splits,
    validate_aptos_dataset,
)
from .evaluate import compute_vision_metrics
from .model import build_efficientnet_b0, build_eval_transform, build_train_transform


def set_reproducible_seed(seed: int = VISION_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RetinalDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df["image_path"].tolist()
        self.labels = df["diagnosis"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
        return self.transform(rgb), int(self.labels[idx])


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: str,
    criterion: nn.Module | None = None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    model.eval()
    all_probs, all_targets = [], []
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for x, y in loader:
            x, y_dev = x.to(device), y.to(device)
            logits = model(x)
            if criterion is not None:
                total_loss += float(criterion(logits, y_dev).item()) * len(y)
                total_n += len(y)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(y.numpy())
    avg_loss = (total_loss / total_n) if (criterion is not None and total_n > 0) else None
    return np.concatenate(all_targets), np.concatenate(all_probs), avg_loss


def _write_training_status(payload: dict) -> None:
    VISION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TRAINING_STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, TRAINING_STATUS_PATH)


def _prepare_resized_cache(df, image_size: int, label: str = "split") -> list[str]:
    """Resize each image once via OpenCV INTER_AREA and cache to models/vision/cache/<size>px/."""
    cache_dir = VISION_MODELS_DIR / "cache" / f"{image_size}px"
    cache_dir.mkdir(parents=True, exist_ok=True)

    paths = df["image_path"].tolist()
    ids = df["id_code"].astype(str).tolist()
    cached_paths: list[str] = []
    n_total = len(paths)
    n_newly_resized = 0
    t0 = time.perf_counter()

    for idx, (src_path, id_code) in enumerate(zip(paths, ids), start=1):
        dst = cache_dir / f"{id_code}.jpg"
        if not dst.exists():
            arr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if arr is not None:
                resized = cv2.resize(arr, (image_size, image_size), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(dst), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            else:
                with Image.open(src_path) as im:
                    im.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR).save(dst, format="JPEG", quality=95)
            n_newly_resized += 1
            if n_newly_resized % 50 == 0 or idx == n_total:
                print(
                    f"[Cache:{label}] {idx}/{n_total} ready ({n_newly_resized} resized in {time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        cached_paths.append(str(dst))

    if n_newly_resized == 0:
        print(f"[Cache:{label}] Reused {n_total} cached {image_size}x{image_size} images.", flush=True)
    return cached_paths


def train_vision_model(
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = VISION_SEED,
    cpu_lite: bool = False,
    smoke_test: bool = False,
    pretrained: bool = True,
    patience: int = 3,
    data_dir: str | Path | None = None,
) -> dict:
    set_reproducible_seed(seed)
    device = "cuda" if torch.cuda.is_available() and not (cpu_lite or smoke_test) else "cpu"
    img_size = 160 if (cpu_lite or smoke_test) else IMAGE_SIZE

    dataset_root = get_aptos_dir(data_dir)
    val = validate_aptos_dataset(dataset_root, deep_image_check=False)
    if not val["validation_passed"]:
        reasons = "; ".join(val["missing_files"] + val["validation_errors"]) or "Dataset validation failed."
        raise ValueError(f"Training blocked — dataset validation failed: {reasons}")

    csv_sha256 = hashlib.sha256((dataset_root / "train.csv").read_bytes()).hexdigest()
    df = load_aptos_metadata(data_dir=dataset_root)
    dim_info = inspect_image_dimensions(df.head(50))
    train_df, val_df, test_df = stratified_splits(df, seed=seed)

    if smoke_test:
        if len(train_df) > 60:
            train_df = train_df.groupby("diagnosis", group_keys=False).head(12).head(60).reset_index(drop=True)
        if len(val_df) > 20:
            val_df = val_df.groupby("diagnosis", group_keys=False).head(4).head(20).reset_index(drop=True)
        if len(test_df) > 20:
            test_df = test_df.groupby("diagnosis", group_keys=False).head(4).head(20).reset_index(drop=True)
    elif cpu_lite:
        if len(train_df) > 400:
            train_df = train_df.sample(n=400, random_state=seed).reset_index(drop=True)
        if len(val_df) > 150:
            val_df = val_df.sample(n=150, random_state=seed).reset_index(drop=True)
        if len(test_df) > 150:
            test_df = test_df.sample(n=150, random_state=seed).reset_index(drop=True)

    print(
        f"[Train] Mode={'smoke_test' if smoke_test else 'cpu_lite' if cpu_lite else 'full'} | "
        f"res={img_size}x{img_size} | splits={len(train_df)}/{len(val_df)}/{len(test_df)} | device={device}",
        flush=True,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["image_path"] = _prepare_resized_cache(train_df, img_size, "train")
    val_df["image_path"] = _prepare_resized_cache(val_df, img_size, "val")
    test_df["image_path"] = _prepare_resized_cache(test_df, img_size, "test")

    train_ds = RetinalDataset(train_df, build_train_transform(img_size))
    val_ds = RetinalDataset(val_df, build_eval_transform(img_size))
    test_ds = RetinalDataset(test_df, build_eval_transform(img_size))

    # Windows-safe DataLoader settings (num_workers=0 prevents multiprocessing spawn hangs)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    weights = torch.tensor(compute_class_weights(train_df), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = build_efficientnet_b0(pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    VISION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_qwk = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    early_stopped = False
    history: list[dict] = []
    t_start = time.perf_counter()

    _write_training_status({
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "current_epoch": 0,
        "total_epochs": epochs,
        "device": device,
        "history": history,
    })

    try:
        n_batches = max(len(train_loader), 1)
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            n_train = 0
            for b_idx, (x, y) in enumerate(train_loader, start=1):
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(y)
                n_train += len(y)
                if b_idx % 5 == 0 or b_idx == n_batches:
                    print(
                        f"  [Epoch {epoch}/{epochs}] batch {b_idx}/{n_batches} | images={n_train}/{len(train_ds)} | "
                        f"loss={running_loss / max(n_train, 1):.4f} | {time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )
            scheduler.step()

            train_loss = running_loss / max(n_train, 1)
            y_val, p_val, val_loss = _evaluate_loader(model, val_loader, device, criterion)
            val_metrics = compute_vision_metrics(y_val, p_val)
            val_qwk = val_metrics["quadratic_weighted_kappa"]
            elapsed_ep = round(time.perf_counter() - t_start, 2)

            history.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(float(val_loss or 0.0), 4),
                "val_accuracy": round(val_metrics["accuracy"], 4),
                "val_qwk": round(val_qwk, 4),
                "elapsed_sec": elapsed_ep,
            })

            print(
                f"[Epoch {epoch}/{epochs}] train_loss={train_loss:.4f} val_loss={float(val_loss or 0.0):.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} val_qwk={val_qwk:.4f} ({elapsed_ep}s)",
                flush=True,
            )

            if val_qwk >= best_qwk:
                best_qwk = val_qwk
                best_epoch = epoch
                no_improve_epochs = 0
                tmp_ckpt = CHECKPOINT_PATH.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "architecture": "efficientnet_b0",
                        "backbone_weights": "IMAGENET1K_V1 (transfer learning)" if pretrained else "random_init (from scratch)",
                        "version": f"efficientnet_b0-aptos-ep{epoch}",
                        "image_size": img_size,
                        "seed": seed,
                        "best_val_qwk": best_qwk,
                    },
                    tmp_ckpt,
                )
                os.replace(tmp_ckpt, CHECKPOINT_PATH)
            else:
                no_improve_epochs += 1

            _write_training_status({
                "status": "running",
                "current_epoch": epoch,
                "total_epochs": epochs,
                "best_epoch": best_epoch,
                "best_val_qwk": round(best_qwk, 4),
                "device": device,
                "history": history,
            })

            if patience > 0 and no_improve_epochs >= patience:
                early_stopped = True
                break
    except KeyboardInterrupt:
        _write_training_status({
            "status": "interrupted",
            "current_epoch": len(history),
            "total_epochs": epochs,
            "best_epoch": best_epoch,
            "best_val_qwk": round(best_qwk, 4) if best_epoch > 0 else None,
            "device": device,
            "history": history,
        })
        print("\n[Train] Interrupted by user (Ctrl+C). Any completed checkpoint was preserved atomically.", flush=True)
        raise
    except Exception as exc:
        _write_training_status({
            "status": "failed",
            "error": str(exc),
            "total_epochs": epochs,
            "history": history,
        })
        raise

    duration_sec = round(time.perf_counter() - t_start, 2)
    _write_training_status({
        "status": "completed",
        "current_epoch": epochs,
        "total_epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_qwk": round(best_qwk, 4),
        "duration_sec": duration_sec,
        "device": device,
        "history": history,
    })

    # Load best checkpoint and evaluate on validation + untouched held-out test set separately
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    y_val_final, p_val_final, _ = _evaluate_loader(model, val_loader, device)
    val_metrics_final = compute_vision_metrics(y_val_final, p_val_final)
    y_test, p_test, _ = _evaluate_loader(model, test_loader, device)
    test_metrics = compute_vision_metrics(y_test, p_test)

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stamp = trained_at.replace(":", "").replace("-", "").replace("+00:00", "Z")
    eval_payload = {
        "experiment_id": f"vis-{stamp}-seed{seed}",
        "status": "ready",
        "trained_at_utc": trained_at,
        "dataset_sha256": csv_sha256,
        "architecture": "EfficientNet-B0",
        "backbone_weights": "IMAGENET1K_V1 (transfer learning)" if pretrained else "random_init (from scratch)",
        "image_size": img_size,
        "augmentation": ["RandomHorizontalFlip(0.5)", "RandomVerticalFlip(0.2)", "RandomRotation(15)"],
        "optimizer": f"AdamW(lr={lr}, weight_decay=1e-4) + CosineAnnealingLR",
        "checkpoint_path": str(CHECKPOINT_PATH),
        "model_version": ckpt["version"],
        "seed": seed,
        "cpu_lite": cpu_lite,
        "smoke_test": smoke_test,
        "device": device,
        "early_stopped": early_stopped,
        "hyperparameters": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "patience": patience},
        "training_duration_sec": duration_sec,
        "best_epoch": best_epoch,
        "best_val_qwk": round(best_qwk, 4),
        "splits": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "image_dimensions": dim_info,
        "history": history,
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "val_metrics": val_metrics_final,
        "test_metrics": test_metrics,
    }

    EVAL_REPORT_PATH.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    exp_list = json.loads(EXPERIMENTS_PATH.read_text(encoding="utf-8")) if EXPERIMENTS_PATH.exists() else []
    exp_list.insert(0, eval_payload)
    EXPERIMENTS_PATH.write_text(json.dumps(exp_list, indent=2), encoding="utf-8")
    return eval_payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train EfficientNet-B0 on APTOS 2019")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=VISION_SEED)
    ap.add_argument("--cpu-lite", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    res = train_vision_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        cpu_lite=args.cpu_lite,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(res["test_metrics"], indent=2))
