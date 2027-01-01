"""EfficientNet-B0 PyTorch model, preprocessing transforms, and checkpoint utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .config import CHECKPOINT_PATH, DR_CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

try:
    from torchvision import models as tv_models, transforms as tv_transforms
    HAS_TORCHVISION = True
except ImportError:
    tv_models = None
    tv_transforms = None
    HAS_TORCHVISION = False


def preprocess_pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Deterministic resize + ImageNet normalization (no torchvision dependency required for inference)."""
    resized = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


def build_train_transform(image_size: int = IMAGE_SIZE):
    if not HAS_TORCHVISION:
        raise ImportError("torchvision is required for training augmentations.")
    return tv_transforms.Compose([
        tv_transforms.Resize((image_size, image_size)),
        tv_transforms.RandomHorizontalFlip(p=0.5),
        tv_transforms.RandomVerticalFlip(p=0.2),
        tv_transforms.RandomRotation(degrees=15),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transform(image_size: int = IMAGE_SIZE):
    if not HAS_TORCHVISION:
        raise ImportError("torchvision is required for dataset transforms.")
    return tv_transforms.Compose([
        tv_transforms.Resize((image_size, image_size)),
        tv_transforms.ToTensor(),
        tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_efficientnet_b0(num_classes: int = len(DR_CLASSES), pretrained: bool = True) -> nn.Module:
    if not HAS_TORCHVISION:
        raise ImportError(
            "torchvision is not installed in this environment; install torchvision to build/train EfficientNet-B0."
        )
    weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = tv_models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def load_trained_checkpoint(
    checkpoint_path: Path | None = None,
    device: str = "cpu",
) -> tuple[nn.Module, dict[str, Any]] | None:
    """Load trained EfficientNet-B0 checkpoint if present; return None if unavailable."""
    path = Path(checkpoint_path) if checkpoint_path else CHECKPOINT_PATH
    if not path.exists() or not HAS_TORCHVISION:
        return None
    payload = torch.load(path, map_location=device, weights_only=False)
    model = build_efficientnet_b0(num_classes=len(DR_CLASSES), pretrained=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload
