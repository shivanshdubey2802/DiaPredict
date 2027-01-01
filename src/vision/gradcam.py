"""Real Grad-CAM implementation using PyTorch hooks on EfficientNet-B0's final conv block."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .config import IMAGE_SIZE


def _encode_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_img: Image.Image,
    target_class: int | None = None,
) -> dict:
    """Compute Grad-CAM heatmap and overlay from actual forward/backward activations
    on model.features[-1]."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.features[-1]
    fwd_handle = target_layer.register_forward_hook(lambda _m, _inp, out: activations.append(out.detach()))
    bwd_handle = target_layer.register_full_backward_hook(
        lambda _m, _gin, gout: gradients.append(gout[0].detach())
    )

    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())
        score = logits[0, target_class]
        score.backward()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    act = activations[0][0]       # [C, H, W]
    grad = gradients[0][0]        # [C, H, W]
    weights = torch.mean(grad, dim=(1, 2))  # [C]
    cam = torch.sum(weights[:, None, None] * act, dim=0)
    cam = torch.relu(cam).cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_resized = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    base_rgb = np.asarray(original_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)
    overlay_rgb = cv2.addWeighted(base_rgb, 0.55, heatmap_rgb, 0.45, 0)

    return {
        "target_class": int(target_class),
        "original_data_url": _encode_png_data_url(Image.fromarray(base_rgb)),
        "heatmap_data_url": _encode_png_data_url(Image.fromarray(heatmap_rgb)),
        "overlay_data_url": _encode_png_data_url(Image.fromarray(overlay_rgb)),
        "explanation_note": (
            "Grad-CAM highlights spatial regions that most influenced the EfficientNet-B0 "
            "score for the predicted class. Highlighted regions indicate model attention only "
            "and do not establish clinical or pathological causation."
        ),
    }
