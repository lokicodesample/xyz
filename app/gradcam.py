"""
Reusable Grad-CAM (Gradient-weighted Class Activation Mapping) module.

Shared identically between the Jupyter Notebook (training/analysis) and the
FastAPI production server (real-time explainability).

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization", ICCV 2017.
"""

from typing import Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib


class GradCAM:
    """Computes Grad-CAM heatmaps for any CNN layer (e.g., model.layer4[-1])."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, inp, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, torch.Tensor]:
        """
        Compute normalized Grad-CAM heatmap in [0, 1].

        Args:
            input_tensor: Shape (1, C, H, W) on the same device as model.
            class_idx: Optional target class index; defaults to argmax prediction.

        Returns:
            heatmap: 2D numpy array in [0, 1], resized to (H, W)
            predicted_idx: integer class index explained
            probs: 1D softmax probability tensor on CPU
        """
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1)[0]
            if class_idx is None:
                class_idx = int(torch.argmax(probs).item())
            score = logits[0, class_idx]
            score.backward()

        # Global Average Pooling of gradients across spatial dimensions -> channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, K, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)  # Keep only features with positive influence

        # Upsample to original input resolution
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        heatmap = cam[0, 0].cpu().numpy()

        # Min-max normalize to [0, 1] safely
        h_min, h_max = float(heatmap.min()), float(heatmap.max())
        if h_max - h_min > 1e-8:
            heatmap = (heatmap - h_min) / (h_max - h_min)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        if was_training:
            self.model.train()

        return heatmap.astype(np.float32), class_idx, probs.detach().cpu()


def overlay_gradcam(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap over the original RGB PIL image."""
    rgb = np.array(original_image.convert("RGB"), dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]

    # Resize heatmap to match original image dimensions
    heatmap_img = Image.fromarray(np.uint8(np.clip(heatmap, 0.0, 1.0) * 255))
    heatmap_resized = np.array(heatmap_img.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0

    if hasattr(matplotlib, "colormaps"):
        cmap = matplotlib.colormaps[colormap_name]
    else:
        cmap = matplotlib.cm.get_cmap(colormap_name)
    colored_cam = cmap(heatmap_resized)[..., :3].astype(np.float32)

    blended = (1.0 - alpha) * rgb + alpha * colored_cam
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
