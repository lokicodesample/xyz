"""Model loading, preprocessing, inference, and Grad-CAM service for GeoVision AI."""

import base64
import io
import json
import logging
import math
import os
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from app.config import Settings
from app.gradcam import GradCAM, overlay_gradcam

logger = logging.getLogger(__name__)


# High-level ecological/planning categories for EuroSAT classes
DEFAULT_CATEGORY_MAP: Dict[str, str] = {
    "AnnualCrop": "Agriculture",
    "PermanentCrop": "Agriculture",
    "Pasture": "Agriculture",
    "Forest": "Ecology",
    "HerbaceousVegetation": "Ecology",
    "River": "Water Body",
    "SeaLake": "Water Body",
    "Highway": "Infrastructure",
    "Industrial": "Urban / Industrial",
    "Residential": "Urban / Residential",
}


def build_resnet18(num_classes: int, dropout: float = 0.3) -> nn.Module:
    """Construct ResNet-18 architecture matching the training notebook exactly."""
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


class GeoVisionModelService:
    """Singleton-style service managing PyTorch model lifecycle and inference."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[nn.Module] = None
        self.gradcam: Optional[GradCAM] = None
        self.class_names: List[str] = []
        self.category_map: Dict[str, str] = dict(DEFAULT_CATEGORY_MAP)
        self.metadata: Dict = {}
        self.transform: Optional[transforms.Compose] = None
        self.is_loaded: bool = False

    def load(self) -> bool:
        """Load trained checkpoint and metadata exported by the Jupyter notebook."""
        model_path: Path = self.settings.resolved_model_path
        meta_path: Path = self.settings.resolved_metadata_path

        if not model_path.exists() or not meta_path.exists():
            logger.warning(
                "Model artifacts not found at %s or %s. "
                "Run notebooks/01_geovision_end_to_end.ipynb to train and export the model.",
                model_path,
                meta_path,
            )
            self.is_loaded = False
            return False

        with meta_path.open("r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.class_names = self.metadata["class_names"]
        self.category_map = self.metadata.get("category_map", DEFAULT_CATEGORY_MAP)
        image_size = int(self.metadata.get("image_size", 128))
        mean = self.metadata.get("normalize_mean", [0.485, 0.456, 0.406])
        std = self.metadata.get("normalize_std", [0.229, 0.224, 0.225])
        dropout = float(self.metadata.get("dropout", 0.3))

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        self.model = build_resnet18(num_classes=len(self.class_names), dropout=dropout)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        # Attach Grad-CAM hook to the final residual block
        if self.gradcam is not None:
            self.gradcam.remove_hooks()
        self.gradcam = GradCAM(self.model, target_layer=self.model.layer4[-1])

        self.is_loaded = True
        logger.info(
            "Loaded GeoVision model (%s) on %s with %d classes.",
            self.metadata.get("version", "unknown"),
            self.device,
            len(self.class_names),
        )
        return True

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", "not_loaded"))

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("architecture", "ResNet18"))

    def predict_image(
        self,
        image_bytes: bytes,
        top_k: int = 5,
        include_gradcam: bool = True,
    ) -> Dict:
        """Run single-image classification and optional Grad-CAM visual explanation."""
        if not self.is_loaded or self.model is None or self.transform is None:
            raise RuntimeError(
                "Model is not loaded. Run the training notebook first to create artifacts/."
            )

        start = time.perf_counter()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        orig_width, orig_height = image.size
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        gradcam_b64: Optional[str] = None
        if include_gradcam and self.gradcam is not None:
            heatmap, pred_idx, probs = self.gradcam.generate(input_tensor)
            overlay = overlay_gradcam(image.resize((256, 256)), heatmap, alpha=0.45)
            buf = io.BytesIO()
            overlay.save(buf, format="PNG")
            gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        else:
            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = F.softmax(logits, dim=1)[0].cpu()
                pred_idx = int(torch.argmax(probs).item())

        probs_np = probs.numpy()
        k = min(max(1, top_k), len(self.class_names))
        top_indices = probs_np.argsort()[::-1][:k]

        top_k_list = [
            {
                "label": self.class_names[int(i)],
                "probability": round(float(probs_np[int(i)]), 6),
                "category": self.category_map.get(self.class_names[int(i)], "Other"),
            }
            for i in top_indices
        ]

        predicted_class = self.class_names[pred_idx]
        confidence = round(float(probs_np[pred_idx]), 6)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "predicted_class": predicted_class,
            "land_use_category": self.category_map.get(predicted_class, "Other"),
            "confidence": confidence,
            "needs_review": confidence < self.settings.confidence_review_threshold,
            "top_k": top_k_list,
            "latency_ms": latency_ms,
            "image_width": orig_width,
            "image_height": orig_height,
            "gradcam_image_base64": gradcam_b64,
            "model_version": self.version,
        }

    @staticmethod
    def _normalized_entropy(probs_np: np.ndarray) -> float:
        """Return Shannon entropy normalized to [0, 1] (0=certain, 1=uniform/OOD)."""
        eps = 1e-12
        p = np.clip(probs_np, eps, 1.0)
        h = float(-np.sum(p * np.log(p)))
        max_h = math.log(max(len(p), 2))
        return round(min(max(h / max_h, 0.0), 1.0), 4)

    @staticmethod
    def _pil_to_b64_png(pil_img: Image.Image) -> str:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def predict_video(
        self,
        video_bytes: bytes,
        filename: str = "flyover.mp4",
        sample_every_sec: float = 1.0,
        max_frames: int = 24,
        include_gradcam: bool = True,
    ) -> Dict:
        """
        Analyze an aerial / drone video flyover frame-by-frame using OpenCV + ResNet-18.

        Computes:
          - Frame-by-frame land-use timeline with thumbnail previews
          - Optional Grad-CAM overlay on sampled frames
          - Overall dominant class & class composition (%)
          - Automatic terrain transition detection (e.g., Forest -> River -> Residential)
          - Out-of-distribution (OOD) uncertainty warning via normalized entropy
        """
        if not self.is_loaded or self.model is None or self.transform is None:
            raise RuntimeError(
                "Model is not loaded. Run the training notebook first to create artifacts/."
            )

        import cv2

        t_start = time.perf_counter()
        suffix = Path(filename).suffix.lower() or ".mp4"
        tmp_path = None

        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                raise ValueError("Could not decode uploaded video file. Use MP4, AVI, MOV, or WEBM.")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 0 or math.isnan(fps):
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0

            step = max(1, int(round(fps * max(0.2, sample_every_sec))))
            if total_frames > 0 and max_frames > 0:
                min_step_for_cap = math.ceil(total_frames / max_frames)
                step = max(step, min_step_for_cap)

            timeline: List[Dict] = []
            class_counter: Counter = Counter()
            transitions: List[Dict] = []
            confidences: List[float] = []
            entropies: List[float] = []
            prev_class: Optional[str] = None

            frame_idx = 0
            while len(timeline) < max_frames:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_idx % step == 0:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

                    gradcam_b64: Optional[str] = None
                    if include_gradcam and self.gradcam is not None:
                        heatmap, pred_idx, probs = self.gradcam.generate(input_tensor)
                        cam_overlay = overlay_gradcam(pil_img.resize((192, 192)), heatmap, alpha=0.45)
                        gradcam_b64 = self._pil_to_b64_png(cam_overlay)
                    else:
                        with torch.no_grad():
                            logits = self.model(input_tensor)
                            probs = F.softmax(logits, dim=1)[0].cpu()
                            pred_idx = int(torch.argmax(probs).item())

                    probs_np = probs.numpy()
                    pred_cls = self.class_names[pred_idx]
                    conf = round(float(probs_np[pred_idx]), 4)
                    ent = self._normalized_entropy(probs_np)
                    ts_sec = round(frame_idx / fps, 2)
                    thumb_b64 = self._pil_to_b64_png(pil_img.resize((192, 192)))

                    if prev_class is not None and pred_cls != prev_class:
                        transitions.append({
                            "timestamp_sec": ts_sec,
                            "from_class": prev_class,
                            "to_class": pred_cls,
                        })
                    prev_class = pred_cls

                    class_counter[pred_cls] += 1
                    confidences.append(conf)
                    entropies.append(ent)

                    timeline.append({
                        "frame_index": frame_idx,
                        "timestamp_sec": ts_sec,
                        "predicted_class": pred_cls,
                        "land_use_category": self.category_map.get(pred_cls, "Other"),
                        "confidence": conf,
                        "entropy": ent,
                        "needs_review": conf < self.settings.confidence_review_threshold or ent > 0.55,
                        "thumbnail_base64": thumb_b64,
                        "gradcam_base64": gradcam_b64,
                    })

                frame_idx += 1

            cap.release()
            if not timeline:
                raise ValueError("No readable video frames found in uploaded file.")

            if duration_sec <= 0.0:
                duration_sec = round(frame_idx / fps, 2)

            total_sampled = len(timeline)
            dominant_class = class_counter.most_common(1)[0][0]
            class_breakdown = {
                cls: round((cnt / total_sampled) * 100.0, 1)
                for cls, cnt in class_counter.most_common()
            }
            avg_conf = round(sum(confidences) / total_sampled, 4)
            avg_ent = sum(entropies) / total_sampled
            ood_warning = bool(avg_conf < 0.60 or avg_ent > 0.55)
            total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

            return {
                "duration_sec": duration_sec,
                "fps": round(fps, 2),
                "width": width,
                "height": height,
                "frames_sampled": total_sampled,
                "dominant_class": dominant_class,
                "dominant_category": self.category_map.get(dominant_class, "Other"),
                "avg_confidence": avg_conf,
                "ood_warning": ood_warning,
                "class_breakdown": class_breakdown,
                "transitions": transitions,
                "timeline": timeline,
                "total_latency_ms": total_latency_ms,
                "model_version": self.version,
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def annotate_video(
        self,
        video_bytes: bytes,
        output_path: Path,
        filename: str = "flyover.mp4",
        infer_every_n_frames: int = 5,
        include_gradcam: bool = True,
        panel_size: int = 360,
    ) -> Dict:
        """
        Render a playable side-by-side annotated MP4 video:
          [ Original Aerial Frame + Live AI HUD | Live Grad-CAM Heatmap ]

        Uses `infer_every_n_frames` so CPU stays super fast while EVERY frame
        plays smoothly with live prediction badge, confidence bar, timestamp,
        entropy status, and terrain transition banner!
        """
        if not self.is_loaded or self.model is None or self.transform is None:
            raise RuntimeError("Model is not loaded.")

        import cv2

        t_start = time.perf_counter()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename).suffix.lower() or ".mp4"
        tmp_path = None

        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                raise ValueError("Could not decode uploaded video file.")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 10.0)
            if fps <= 0 or math.isnan(fps):
                fps = 10.0

            header_h = 64
            canvas_w = panel_size * 2 if include_gradcam else panel_size
            canvas_h = panel_size + header_h

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps, (canvas_w, canvas_h))

            last_pred_cls = "Analyzing..."
            last_cat = ""
            last_conf = 0.0
            last_ent = 0.0
            last_cam_bgr = np.zeros((panel_size, panel_size, 3), dtype=np.uint8)
            prev_cls: Optional[str] = None
            transition_banner = ""
            transition_ttl = 0

            frame_idx = 0
            inferred_count = 0
            step = max(1, int(infer_every_n_frames))

            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_resized = cv2.resize(frame_bgr, (panel_size, panel_size))
                if frame_idx % step == 0:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

                    if include_gradcam and self.gradcam is not None:
                        heatmap, pred_idx, probs = self.gradcam.generate(input_tensor)
                        cam_pil = overlay_gradcam(pil_img.resize((panel_size, panel_size)), heatmap, alpha=0.45)
                        last_cam_bgr = cv2.cvtColor(np.array(cam_pil), cv2.COLOR_RGB2BGR)
                    else:
                        with torch.no_grad():
                            logits = self.model(input_tensor)
                            probs = F.softmax(logits, dim=1)[0].cpu()
                            pred_idx = int(torch.argmax(probs).item())

                    probs_np = probs.numpy()
                    pred_cls = self.class_names[pred_idx]
                    if prev_cls is not None and pred_cls != prev_cls:
                        transition_banner = f"TRANSITION: {prev_cls} -> {pred_cls}"
                        transition_ttl = max(int(fps * 1.5), 10)
                    prev_cls = pred_cls

                    last_pred_cls = pred_cls
                    last_cat = self.category_map.get(pred_cls, "Other")
                    last_conf = float(probs_np[pred_idx])
                    last_ent = self._normalized_entropy(probs_np)
                    inferred_count += 1

                # Compose sleek dark HUD canvas
                canvas = np.full((canvas_h, canvas_w, 3), (24, 17, 11), dtype=np.uint8)
                canvas[header_h:header_h + panel_size, 0:panel_size] = frame_resized
                if include_gradcam:
                    canvas[header_h:header_h + panel_size, panel_size:panel_size * 2] = last_cam_bgr
                    cv2.line(canvas, (panel_size, header_h), (panel_size, canvas_h), (70, 55, 40), 2)

                # Top HUD bar: Class, Category, Confidence bar, Timestamp
                ts = frame_idx / fps
                is_warn = last_conf < self.settings.confidence_review_threshold or last_ent > 0.55
                status_color = (60, 185, 245) if is_warn else (129, 185, 16)  # BGR

                cv2.putText(canvas, f"{last_pred_cls} ({last_cat})", (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, f"{last_conf*100:.1f}%  |  {ts:.1f}s  |  H={last_ent:.2f}",
                            (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 220, 230), 1, cv2.LINE_AA)

                # Right-side animated confidence bar
                if include_gradcam:
                    bar_x1, bar_x2 = panel_size + 18, canvas_w - 18
                    bar_y1, bar_y2 = 22, 42
                    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x2, bar_y2), (55, 65, 81), -1)
                    fill_w = int((bar_x2 - bar_x1) * min(max(last_conf, 0.0), 1.0))
                    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), status_color, -1)
                    cv2.putText(canvas, "LIVE GRAD-CAM FOCUS", (bar_x1, 56),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 195), 1, cv2.LINE_AA)

                # Bottom transition flash banner
                if transition_ttl > 0 and transition_banner:
                    cv2.rectangle(canvas, (10, canvas_h - 44), (panel_size - 10, canvas_h - 10), (14, 88, 217), -1)
                    cv2.putText(canvas, transition_banner, (18, canvas_h - 21),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
                    transition_ttl -= 1

                # Corner label tags
                cv2.rectangle(canvas, (8, header_h + 8), (112, header_h + 30), (15, 23, 42), -1)
                cv2.putText(canvas, "ORIGINAL", (18, header_h + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 235, 245), 1, cv2.LINE_AA)

                writer.write(canvas)
                frame_idx += 1

            cap.release()
            writer.release()

            return {
                "output_path": str(output_path),
                "total_frames": frame_idx,
                "inferred_frames": inferred_count,
                "fps": round(fps, 2),
                "duration_sec": round(frame_idx / fps, 2) if fps > 0 else 0.0,
                "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def close(self) -> None:
        if self.gradcam is not None:
            self.gradcam.remove_hooks()
            self.gradcam = None
