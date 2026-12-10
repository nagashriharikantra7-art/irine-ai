"""Local metric monocular depth estimation for live webcam frames."""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
DEPTH_MODEL_LABEL = "Depth Anything V2 Metric Indoor Small"
DEPTH_MAX_METERS = 20.0
_DEPTH_CACHE_SECONDS = 0.4
_MODEL_LOCK = threading.Lock()
_DEPTH_MODEL: Any | None = None
_IMAGE_PROCESSOR: Any | None = None
_TORCH: Any | None = None
_DEVICE: str | None = None


def _load_depth_model() -> tuple[Any, Any, Any, str]:
    """Load the small indoor metric-depth model once, on the best local device."""
    global _DEPTH_MODEL, _IMAGE_PROCESSOR, _TORCH, _DEVICE

    if _DEPTH_MODEL is not None:
        return _DEPTH_MODEL, _IMAGE_PROCESSOR, _TORCH, str(_DEVICE)

    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as error:
        raise RuntimeError(
            "AI distance estimation needs the optional local runtime. "
            "Run `python3 scripts/setup_depth_runtime.py` and restart the backend."
        ) from error

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    try:
        processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID)
        model.to(device)
        model.eval()
    except (OSError, RuntimeError) as error:
        raise RuntimeError(
            f"Unable to load local depth model {DEPTH_MODEL_ID}: {error}"
        ) from error

    _IMAGE_PROCESSOR = processor
    _DEPTH_MODEL = model
    _TORCH = torch
    _DEVICE = device
    return model, processor, torch, device


def estimate_metric_depth_map(image_bgr: np.ndarray) -> np.ndarray:
    """Return an estimated metric depth map in meters for a BGR webcam frame."""
    if (
        image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        raise ValueError("image_bgr must be a non-empty three-channel image.")

    with _MODEL_LOCK:
        model, processor, torch, device = _load_depth_model()
        from PIL import Image
        import torch.nn.functional as functional

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            predicted_depth = model(**inputs).predicted_depth
            resized_depth = functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=image_bgr.shape[:2],
                mode="bicubic",
                align_corners=False,
            )[:, 0]
        depth_m = resized_depth[0].float().cpu().numpy()

    if not np.isfinite(depth_m).any():
        raise RuntimeError("The depth model returned no finite depth values.")
    return np.asarray(depth_m, dtype=np.float32)


class MetricDepthEstimator:
    """Cache per-webcam depth maps briefly to keep live tracking responsive."""

    def __init__(self, cache_seconds: float = _DEPTH_CACHE_SECONDS) -> None:
        if not np.isfinite(cache_seconds) or cache_seconds < 0:
            raise ValueError("cache_seconds must be finite and non-negative.")
        self._cache_seconds = cache_seconds
        self._last_depth_map: np.ndarray | None = None
        self._last_updated = 0.0
        self._last_shape: tuple[int, int, int] | None = None
        self._lock = threading.Lock()

    def get_depth_map(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return a recent depth map for this webcam session or infer a new one."""
        shape = image_bgr.shape
        now = time.monotonic()
        with self._lock:
            if (
                self._last_depth_map is not None
                and self._last_shape == shape
                and now - self._last_updated < self._cache_seconds
            ):
                return self._last_depth_map

            depth_map = estimate_metric_depth_map(image_bgr)
            self._last_depth_map = depth_map
            self._last_shape = shape
            self._last_updated = time.monotonic()
            return depth_map


def object_distance_mm(
    depth_map_m: np.ndarray,
    object_mask: np.ndarray,
) -> float | None:
    """Estimate visible-surface distance from robust interior mask depth."""
    if depth_map_m.ndim != 2 or object_mask.ndim != 2:
        raise ValueError("depth_map_m and object_mask must be two-dimensional.")
    if depth_map_m.shape != object_mask.shape:
        raise ValueError("depth_map_m and object_mask must have matching shapes.")

    binary_mask = (object_mask > 0).astype(np.uint8)
    if not binary_mask.any():
        return None
    interior = cv2.erode(
        binary_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    pixels = depth_map_m[interior > 0]
    if pixels.size < 5:
        pixels = depth_map_m[binary_mask > 0]
    valid = pixels[
        np.isfinite(pixels) & (pixels > 0) & (pixels <= DEPTH_MAX_METERS)
    ]
    if valid.size < 5:
        return None

    lower, upper = np.percentile(valid, (10, 90))
    trimmed = valid[(valid >= lower) & (valid <= upper)]
    if trimmed.size == 0:
        return None
    return float(np.median(trimmed) * 1000.0)
