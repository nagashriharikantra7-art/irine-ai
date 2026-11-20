"""Metric object dimension estimation from image-space measurements."""

from typing import TypedDict

import cv2
import numpy as np


class DimensionEstimate(TypedDict):
    """Estimated dimensions in the requested unit."""

    length: float
    width: float
    height: float | None
    unit: str


def _estimate_height_mm(mask: np.ndarray, depth_map_mm: np.ndarray) -> float | None:
    """Estimate relief height from valid depth medians inside and around a mask."""
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("mask must be a non-empty single-channel array.")
    if depth_map_mm.ndim != 2 or depth_map_mm.shape != mask.shape:
        raise ValueError("depth_map_mm and mask must have the same 2D shape.")

    object_region = mask > 0
    if not np.any(object_region):
        return None
    kernel = np.ones((15, 15), dtype=np.uint8)
    dilated = cv2.dilate(object_region.astype(np.uint8), kernel) > 0
    background_region = dilated & ~object_region

    valid_depth = np.isfinite(depth_map_mm) & (depth_map_mm > 0)
    object_depths = depth_map_mm[object_region & valid_depth]
    background_depths = depth_map_mm[background_region & valid_depth]
    if object_depths.size == 0 or background_depths.size == 0:
        return None

    return float(np.median(background_depths) - np.median(object_depths))


def estimate_dimensions(
    length_px: float,
    width_px: float,
    pixels_per_mm: float,
    unit: str = "mm",
    mask: np.ndarray | None = None,
    depth_map_mm: np.ndarray | None = None,
) -> DimensionEstimate:
    """Convert pixel dimensions to millimeters or centimeters.

    If both ``mask`` and ``depth_map_mm`` are supplied, height is estimated
    from the median background depth around the dilated object mask minus the
    median depth within the object. If usable depth samples are unavailable,
    height is ``None``.
    """
    if unit not in {"mm", "cm"}:
        raise ValueError("unit must be either 'mm' or 'cm'.")
    if (
        not np.isfinite([length_px, width_px, pixels_per_mm]).all()
        or length_px < 0
        or width_px < 0
        or pixels_per_mm <= 0
    ):
        raise ValueError(
            "Pixel dimensions must be finite and non-negative; "
            "pixels_per_mm must be positive."
        )

    divisor = pixels_per_mm * (10.0 if unit == "cm" else 1.0)
    length = float(length_px / divisor)
    width = float(width_px / divisor)

    height: float | None = None
    if mask is not None and depth_map_mm is not None:
        height_mm = _estimate_height_mm(mask, depth_map_mm)
        if height_mm is not None:
            height = float(height_mm / (10.0 if unit == "cm" else 1.0))

    return {"length": length, "width": width, "height": height, "unit": unit}