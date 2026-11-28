"""Convert 2D pixel-space object dimensions to metric units."""

from typing import TypedDict

import numpy as np


class DimensionEstimate(TypedDict):
    """Estimated planar dimensions in the requested unit."""

    length: float
    width: float
    unit: str
    accuracy_margin_mm: float


def compute_accuracy_margin_mm(
    calibration_source: str = "aruco",
    jitter_mm: float = 0.0,
) -> float:
    """Compute dynamic ± accuracy margin in mm from calibration source and jitter."""
    if str(calibration_source).startswith("aruco"):
        base_margin = 0.5
    elif str(calibration_source) == "focal_estimated":
        base_margin = 5.0
    else:
        base_margin = 1.5
    dynamic_jitter = min(3.0, max(0.0, float(jitter_mm)) * 0.5) if jitter_mm > 0.2 else 0.0
    return round(base_margin + dynamic_jitter, 1)


def estimate_dimensions(
    length_px: float,
    width_px: float,
    pixels_per_mm: float,
    unit: str = "mm",
    calibration_multiplier: float = 1.0,
    object_height_mm: float = 0.0,
    camera_distance_mm: float = 400.0,
    length_mm: float | None = None,
    width_mm: float | None = None,
    prefer_rectified_dimensions: bool = False,
    calibration_source: str = "aruco",
    jitter_mm: float = 0.0,
) -> DimensionEstimate:
    """Convert pixel or rectified dimensions and compensate for object height."""
    if unit not in {"mm", "cm"}:
        raise ValueError("unit must be either 'mm' or 'cm'.")
    if (
        not np.isfinite(
            [
                length_px,
                width_px,
                pixels_per_mm,
                calibration_multiplier,
                object_height_mm,
                camera_distance_mm,
            ]
        ).all()
        or length_px < 0
        or width_px < 0
        or pixels_per_mm <= 0
        or calibration_multiplier <= 0
        or object_height_mm < 0
        or camera_distance_mm <= 0
        or (length_mm is not None and (not np.isfinite(length_mm) or length_mm < 0))
        or (width_mm is not None and (not np.isfinite(width_mm) or width_mm < 0))
        or ((length_mm is None) != (width_mm is None))
    ):
        raise ValueError(
            "Pixel dimensions must be finite and non-negative; "
            "pixels_per_mm, calibration_multiplier, and camera_distance_mm "
            "must be positive; object_height_mm must be non-negative."
        )

    unit_divisor = 10.0 if unit == "cm" else 1.0
    pixel_length_mm = length_px / pixels_per_mm
    pixel_width_mm = width_px / pixels_per_mm
    if length_mm is not None and width_mm is not None:
        length_diff = abs(length_mm - pixel_length_mm) / max(
            pixel_length_mm,
            np.finfo(float).eps,
        )
        width_diff = abs(width_mm - pixel_width_mm) / max(
            pixel_width_mm,
            np.finfo(float).eps,
        )
        if prefer_rectified_dimensions or (
            length_diff <= 0.4 and width_diff <= 0.4
        ):
            base_length_mm = float(length_mm)
            base_width_mm = float(width_mm)
        else:
            base_length_mm = pixel_length_mm
            base_width_mm = pixel_width_mm
    else:
        base_length_mm = pixel_length_mm
        base_width_mm = pixel_width_mm
    height_compensation = max(0.2, 1.0 - object_height_mm / camera_distance_mm)
    correction = height_compensation * calibration_multiplier / unit_divisor
    return {
        "length": float(base_length_mm * correction),
        "width": float(base_width_mm * correction),
        "unit": unit,
        "accuracy_margin_mm": compute_accuracy_margin_mm(
            calibration_source=calibration_source,
            jitter_mm=jitter_mm,
        ),
    }
