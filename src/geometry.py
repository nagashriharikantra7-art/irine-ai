"""Contour-based oriented bounding box geometry."""

from typing import TypedDict

import cv2
import numpy as np


class OrientedBoundingBox(TypedDict):
    """Normalized dimensions and corner points of an oriented rectangle."""

    center: tuple[float, float]
    length_px: float
    width_px: float
    angle: float
    box_points: np.ndarray


def fit_oriented_bounding_box(contour: np.ndarray) -> OrientedBoundingBox:
    """Fit a minimum-area rectangle and report its major-axis dimensions.

    ``angle`` is the major-axis orientation in degrees, normalized to
    ``[-90, 90)``.
    """
    if contour.size == 0 or not np.isfinite(contour).all():
        raise ValueError("contour must be non-empty and contain finite points.")

    (center_x, center_y), (width, height), raw_angle = cv2.minAreaRect(contour)
    length_px = float(max(width, height))
    width_px = float(min(width, height))
    if length_px <= 0:
        raise ValueError("contour must have non-zero area or extent.")

    major_axis_angle = raw_angle if width >= height else raw_angle + 90.0
    angle = float((major_axis_angle + 90.0) % 180.0 - 90.0)
    box_points = cv2.boxPoints(
        ((center_x, center_y), (width, height), raw_angle)
    )
    return {
        "center": (float(center_x), float(center_y)),
        "length_px": length_px,
        "width_px": width_px,
        "angle": angle,
        "box_points": box_points,
    }