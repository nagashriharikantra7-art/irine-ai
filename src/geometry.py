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
    length_mm: float | None
    width_mm: float | None


def fit_oriented_bounding_box(
    contour: np.ndarray,
    homography: np.ndarray | None = None,
) -> OrientedBoundingBox:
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
    result: OrientedBoundingBox = {
        "center": (float(center_x), float(center_y)),
        "length_px": length_px,
        "width_px": width_px,
        "angle": angle,
        "box_points": box_points,
        "length_mm": None,
        "width_mm": None,
    }
    if homography is None:
        return result

    matrix = np.asarray(homography, dtype=np.float32)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("homography must be a finite 3x3 matrix.")
    if abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ValueError("homography must be invertible.")

    points_mm = cv2.perspectiveTransform(
        np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2),
        matrix,
    )
    (center_x_mm, center_y_mm), (width_mm, height_mm), angle_mm = cv2.minAreaRect(
        points_mm
    )
    mm_corners = cv2.boxPoints(
        ((center_x_mm, center_y_mm), (width_mm, height_mm), angle_mm)
    ).reshape(-1, 1, 2)
    inverse_homography = np.linalg.inv(matrix).astype(np.float32)
    pixel_corners = cv2.perspectiveTransform(mm_corners, inverse_homography).reshape(
        4, 2
    )
    center_pixel = cv2.perspectiveTransform(
        np.array([[[center_x_mm, center_y_mm]]], dtype=np.float32),
        inverse_homography,
    ).reshape(2)
    result.update(
        center=(float(center_pixel[0]), float(center_pixel[1])),
        angle=float(angle_mm),
        box_points=pixel_corners,
        length_mm=float(max(width_mm, height_mm)),
        width_mm=float(min(width_mm, height_mm)),
    )
    return result