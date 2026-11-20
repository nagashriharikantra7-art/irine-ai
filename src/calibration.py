"""Pixel-to-metric and camera projection calibration helpers."""

from typing import TypedDict

import cv2
import numpy as np

from config.calibration_config import (
    ARUCO_DICT_NAME,
    DEFAULT_CAMERA_MATRIX,
    DEFAULT_MANUAL_PPM,
    DEFAULT_MARKER_SIZE_MM,
)


class PixelScale(TypedDict):
    """Pixel scale and its calibration source."""

    ppm: float
    source: str
    marker_corners: np.ndarray | None


def compute_ppm_from_aruco(
    image: np.ndarray,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    dict_name: str = ARUCO_DICT_NAME,
) -> tuple[float | None, np.ndarray | None]:
    """Estimate pixels per millimeter from the first detected ArUco marker.

    The scale is the mean length of the marker's four sides divided by its
    known physical side length. Marker corners are returned as a ``(4, 2)``
    array in image pixel coordinates.
    """
    if marker_size_mm <= 0 or not np.isfinite(marker_size_mm):
        raise ValueError("marker_size_mm must be a finite positive value.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("OpenCV ArUco support is unavailable.")

    aruco = cv2.aruco
    dictionary_id = getattr(aruco, dict_name, None)
    if dictionary_id is None:
        raise ValueError(f"Unknown ArUco dictionary: {dict_name}")
    dictionary = aruco.getPredefinedDictionary(dictionary_id)

    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary)
        detected_corners, marker_ids, _ = detector.detectMarkers(image)
    else:
        detected_corners, marker_ids, _ = aruco.detectMarkers(image, dictionary)
    if marker_ids is None or len(detected_corners) == 0:
        return None, None

    marker_corners = np.asarray(detected_corners[0], dtype=np.float32).reshape(4, 2)
    side_vectors = np.roll(marker_corners, -1, axis=0) - marker_corners
    side_lengths = np.linalg.norm(side_vectors, axis=1)
    pixels_per_mm = float(np.mean(side_lengths) / marker_size_mm)
    return pixels_per_mm, marker_corners


def compute_ppm_from_reference_box(
    contour: np.ndarray,
    known_length_mm: float,
) -> float:
    """Compute pixels per millimeter from a contour's major rectangle axis."""
    if known_length_mm <= 0 or not np.isfinite(known_length_mm):
        raise ValueError("known_length_mm must be a finite positive value.")
    if contour.size == 0:
        raise ValueError("contour must not be empty.")

    _, (width_px, height_px), _ = cv2.minAreaRect(contour)
    major_axis_px = max(width_px, height_px)
    if major_axis_px <= 0:
        raise ValueError("contour must have a non-zero major axis.")
    return float(major_axis_px / known_length_mm)


def get_pixels_per_metric(
    image: np.ndarray,
    mode: str = "aruco",
    manual_ppm: float = DEFAULT_MANUAL_PPM,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
) -> PixelScale:
    """Get scale from ArUco or manual calibration.

    ArUco mode falls back to ``manual_ppm`` if no marker is detected and
    identifies that fallback in the returned ``source`` value.
    """
    if manual_ppm <= 0 or not np.isfinite(manual_ppm):
        raise ValueError("manual_ppm must be a finite positive value.")
    if mode == "manual":
        return {
            "ppm": float(manual_ppm),
            "source": "manual",
            "marker_corners": None,
        }
    if mode != "aruco":
        raise ValueError("mode must be either 'aruco' or 'manual'.")

    ppm, marker_corners = compute_ppm_from_aruco(image, marker_size_mm)
    if ppm is None:
        return {
            "ppm": float(manual_ppm),
            "source": "manual_fallback",
            "marker_corners": None,
        }
    return {"ppm": ppm, "source": "aruco", "marker_corners": marker_corners}


def project_pixel_to_3d(
    u: float,
    v: float,
    depth_mm: float,
    camera_matrix: np.ndarray = DEFAULT_CAMERA_MATRIX,
) -> tuple[float, float, float]:
    """Project a pixel coordinate and depth to camera-frame millimeters."""
    if not np.isfinite([u, v, depth_mm]).all() or depth_mm <= 0:
        raise ValueError("Pixel coordinates must be finite and depth_mm positive.")
    intrinsics = np.asarray(camera_matrix, dtype=np.float64)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("camera_matrix must be a finite 3x3 matrix.")

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    if fx <= 0 or fy <= 0:
        raise ValueError("Camera focal lengths fx and fy must be positive.")
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    x_mm = (u - cx) * depth_mm / fx
    y_mm = (v - cy) * depth_mm / fy
    return float(x_mm), float(y_mm), float(depth_mm)