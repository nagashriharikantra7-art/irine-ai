"""ArUco and manual pixel-to-millimeter calibration for 2D measurements."""

from __future__ import annotations

from threading import Lock
from typing import TypedDict

import cv2
import numpy as np

from config.calibration_config import DEFAULT_MANUAL_PPM, DEFAULT_MARKER_SIZE_MM

_SCALE_CACHE: dict[
    tuple[float, int, int],
    tuple[float, np.ndarray | None, np.ndarray | None],
] = {}
_SCALE_CACHE_LOCK = Lock()
_PPM_EMA_ALPHA = 0.2
_HOMOGRAPHY_MOVE_THRESHOLD_PX = 12.0
_MIN_ARUCO_SIDE_PX = 24.0
_MIN_REALISTIC_PPM = 1.0
_MAX_REALISTIC_PPM = 40.0
_DEFAULT_FOCAL_FACTOR = 0.85


class CalibrationInfo(TypedDict):
    """Active pixels-per-millimeter scale and its source metadata."""

    ppm: float | None
    source: str
    marker_corners: np.ndarray | None
    homography: np.ndarray | None


def estimate_focal_ppm(
    image_shape: tuple[int, ...],
    camera_distance_mm: float = 400.0,
) -> float:
    """Estimate pixels-per-mm using standard pinhole focal-length scaling."""
    if camera_distance_mm <= 0 or not np.isfinite(camera_distance_mm):
        raise ValueError("camera_distance_mm must be a finite positive value.")
    height, width = image_shape[:2]
    focal_px = _DEFAULT_FOCAL_FACTOR * float(max(height, width))
    return float(focal_px / camera_distance_mm)


def compute_ppm_from_aruco(
    image: np.ndarray,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
) -> tuple[float | None, np.ndarray | None]:
    """Detect the first DICT_4X4_50 marker and measure its average side in pixels."""
    if marker_size_mm <= 0 or not np.isfinite(marker_size_mm):
        raise ValueError("marker_size_mm must be a finite positive value.")
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty grayscale or color image.")
    if not hasattr(cv2, "aruco"):
        return None, None

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    grayscale = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detection_image = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(grayscale)
    if hasattr(aruco, "DetectorParameters"):
        parameters = aruco.DetectorParameters()
    else:
        parameters = aruco.DetectorParameters_create()
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 23
    parameters.adaptiveThreshWinSizeStep = 10
    parameters.minMarkerPerimeterRate = 0.04
    parameters.errorCorrectionRate = 0.4
    parameters.minDistanceToBorder = 10
    if hasattr(aruco, "ArucoDetector"):
        corners, _, _ = aruco.ArucoDetector(
            dictionary,
            parameters,
        ).detectMarkers(detection_image)
    else:
        corners, _, _ = aruco.detectMarkers(
            detection_image,
            dictionary,
            parameters=parameters,
        )
    if not corners:
        return None, None

    marker_corners = np.asarray(corners[0], dtype=np.float32).reshape(4, 1, 2)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )
    cv2.cornerSubPix(
        grayscale,
        marker_corners,
        winSize=(3, 3),
        zeroZone=(-1, -1),
        criteria=criteria,
    )
    marker_corners = marker_corners.reshape(4, 2)
    side_lengths = np.linalg.norm(
        marker_corners - np.roll(marker_corners, -1, axis=0), axis=1
    )
    average_side_px = float(np.mean(side_lengths))
    if not np.isfinite(average_side_px) or average_side_px < _MIN_ARUCO_SIDE_PX:
        return None, None
    ppm = average_side_px / marker_size_mm
    if not (_MIN_REALISTIC_PPM <= ppm <= _MAX_REALISTIC_PPM):
        return None, None
    return ppm, marker_corners


def _marker_homography(
    marker_corners: np.ndarray | None,
    marker_size_mm: float,
) -> np.ndarray | None:
    """Map detected marker pixels to its known square millimeter plane."""
    if marker_corners is None:
        return None
    destination = np.array(
        [
            [0.0, 0.0],
            [marker_size_mm, 0.0],
            [marker_size_mm, marker_size_mm],
            [0.0, marker_size_mm],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(
        np.asarray(marker_corners, dtype=np.float32).reshape(4, 2),
        destination,
    )
    if not np.isfinite(homography).all() or abs(np.linalg.det(homography)) < 1e-12:
        return None
    return homography


def compute_reference_homography(
    rectangle_corners_px: np.ndarray,
    length_mm: float,
    width_mm: float,
) -> np.ndarray:
    """Map a detected oriented rectangle to its known planar dimensions."""
    corners = np.asarray(rectangle_corners_px, dtype=np.float32).reshape(-1, 2)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("rectangle_corners_px must contain four finite 2D points.")
    if (
        not np.isfinite([length_mm, width_mm]).all()
        or length_mm <= 0
        or width_mm <= 0
    ):
        raise ValueError("Reference dimensions must be finite and positive.")

    edge_lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    if not np.isfinite(edge_lengths).all() or np.min(edge_lengths) <= 0:
        raise ValueError("Reference rectangle must have four non-zero edges.")
    longest_edge = int(np.argmax(edge_lengths))
    ordered_corners = np.roll(corners, -longest_edge, axis=0)
    destination = np.array(
        [
            [0.0, 0.0],
            [length_mm, 0.0],
            [length_mm, width_mm],
            [0.0, width_mm],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(ordered_corners, destination)
    if (
        not np.isfinite(homography).all()
        or abs(float(np.linalg.det(homography))) < 1e-12
    ):
        raise ValueError("Unable to compute a valid reference homography.")
    return homography


def get_pixels_per_metric(
    image: np.ndarray,
    mode: str = "aruco",
    manual_ppm: float = DEFAULT_MANUAL_PPM,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    *,
    use_scale_cache: bool = True,
    allow_focal_fallback: bool = False,
    camera_distance_mm: float = 400.0,
) -> CalibrationInfo:
    """Return ArUco, focal-estimated, or manual pixel-to-millimeter scale."""
    if mode not in {"aruco", "manual", "auto"}:
        raise ValueError("mode must be 'aruco', 'manual', or 'auto'.")
    if not np.isfinite(manual_ppm) or manual_ppm <= 0:
        raise ValueError("manual_ppm must be a finite positive value.")
    if mode == "manual":
        return {
            "ppm": float(manual_ppm),
            "source": "manual",
            "marker_corners": None,
            "homography": None,
        }
    if mode == "auto":
        return {
            "ppm": estimate_focal_ppm(image.shape, camera_distance_mm),
            "source": "focal_estimated",
            "marker_corners": None,
            "homography": None,
        }

    ppm, marker_corners = compute_ppm_from_aruco(image, marker_size_mm)
    homography = _marker_homography(marker_corners, marker_size_mm)
    height, width = image.shape[:2]
    cache_key = (float(marker_size_mm), width, height)
    if ppm is not None:
        if use_scale_cache:
            with _SCALE_CACHE_LOCK:
                cached = _SCALE_CACHE.get(cache_key)
                if cached is None:
                    smoothed_ppm = ppm
                    locked_homography = homography
                    locked_corners = (
                        marker_corners.copy()
                        if marker_corners is not None
                        else None
                    )
                else:
                    cached_ppm, cached_homography, locked_corners = cached
                    smoothed_ppm = (
                        _PPM_EMA_ALPHA * ppm
                        + (1.0 - _PPM_EMA_ALPHA) * cached_ppm
                    )
                    marker_moved = (
                        marker_corners is not None
                        and locked_corners is not None
                        and float(
                            np.max(
                                np.linalg.norm(
                                    marker_corners - locked_corners,
                                    axis=1,
                                )
                            )
                        )
                        > _HOMOGRAPHY_MOVE_THRESHOLD_PX
                    )
                    if marker_moved or cached_homography is None:
                        locked_homography = homography
                        locked_corners = (
                            marker_corners.copy()
                            if marker_corners is not None
                            else locked_corners
                        )
                    else:
                        locked_homography = cached_homography
                _SCALE_CACHE[cache_key] = (
                    smoothed_ppm,
                    locked_homography,
                    locked_corners,
                )
        else:
            smoothed_ppm = ppm
            locked_homography = homography
        return {
            "ppm": smoothed_ppm,
            "source": "aruco",
            "marker_corners": marker_corners,
            "homography": locked_homography,
        }

    if use_scale_cache:
        with _SCALE_CACHE_LOCK:
            cached_calibration = _SCALE_CACHE.get(cache_key)
        if cached_calibration is not None:
            cached_ppm, cached_homography, _ = cached_calibration
            return {
                "ppm": cached_ppm,
                "source": "aruco_locked",
                "marker_corners": None,
                "homography": cached_homography,
            }
    if allow_focal_fallback:
        return {
            "ppm": estimate_focal_ppm(image.shape, camera_distance_mm),
            "source": "focal_estimated",
            "marker_corners": None,
            "homography": None,
        }
    return {
        "ppm": None,
        "source": "uncalibrated",
        "marker_corners": None,
        "homography": None,
    }


def clear_scale_cache() -> None:
    """Clear cached ArUco scales, primarily for isolated tests and sessions."""
    with _SCALE_CACHE_LOCK:
        _SCALE_CACHE.clear()
