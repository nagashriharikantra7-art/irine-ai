import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from config.calibration_config import DEFAULT_CAMERA_MATRIX
from src.calibration import (
    compute_ppm_from_aruco,
    compute_ppm_from_reference_box,
    get_pixels_per_metric,
    project_pixel_to_3d,
)


def _rotated_contour(
    length_px: float = 120.0,
    width_px: float = 60.0,
    angle: float = 27.0,
) -> np.ndarray:
    points = cv2.boxPoints(((180.0, 160.0), (length_px, width_px), angle))
    return np.rint(points).astype(np.int32).reshape(-1, 1, 2)


def _synthetic_aruco_image(size_px: int = 400) -> np.ndarray:
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, "generateImageMarker"):
        marker = aruco.generateImageMarker(dictionary, 0, size_px)
    else:
        marker = np.zeros((size_px, size_px), dtype=np.uint8)
        aruco.drawMarker(dictionary, 0, size_px, marker, 1)
    image = np.full((size_px + 80, size_px + 80, 3), 255, dtype=np.uint8)
    image[40 : 40 + size_px, 40 : 40 + size_px] = cv2.cvtColor(
        marker, cv2.COLOR_GRAY2BGR
    )
    return image


def test_reference_box_calibration_uses_major_axis() -> None:
    contour = _rotated_contour()

    pixels_per_mm = compute_ppm_from_reference_box(contour, known_length_mm=30.0)

    assert pixels_per_mm == pytest.approx(4.0, abs=0.06)


def test_aruco_calibration_detects_known_marker_scale() -> None:
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco support is not installed.")
    image = _synthetic_aruco_image()

    pixels_per_mm, corners = compute_ppm_from_aruco(image, marker_size_mm=50.0)

    assert pixels_per_mm == pytest.approx(8.0, rel=0.03)
    assert corners is not None
    assert corners.shape == (4, 2)


def test_aruco_calibration_returns_none_without_marker() -> None:
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco support is not installed.")
    image = np.full((240, 320, 3), 255, dtype=np.uint8)

    assert compute_ppm_from_aruco(image) == (None, None)


def test_scale_helper_reports_manual_fallback() -> None:
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco support is not installed.")
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    result = get_pixels_per_metric(image, manual_ppm=6.0)

    assert result["ppm"] == 6.0
    assert result["source"] == "manual_fallback"
    assert result["marker_corners"] is None


def test_project_pixel_to_3d_uses_pinhole_intrinsics() -> None:
    camera_matrix = np.array(
        [[800.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]]
    )

    point = project_pixel_to_3d(400.0, 280.0, 1000.0, camera_matrix)

    assert point == pytest.approx((100.0, 100.0, 1000.0))


def test_project_pixel_to_3d_uses_default_camera_matrix() -> None:
    assert project_pixel_to_3d(
        float(DEFAULT_CAMERA_MATRIX[0, 2]),
        float(DEFAULT_CAMERA_MATRIX[1, 2]),
        500.0,
    ) == pytest.approx((0.0, 0.0, 500.0))