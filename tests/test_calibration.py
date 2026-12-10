import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src import calibration
from src.calibration import (
    clear_scale_cache,
    compute_reference_homography,
    compute_ppm_from_aruco,
    get_pixels_per_metric,
)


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


def test_aruco_calibration_detects_known_marker_scale() -> None:
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco support is not installed.")
    ppm, corners = compute_ppm_from_aruco(_synthetic_aruco_image())
    assert ppm == pytest.approx(8.0, rel=0.03)
    assert corners is not None
    assert corners.shape == (4, 2)


def test_aruco_calibration_refines_detected_corners(monkeypatch) -> None:
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco support is not installed.")
    original_corner_subpixel = cv2.cornerSubPix
    observed_shapes: list[tuple[int, ...]] = []

    def refine(image, corners, **kwargs):
        observed_shapes.append(corners.shape)
        return original_corner_subpixel(image, corners, **kwargs)

    monkeypatch.setattr(cv2, "cornerSubPix", refine)

    _, corners = compute_ppm_from_aruco(_synthetic_aruco_image())

    assert observed_shapes == [(4, 1, 2)]
    assert corners is not None
    assert corners.shape == (4, 2)


def test_aruco_calibration_returns_none_without_marker() -> None:
    if not hasattr(cv2, "aruco"):
        pytest.skip("OpenCV ArUco support is not installed.")
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    assert compute_ppm_from_aruco(image) == (None, None)


def test_scale_helper_uses_manual_scale_and_locks_last_aruco_scale(monkeypatch) -> None:
    clear_scale_cache()
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    corners = np.array([[1, 1], [10, 1], [10, 10], [1, 10]], dtype=np.float32)
    scales = iter(((4.0, corners), (None, None)))
    monkeypatch.setattr(calibration, "compute_ppm_from_aruco", lambda *_: next(scales))

    detected = get_pixels_per_metric(image, marker_size_mm=50.0)
    locked = get_pixels_per_metric(image, marker_size_mm=50.0, manual_ppm=5.0)
    manual = get_pixels_per_metric(image, mode="manual", manual_ppm=6.0)

    assert detected["ppm"] == 4.0
    assert detected["source"] == "aruco"
    assert detected["homography"] is not None
    assert locked["ppm"] == 4.0
    assert locked["source"] == "aruco_locked"
    assert locked["marker_corners"] is None
    assert np.allclose(locked["homography"], detected["homography"])
    assert manual == {
        "ppm": 6.0,
        "source": "manual",
        "marker_corners": None,
        "homography": None,
    }
    clear_scale_cache()


def test_missing_aruco_scale_is_explicitly_uncalibrated(monkeypatch) -> None:
    clear_scale_cache()
    monkeypatch.setattr(calibration, "compute_ppm_from_aruco", lambda *_: (None, None))
    result = get_pixels_per_metric(
        np.zeros((41, 60, 3), dtype=np.uint8),
        manual_ppm=7.0,
    )
    assert result["ppm"] is None
    assert result["source"] == "uncalibrated"
    assert result["homography"] is None


def test_aruco_scale_uses_ema_and_locks_homography_until_marker_moves(monkeypatch) -> None:
    clear_scale_cache()
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    original = np.array(
        [[20, 20], [120, 20], [120, 120], [20, 120]],
        dtype=np.float32,
    )
    small_shift = original + np.array([3, 0], dtype=np.float32)
    moved = original + np.array([20, 0], dtype=np.float32)
    detections = iter(((10.0, original), (12.0, small_shift), (20.0, moved)))
    monkeypatch.setattr(
        calibration,
        "compute_ppm_from_aruco",
        lambda *_: next(detections),
    )

    first = get_pixels_per_metric(image)
    second = get_pixels_per_metric(image)
    third = get_pixels_per_metric(image)

    assert first["ppm"] == pytest.approx(10.0)
    assert second["ppm"] == pytest.approx(10.4)
    assert np.allclose(second["homography"], first["homography"])
    assert third["ppm"] == pytest.approx(12.32)
    assert not np.allclose(third["homography"], first["homography"])
    clear_scale_cache()


def test_reference_homography_maps_known_phone_rectangle_to_mm() -> None:
    corners = np.array(
        [[10, 10], [303, 10], [303, 152], [10, 152]],
        dtype=np.float32,
    )

    homography = compute_reference_homography(corners, 146.3, 70.9)
    mapped = cv2.perspectiveTransform(corners.reshape(1, 4, 2), homography)[0]

    expected = np.array(
        [[0, 0], [146.3, 0], [146.3, 70.9], [0, 70.9]],
        dtype=np.float32,
    )
    assert np.allclose(mapped, expected, atol=1e-3)
