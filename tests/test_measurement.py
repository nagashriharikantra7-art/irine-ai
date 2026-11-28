import pytest

pytest.importorskip("cv2")

from src.dimension_estimation import estimate_dimensions


def test_estimate_dimensions_in_millimeters() -> None:
    measurement = estimate_dimensions(400.0, 200.0, 4.0, unit="mm")

    assert measurement == {
        "length": 100.0,
        "width": 50.0,
        "unit": "mm",
        "accuracy_margin_mm": 0.5,
    }


def test_estimate_dimensions_converts_to_centimeters() -> None:
    measurement = estimate_dimensions(400.0, 200.0, 4.0, unit="cm")

    assert measurement["length"] == pytest.approx(10.0)
    assert measurement["width"] == pytest.approx(5.0)
    assert measurement["unit"] == "cm"


def test_estimate_dimensions_applies_calibration_multiplier() -> None:
    measurement = estimate_dimensions(
        400.0,
        200.0,
        4.0,
        calibration_multiplier=1.04,
    )

    assert measurement["length"] == pytest.approx(104.0)
    assert measurement["width"] == pytest.approx(52.0)


def test_estimate_dimensions_rejects_non_positive_calibration_multiplier() -> None:
    with pytest.raises(ValueError, match="calibration_multiplier"):
        estimate_dimensions(400.0, 200.0, 4.0, calibration_multiplier=0.0)


def test_estimate_dimensions_compensates_for_object_height() -> None:
    measurement = estimate_dimensions(
        400.0,
        200.0,
        4.0,
        object_height_mm=40.0,
        camera_distance_mm=400.0,
    )

    assert measurement["length"] == pytest.approx(90.0)
    assert measurement["width"] == pytest.approx(45.0)


def test_large_homography_scale_mismatch_falls_back_to_pixel_scale() -> None:
    measurement = estimate_dimensions(
        400.0,
        200.0,
        4.0,
        length_mm=20.0,
        width_mm=50.0,
    )

    assert measurement["length"] == pytest.approx(100.0)
    assert measurement["width"] == pytest.approx(50.0)


def test_reference_homography_can_be_trusted_when_scale_differs() -> None:
    measurement = estimate_dimensions(
        400.0,
        200.0,
        4.0,
        length_mm=146.3,
        width_mm=70.9,
        prefer_rectified_dimensions=True,
    )

    assert measurement["length"] == pytest.approx(146.3)
    assert measurement["width"] == pytest.approx(70.9)


def test_height_compensation_has_minimum_scale_factor() -> None:
    measurement = estimate_dimensions(
        400.0,
        200.0,
        4.0,
        object_height_mm=500.0,
        camera_distance_mm=400.0,
    )

    assert measurement["length"] == pytest.approx(20.0)
    assert measurement["width"] == pytest.approx(10.0)