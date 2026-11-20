import pytest

pytest.importorskip("cv2")

from src.dimension_estimation import estimate_dimensions


def test_estimate_dimensions_in_millimeters() -> None:
    measurement = estimate_dimensions(400.0, 200.0, 4.0, unit="mm")

    assert measurement == {
        "length": 100.0,
        "width": 50.0,
        "height": None,
        "unit": "mm",
    }


def test_estimate_dimensions_converts_to_centimeters() -> None:
    measurement = estimate_dimensions(400.0, 200.0, 4.0, unit="cm")

    assert measurement["length"] == pytest.approx(10.0)
    assert measurement["width"] == pytest.approx(5.0)
    assert measurement["height"] is None
    assert measurement["unit"] == "cm"