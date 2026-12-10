import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from dashboard.visualizations import draw_measurement_overlay


def test_tracked_measurement_overlay_draws_mask_hud_and_returns_rgb() -> None:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[35:85, 45:115] = 255
    points = [[45, 35], [115, 35], [115, 85], [45, 85]]
    result = draw_measurement_overlay(
        image,
        [
            {
                "track_id": 12,
                "class_name": "object",
                "mask": mask,
                "polygon": points,
                "box_points": points,
                "center": [80, 60],
                "length": 70.0,
                "width": 50.0,
                "unit": "mm",
                "status": "PASS",
            }
        ],
        calibration_locked=True,
        pixels_per_mm=4.0,
    )

    assert result.shape == image.shape
    assert not np.array_equal(result, image)
    assert result.dtype == np.uint8


def test_tracked_pill_shows_capitalized_name_and_measurement(monkeypatch) -> None:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    points = [[45, 35], [115, 35], [115, 85], [45, 85]]
    labels: list[str] = []
    original_put_text = cv2.putText

    def capture_label(image, text, *args, **kwargs):
        labels.append(str(text))
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_label)
    draw_measurement_overlay(
        image,
        [
            {
                "track_id": 12,
                "class_name": "cell phone",
                "box_points": points,
                "center": [80, 60],
                "length": 146.2,
                "width": 71.5,
                "unit": "mm",
                "status": "PASS",
            }
        ],
    )

    assert "Cell Phone | 146.2 x 71.5 | accuracy +/- 0.5 mm" in labels


def test_tracked_pill_never_shows_pixel_measurements_before_calibration(monkeypatch) -> None:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    points = [[45, 35], [115, 35], [115, 85], [45, 85]]
    labels: list[str] = []
    original_put_text = cv2.putText

    def capture_label(image, text, *args, **kwargs):
        labels.append(str(text))
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", capture_label)
    draw_measurement_overlay(
        image,
        [
            {
                "track_id": 12,
                "class_name": "cell phone",
                "box_points": points,
                "center": [80, 60],
                "pixel_dimensions": {"length_px": 146.2, "width_px": 71.5},
                "length": None,
                "width": None,
                "unit": "mm",
                "status": "UNCALIBRATED",
            }
        ],
    )

    assert "Cell Phone | CALIBRATION NEEDED" in labels
    assert not any("px" in label.lower() for label in labels)
