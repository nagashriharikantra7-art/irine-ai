import json

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("yaml")

from src import pipeline


def test_pipeline_returns_json_safe_measurement_and_images(monkeypatch) -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    contour = np.array([[[1, 1]], [[15, 1]], [[15, 8]], [[1, 8]]], dtype=np.int32)
    monkeypatch.setattr(pipeline, "load_image", lambda _: image)
    monkeypatch.setattr(pipeline, "denoise_image", lambda source, method: source)
    monkeypatch.setattr(
        pipeline,
        "get_pixels_per_metric",
        lambda *args, **kwargs: {
            "ppm": 2.0,
            "source": "manual",
            "marker_corners": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "segment_objects",
        lambda *args, **kwargs: [
            {
                "class_id": 1,
                "class_name": "widget",
                "confidence": 0.95,
                "mask": np.ones((20, 30), dtype=np.uint8) * 255,
                "polygon": np.array([[1, 1], [15, 1], [15, 8], [1, 8]]),
            }
        ],
    )
    monkeypatch.setattr(
        pipeline, "extract_primary_contour", lambda *args, **kwargs: contour
    )
    monkeypatch.setattr(
        pipeline,
        "fit_oriented_bounding_box",
        lambda _: {
            "center": (8.0, 4.5),
            "length_px": 14.0,
            "width_px": 7.0,
            "angle": 0.0,
            "box_points": contour.reshape(4, 2),
        },
    )
    monkeypatch.setattr(
        pipeline,
        "estimate_dimensions",
        lambda *args, **kwargs: {
            "length": 7.0,
            "width": 3.5,
            "height": None,
            "unit": "mm",
        },
    )
    monkeypatch.setattr(
        pipeline,
        "evaluate_tolerance",
        lambda *args, **kwargs: {
            "dimensions": {"length": {"status": "PASS"}},
            "overall_status": "PASS",
        },
    )
    monkeypatch.setattr(pipeline, "draw_measurement_overlay", lambda *args, **kwargs: image)
    monkeypatch.setattr(pipeline, "_encode_png", lambda *args, **kwargs: "encoded-png")

    result = pipeline.run_measurement_pipeline(
        b"image-bytes",
        calibration_mode="manual",
        manual_ppm=2.0,
        marker_size_mm=50.0,
        unit="mm",
        conf_threshold=0.5,
        denoise_method="bilateral",
        nominal={"length": 7.0},
        tolerances={"length": {"neg_tol": 1.0, "pos_tol": 1.0}},
    )

    assert result["objects"][0]["dimensions"]["length"] == 7.0
    assert result["calibration"]["ppm"] == 2.0
    assert result["overall_status"] == "PASS"
    assert result["annotated_image_base64"] == "encoded-png"
    json.dumps(result)


def test_live_pipeline_reuses_last_aruco_scale_when_marker_is_occluded(
    monkeypatch,
) -> None:
    scales = iter(
        (
            {"ppm": 4.0, "source": "aruco", "marker_corners": [[1, 1], [4, 1], [4, 4], [1, 4]]},
            {"ppm": 5.0, "source": "manual_fallback", "marker_corners": None},
        )
    )
    monkeypatch.setattr(pipeline, "_LIVE_SCALE_CACHE", {})
    monkeypatch.setattr(pipeline, "get_pixels_per_metric", lambda *_args, **_kwargs: next(scales))
    monkeypatch.setattr(pipeline, "track_objects", lambda *_args, **_kwargs: [])
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    options = {
        "calibration_mode": "aruco",
        "manual_ppm": 5.0,
        "marker_size_mm": 50.0,
        "nominal": {"length": 100.0},
    }

    first = pipeline.run_live_frame(frame, **options)
    second = pipeline.run_live_frame(frame, **options)

    assert first["ppm"] == second["ppm"] == 4.0
    assert first["calibration_source"] == "aruco"
    assert second["calibration_source"] == "aruco_locked"
    assert second["frame_width"] == 32
    assert second["frame_height"] == 24
