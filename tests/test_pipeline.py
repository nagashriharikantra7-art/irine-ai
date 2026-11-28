import json

import numpy as np
import pytest

pytest.importorskip("cv2")

from src import pipeline


def _reset_live_caches(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "_LIVE_DIMENSION_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_GEOMETRY_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_OUTLIER_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_CONFIRMED_JUMPS", {})


def test_pipeline_returns_json_safe_2d_measurement_and_images(monkeypatch) -> None:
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
            "homography": None,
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
                "detection_source": "yolo",
                "mask": np.ones((20, 30), dtype=np.uint8) * 255,
                "polygon": [[1, 1], [15, 1], [15, 8], [1, 8]],
            }
        ],
    )
    monkeypatch.setattr(
        pipeline, "extract_primary_contour", lambda *args, **kwargs: contour
    )
    monkeypatch.setattr(
        pipeline,
        "fit_oriented_bounding_box",
        lambda _, **kwargs: {
            "center": (8.0, 4.5),
            "length_px": 14.0,
            "width_px": 7.0,
            "angle": 0.0,
            "box_points": contour.reshape(4, 2),
            "length_mm": None,
            "width_mm": None,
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
    monkeypatch.setattr(
        pipeline, "draw_measurement_overlay", lambda *args, **kwargs: image
    )
    monkeypatch.setattr(pipeline, "_encode_png", lambda *args, **kwargs: "encoded-png")

    result = pipeline.run_measurement_pipeline(
        b"image-bytes",
        calibration_mode="manual",
        manual_ppm=2.0,
        marker_size_mm=50.0,
        unit="mm",
        conf_threshold=0.15,
        denoise_method="bilateral",
        nominal={"length": 7.0, "width": 3.5},
        tolerances={
            "length": {"neg_tol": 1.0, "pos_tol": 1.0},
            "width": {"neg_tol": 1.0, "pos_tol": 1.0},
        },
    )

    assert result["objects"][0]["dimensions"] == {
        "length": 7.0,
        "width": 3.5,
        "unit": "mm",
    }
    assert result["calibration"]["ppm"] == 2.0
    assert result["model_filename"]
    assert result["detection_source"] == "yolo"
    assert result["objects"][0]["detection_source"] == "yolo"
    assert result["overall_status"] == "PASS"
    assert result["annotated_image_base64"] == "encoded-png"
    json.dumps(result)


def test_pipeline_skips_metric_measurement_without_calibration(monkeypatch) -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    contour = np.array([[[1, 1]], [[15, 1]], [[15, 8]], [[1, 8]]], dtype=np.int32)
    monkeypatch.setattr(pipeline, "load_image", lambda _: image)
    monkeypatch.setattr(pipeline, "denoise_image", lambda source, method: source)
    monkeypatch.setattr(
        pipeline,
        "get_pixels_per_metric",
        lambda *args, **kwargs: {
            "ppm": None,
            "source": "uncalibrated",
            "marker_corners": None,
            "homography": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "segment_objects",
        lambda *args, **kwargs: [
            {
                "class_id": 1,
                "class_name": "widget",
                "confidence": 0.9,
                "detection_source": "yolo",
                "mask": np.ones((20, 30), dtype=np.uint8) * 255,
                "polygon": [[1, 1], [15, 1], [15, 8], [1, 8]],
            }
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_primary_contour",
        lambda *args, **kwargs: contour,
    )
    monkeypatch.setattr(
        pipeline,
        "fit_oriented_bounding_box",
        lambda *args, **kwargs: {
            "center": (8.0, 4.5),
            "length_px": 14.0,
            "width_px": 7.0,
            "box_points": contour.reshape(4, 2),
        },
    )
    captured_overlay: dict = {}

    def fake_draw(*args, **kwargs):
        captured_overlay.update(kwargs)
        return image

    monkeypatch.setattr(pipeline, "draw_measurement_overlay", fake_draw)
    monkeypatch.setattr(pipeline, "_encode_png", lambda *args, **kwargs: "encoded")

    result = pipeline.run_measurement_pipeline(
        b"image-bytes",
        calibration_mode="aruco",
        manual_ppm=5.0,
        marker_size_mm=50.0,
        unit="mm",
        conf_threshold=0.15,
        denoise_method="none",
        nominal={"length": 100.0, "width": 50.0},
        tolerances={},
    )

    assert result["objects"] == []
    assert result["calibration"]["ppm"] is None
    assert result["raw_pixel_dimensions"] == {
        "length_px": 14.0,
        "width_px": 7.0,
    }
    assert captured_overlay["uncalibrated"] is True
    assert "Needed (S23 / ArUco / Manual)" in captured_overlay["debug_status"]
    assert "px" not in captured_overlay["debug_status"].lower()


def test_uploaded_image_uses_s23_reference_for_metric_dimensions(monkeypatch) -> None:
    image = np.zeros((200, 400, 3), dtype=np.uint8)
    contour = np.array(
        [[[10, 10]], [[303, 10]], [[303, 152]], [[10, 152]]],
        dtype=np.int32,
    )
    points = contour.reshape(4, 2)
    monkeypatch.setattr(pipeline, "load_image", lambda _: image)
    monkeypatch.setattr(pipeline, "denoise_image", lambda source, method: source)
    monkeypatch.setattr(
        pipeline,
        "get_pixels_per_metric",
        lambda *args, **kwargs: {
            "ppm": None,
            "source": "uncalibrated",
            "marker_corners": None,
            "homography": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "segment_objects",
        lambda *args, **kwargs: [
            {
                "class_id": 67,
                "class_name": "cell phone",
                "confidence": 0.95,
                "detection_source": "yolo",
                "mask": np.ones(image.shape[:2], dtype=np.uint8),
                "polygon": points.tolist(),
            }
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_primary_contour",
        lambda *args, **kwargs: contour,
    )

    def fake_geometry(received_contour, *, homography=None):
        return {
            "center": (156.5, 81.0),
            "length_px": 293.0,
            "width_px": 142.0,
            "box_points": points,
            "length_mm": 146.3 if homography is not None else None,
            "width_mm": 70.9 if homography is not None else None,
        }

    monkeypatch.setattr(pipeline, "fit_oriented_bounding_box", fake_geometry)
    monkeypatch.setattr(pipeline, "draw_measurement_overlay", lambda *a, **k: image)
    monkeypatch.setattr(pipeline, "_encode_png", lambda *a, **k: "encoded")
    monkeypatch.setattr(
        pipeline,
        "evaluate_tolerance",
        lambda *args, **kwargs: {
            "dimensions": {},
            "overall_status": "PASS",
        },
    )

    result = pipeline.run_measurement_pipeline(
        b"uploaded-image",
        calibration_mode="aruco",
        manual_ppm=5.0,
        marker_size_mm=50.0,
        unit="mm",
        conf_threshold=0.15,
        denoise_method="none",
        nominal={"length": 146.3, "width": 70.9},
        tolerances={},
    )

    assert result["calibration"]["source"] == "s23_reference"
    assert result["calibration"]["homography"] is not None
    assert result["objects"][0]["dimensions"] == {
        "length": pytest.approx(146.3),
        "width": pytest.approx(70.9),
        "unit": "mm",
    }


def test_live_dimensions_use_per_track_ema(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "_LIVE_DIMENSION_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_OUTLIER_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_CONFIRMED_JUMPS", {})

    first = pipeline._smooth_dimensions(7, "mm", 10.0, 20.0)
    second = pipeline._smooth_dimensions(7, "mm", 12.0, 24.0)
    different_track = pipeline._smooth_dimensions(8, "mm", 20.0, 10.0)

    assert first == (10.0, 20.0)
    assert second == pytest.approx((10.5, 21.0))
    assert different_track == (20.0, 10.0)


def test_live_dimension_smoothing_rejects_single_frame_spike(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "_LIVE_DIMENSION_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_OUTLIER_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_CONFIRMED_JUMPS", {})

    assert pipeline._smooth_dimensions(11, "mm", 100.0, 50.0) == (100.0, 50.0)
    assert pipeline._smooth_dimensions(11, "mm", 180.0, 90.0) == (100.0, 50.0)
    recovered = pipeline._smooth_dimensions(11, "mm", 101.0, 50.5)

    assert recovered == pytest.approx((100.25, 50.125))


def test_live_dimension_smoothing_accepts_confirmed_size_change(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "_LIVE_DIMENSION_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_OUTLIER_CACHE", {})
    monkeypatch.setattr(pipeline, "_LIVE_CONFIRMED_JUMPS", {})

    pipeline._smooth_dimensions(12, "mm", 100.0, 50.0)
    first_jump = pipeline._smooth_dimensions(12, "mm", 200.0, 100.0)
    confirmed_jump = pipeline._smooth_dimensions(12, "mm", 202.0, 101.0)

    assert first_jump == (100.0, 50.0)
    assert confirmed_jump == pytest.approx((125.5, 62.75))


def test_live_geometry_smoothing_tracks_boxes_across_corner_reordering(monkeypatch) -> None:
    monkeypatch.setattr(pipeline, "_LIVE_GEOMETRY_CACHE", {})
    first_points = [[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]]
    shifted_points = np.asarray(first_points, dtype=np.float32) + [8.0, 0.0]
    reordered_points = np.roll(shifted_points, 2, axis=0).tolist()

    pipeline._smooth_live_geometry(
        13,
        "mm",
        [0.0, 0.0, 20.0, 10.0],
        first_points,
    )
    bbox, points, center = pipeline._smooth_live_geometry(
        13,
        "mm",
        [8.0, 0.0, 28.0, 10.0],
        reordered_points,
    )

    assert bbox == pytest.approx([2.0, 0.0, 22.0, 10.0])
    assert np.allclose(
        points,
        [[2.0, 0.0], [22.0, 0.0], [22.0, 10.0], [2.0, 10.0]],
    )
    assert center == pytest.approx([12.0, 5.0])


def test_live_frame_preserves_object_before_calibration(monkeypatch) -> None:
    _reset_live_caches(monkeypatch)
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    contour = np.array([[[10, 10]], [[30, 10]], [[30, 25]], [[10, 25]]], dtype=np.int32)
    mask = np.zeros((40, 60), dtype=np.uint8)
    mask[10:26, 10:31] = 255
    track_calls: list[dict] = []
    monkeypatch.setattr(
        pipeline,
        "get_pixels_per_metric",
        lambda *args, **kwargs: {
            "ppm": None,
            "source": "uncalibrated",
            "marker_corners": None,
            "homography": None,
        },
    )

    def fake_track_objects(*args, **kwargs):
        track_calls.append(kwargs)
        return [
            {
                "track_id": 4,
                "class_id": 67,
                "class_name": "",
                "confidence": 0.9,
                "detection_source": "yolo",
                "mask": mask,
                "polygon": [[10, 10], [30, 10], [30, 25], [10, 25]],
                "model_path": "yolo26n-seg.pt",
            }
        ]

    monkeypatch.setattr(
        pipeline,
        "track_objects",
        fake_track_objects,
    )
    monkeypatch.setattr(
        pipeline,
        "extract_primary_contour",
        lambda *args, **kwargs: contour,
    )
    monkeypatch.setattr(
        pipeline,
        "fit_oriented_bounding_box",
        lambda *args, **kwargs: {
            "center": (20.0, 17.5),
            "length_px": 20.0,
            "width_px": 15.0,
            "box_points": contour.reshape(4, 2),
            "length_mm": None,
            "width_mm": None,
        },
    )

    result = pipeline.run_live_frame(frame)

    assert track_calls[0]["model_choice"] == "pretrained"
    assert result["ppm"] is None
    assert result["objects"][0]["class_name"] == "object"
    assert result["objects"][0]["status"] == "UNCALIBRATED"
    assert result["objects"][0]["length"] is None
    assert result["objects"][0]["pixel_dimensions"] == {
        "length_px": 20.0,
        "width_px": 15.0,
    }
    json.dumps(result)


def test_live_pipeline_attaches_metric_depth_estimate(monkeypatch) -> None:
    _reset_live_caches(monkeypatch)
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    mask = np.ones((24, 32), dtype=np.uint8) * 255
    contour = np.array([[[2, 2]], [[20, 2]], [[20, 15]], [[2, 15]]], dtype=np.int32)

    monkeypatch.setattr(
        pipeline,
        "get_pixels_per_metric",
        lambda *args, **kwargs: {
            "ppm": None,
            "source": "uncalibrated",
            "marker_corners": None,
            "homography": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "track_objects",
        lambda *args, **kwargs: [
            {
                "track_id": 1,
                "class_id": 67,
                "class_name": "cell phone",
                "confidence": 0.9,
                "detection_source": "yolo",
                "mask": mask,
                "polygon": [[2, 2], [20, 2], [20, 15], [2, 15]],
            }
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_primary_contour",
        lambda *args, **kwargs: contour,
    )
    monkeypatch.setattr(
        pipeline,
        "fit_oriented_bounding_box",
        lambda *args, **kwargs: {
            "center": (11.0, 8.5),
            "length_px": 18.0,
            "width_px": 13.0,
            "box_points": contour.reshape(4, 2),
            "length_mm": None,
            "width_mm": None,
        },
    )

    class FakeEstimator:
        def get_depth_map(self, received_frame: np.ndarray) -> np.ndarray:
            assert received_frame.shape == frame.shape
            return np.full(frame.shape[:2], 0.83, dtype=np.float32)

    result = pipeline.run_live_frame(
        frame,
        estimate_distance=True,
        depth_estimator=FakeEstimator(),
    )

    assert result["depth_model"] == pipeline.DEPTH_MODEL_LABEL
    assert result["objects"][0]["distance_mm"] == 830.0
    assert result["objects"][0]["status"] == "UNCALIBRATED"
    json.dumps(result)


def test_missing_optional_depth_runtime_does_not_stop_measurements(monkeypatch) -> None:
    _reset_live_caches(monkeypatch)
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    mask = np.ones((24, 32), dtype=np.uint8) * 255
    contour = np.array([[[2, 2]], [[20, 2]], [[20, 15]], [[2, 15]]], dtype=np.int32)
    monkeypatch.setattr(
        pipeline,
        "get_pixels_per_metric",
        lambda *args, **kwargs: {
            "ppm": 2.0,
            "source": "manual",
            "marker_corners": None,
            "homography": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "track_objects",
        lambda *args, **kwargs: [
            {
                "track_id": 1,
                "class_id": 39,
                "class_name": "bottle",
                "confidence": 0.9,
                "detection_source": "yolo",
                "mask": mask,
                "polygon": [[2, 2], [20, 2], [20, 15], [2, 15]],
            }
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_primary_contour",
        lambda *args, **kwargs: contour,
    )
    monkeypatch.setattr(
        pipeline,
        "fit_oriented_bounding_box",
        lambda *args, **kwargs: {
            "center": (11.0, 8.5),
            "length_px": 18.0,
            "width_px": 13.0,
            "box_points": contour.reshape(4, 2),
            "length_mm": None,
            "width_mm": None,
        },
    )

    class FailedDepthEstimator:
        def get_depth_map(self, received_frame: np.ndarray) -> np.ndarray:
            raise RuntimeError("Optional depth runtime is unavailable.")

    result = pipeline.run_live_frame(
        frame,
        estimate_distance=True,
        depth_estimator=FailedDepthEstimator(),
        calibration_mode="manual",
        manual_ppm=2.0,
    )

    assert result["distance_error"] == "Optional depth runtime is unavailable."
    assert result["depth_model"] is None
    assert result["objects"][0]["length"] == 9.0
    assert result["objects"][0]["distance_mm"] is None


def test_live_pipeline_uses_s23_reference_for_metric_dimensions(monkeypatch) -> None:
    _reset_live_caches(monkeypatch)
    frame = np.zeros((200, 500, 3), dtype=np.uint8)
    phone_mask = np.ones((200, 500), dtype=np.uint8)
    object_mask = np.full((200, 500), 2, dtype=np.uint8)
    phone_contour = np.array(
        [[[10, 10]], [[303, 10]], [[303, 152]], [[10, 152]]],
        dtype=np.int32,
    )
    object_contour = np.array(
        [[[320, 10]], [[440, 10]], [[440, 90]], [[320, 90]]],
        dtype=np.int32,
    )
    phone_points = phone_contour.reshape(4, 2)
    object_points = object_contour.reshape(4, 2)

    monkeypatch.setattr(
        pipeline,
        "get_pixels_per_metric",
        lambda *args, **kwargs: {
            "ppm": None,
            "source": "uncalibrated",
            "marker_corners": None,
            "homography": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "track_objects",
        lambda *args, **kwargs: [
            {
                "track_id": 1,
                "class_id": 67,
                "class_name": "cell phone",
                "confidence": 0.95,
                "detection_source": "yolo",
                "mask": phone_mask,
                "polygon": phone_points.tolist(),
            },
            {
                "track_id": 2,
                "class_id": 73,
                "class_name": "book",
                "confidence": 0.9,
                "detection_source": "yolo",
                "mask": object_mask,
                "polygon": object_points.tolist(),
            },
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_primary_contour",
        lambda mask, **kwargs: phone_contour if mask[0, 0] == 1 else object_contour,
    )

    def fake_geometry(contour, *, homography=None):
        is_phone = int(contour[0, 0, 0]) == 10
        points = phone_points if is_phone else object_points
        return {
            "center": tuple(points.mean(axis=0)),
            "length_px": 293.0 if is_phone else 120.0,
            "width_px": 142.0 if is_phone else 80.0,
            "box_points": points,
            "length_mm": (
                146.3 if is_phone else 60.0
            ) if homography is not None else None,
            "width_mm": (
                70.9 if is_phone else 40.0
            ) if homography is not None else None,
        }

    monkeypatch.setattr(pipeline, "fit_oriented_bounding_box", fake_geometry)

    result = pipeline.run_live_frame(
        frame,
        unit="cm",
        nominal={"length": 15.0, "width": 7.0},
        tolerances={
            "length": {"neg_tol": 100.0, "pos_tol": 100.0},
            "width": {"neg_tol": 100.0, "pos_tol": 100.0},
        },
    )

    assert result["calibration_source"] == "s23_reference"
    assert result["calibration_locked"] is True
    assert result["homography"] is not None
    assert result["objects"][0]["length"] == pytest.approx(14.63)
    assert result["objects"][0]["width"] == pytest.approx(7.09)
    assert result["objects"][1]["length"] == pytest.approx(6.0)
    assert result["objects"][1]["width"] == pytest.approx(4.0)
