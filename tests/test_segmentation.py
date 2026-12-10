import sys
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src import segmentation


def _result(
    masks: np.ndarray | None,
    class_ids: list[int] | None = None,
    confidences: list[float] | None = None,
    track_ids: list[int] | None = None,
    class_names: dict[int, str] | None = None,
) -> SimpleNamespace:
    """Create an Ultralytics-like result for model-independent tests."""
    count = 0 if masks is None else len(masks)
    boxes = SimpleNamespace(
        cls=np.asarray(class_ids or [0] * count, dtype=np.float32),
        conf=np.asarray(confidences or [0.9] * count, dtype=np.float32),
        id=None if track_ids is None else np.asarray(track_ids, dtype=np.float32),
    )
    return SimpleNamespace(
        masks=None if masks is None else SimpleNamespace(data=masks),
        boxes=boxes,
        names=class_names or {0: "bottle"},
    )


@pytest.mark.parametrize(
    ("model_choice", "custom_exists"),
    [("custom", True), ("pretrained", True), ("pretrained", False)],
)
def test_model_loader_respects_model_choice(
    monkeypatch,
    tmp_path,
    model_choice: str,
    custom_exists: bool,
) -> None:
    custom_path = tmp_path / "best.pt"
    if custom_exists:
        custom_path.touch()
    model_names: list[str] = []

    def fake_yolo(name: str):
        model_names.append(name)
        return object()

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=fake_yolo))
    monkeypatch.setattr(segmentation, "CUSTOM_MODEL_PATH", custom_path)
    monkeypatch.setattr(segmentation, "FALLBACK_MODEL_NAME", "yolo26n-seg.pt")
    monkeypatch.setattr(segmentation, "_ACTIVE_MODEL_FILENAME", None)
    monkeypatch.setattr(segmentation, "_ACTIVE_MODEL_PATH", None)
    segmentation._load_model.cache_clear()
    try:
        segmentation._load_model(model_choice)
    finally:
        segmentation._load_model.cache_clear()

    expected = str(custom_path) if model_choice == "custom" else "yolo26n-seg.pt"
    assert model_names == [expected]
    assert segmentation.get_active_model_filename() == (
        "best.pt" if model_choice == "custom" else "yolo26n-seg.pt"
    )


def test_segment_objects_uses_yolo_and_resizes_binary_masks(monkeypatch) -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    mask = np.zeros((1, 20, 30), dtype=np.float32)
    mask[0, 5:15, 8:22] = 1
    result = _result(mask)
    calls: list[dict] = []

    class FakeModel:
        def predict(self, **kwargs):
            calls.append(kwargs)
            return [result]

    model_choices: list[str] = []
    monkeypatch.setattr(
        segmentation,
        "_load_model",
        lambda choice="pretrained": model_choices.append(choice) or FakeModel(),
    )
    detections = segmentation.segment_objects(image)

    assert calls[0]["source"] is image
    assert model_choices == ["pretrained"]
    assert calls[0]["conf"] == 0.15
    assert calls[0]["retina_masks"] is True
    assert len(detections) == 1
    assert detections[0]["class_name"] == "bottle"
    assert detections[0]["mask"].shape == image.shape[:2]
    assert detections[0]["mask"].dtype == np.uint8
    assert set(np.unique(detections[0]["mask"])) == {0, 255}
    assert np.asarray(detections[0]["polygon"]).ndim == 2
    assert detections[0]["detection_source"] == "yolo"


def test_marker_overlapping_yolo_detection_is_excluded(monkeypatch) -> None:
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    mask = np.zeros((1, 40, 40), dtype=np.float32)
    mask[0, 5:25, 5:25] = 1
    result = _result(mask)

    class FakeModel:
        def predict(self, **_kwargs):
            return [result]

    monkeypatch.setattr(segmentation, "_load_model", lambda *_args: FakeModel())
    monkeypatch.setattr(
        segmentation,
        "CUSTOM_MODEL_PATH",
        segmentation.PROJECT_ROOT / "missing-best.pt",
    )
    marker_polygon = np.array([[10, 10], [20, 10], [20, 20], [10, 20]])

    assert segmentation.segment_objects(
        image,
        exclude_polygon=marker_polygon,
    ) == []


def test_custom_model_miss_tries_pretrained_yolo_before_contours(
    monkeypatch,
    tmp_path,
) -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    custom_path = tmp_path / "best.pt"
    custom_path.touch()
    mask = np.zeros((1, 40, 60), dtype=np.float32)
    mask[0, 5:25, 10:40] = 1
    calls: list[tuple[str, dict]] = []

    class EmptyModel:
        def predict(self, **kwargs):
            calls.append(("custom", kwargs))
            return [_result(None)]

    class FallbackModel:
        def predict(self, **kwargs):
            calls.append(("fallback", kwargs))
            return [_result(mask)]

    monkeypatch.setattr(segmentation, "CUSTOM_MODEL_PATH", custom_path)
    monkeypatch.setattr(segmentation, "FALLBACK_MODEL_NAME", "yolo26n-seg.pt")
    monkeypatch.setattr(segmentation, "_load_model", lambda *_args: EmptyModel())
    monkeypatch.setattr(segmentation, "_load_fallback_model", FallbackModel)

    detections = segmentation.segment_objects(
        image,
        conf_threshold=0.15,
        model_choice="custom",
    )

    assert [name for name, _ in calls] == ["custom", "fallback"]
    assert calls[1][1]["conf"] == 0.15
    assert calls[1][1]["retina_masks"] is True
    assert detections[0]["detection_source"] == "yolo"
    assert detections[0]["model_path"] == "yolo26n-seg.pt"


def test_custom_model_does_not_run_pretrained_model_for_generic_labels(
    monkeypatch,
    tmp_path,
) -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    custom_path = tmp_path / "best.pt"
    custom_path.touch()
    custom_mask = np.zeros((1, 100, 100), dtype=np.float32)
    custom_mask[0, 20:60, 20:60] = 1
    pretrained_calls: list[str] = []

    class CustomModel:
        def predict(self, **_kwargs):
            return [_result(custom_mask, class_names={0: "object"})]

    def load_model(model_choice="pretrained"):
        assert model_choice == "custom"
        return CustomModel()

    monkeypatch.setattr(segmentation, "CUSTOM_MODEL_PATH", custom_path)
    monkeypatch.setattr(segmentation, "_load_model", load_model)

    def unexpected_fallback():
        pretrained_calls.append("called")
        raise AssertionError("Pretrained lookup should not run for custom detections.")

    monkeypatch.setattr(segmentation, "_load_fallback_model", unexpected_fallback)

    detections = segmentation.segment_objects(image, model_choice="custom")

    expected_mask = (custom_mask[0] > 0.5).astype(np.uint8) * 255
    assert detections[0]["class_name"] == "object"
    assert np.array_equal(detections[0]["mask"], expected_mask)
    assert detections[0]["polygon"] == segmentation._mask_polygon(expected_mask)
    assert detections[0]["model_path"] == str(custom_path)
    assert pretrained_calls == []


def test_empty_yolo_class_name_is_replaced_with_object(monkeypatch) -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    mask = np.zeros((1, 40, 60), dtype=np.float32)
    mask[0, 5:25, 10:40] = 1
    result = _result(mask, class_names={0: "   "})

    class FakeModel:
        def predict(self, **_kwargs):
            return [result]

    monkeypatch.setattr(segmentation, "_load_model", lambda *_args: FakeModel())
    monkeypatch.setattr(
        segmentation,
        "CUSTOM_MODEL_PATH",
        segmentation.PROJECT_ROOT / "missing-best.pt",
    )

    detections = segmentation.segment_objects(image)

    assert detections[0]["class_name"] == "object"


def test_contour_fallback_runs_only_when_yolo_returns_no_object(monkeypatch) -> None:
    image = np.full((160, 200, 3), 235, dtype=np.uint8)
    cv2.rectangle(image, (55, 45), (150, 120), (35, 35, 35), thickness=-1)
    calls = {"predict": 0}

    class EmptyModel:
        def predict(self, **_kwargs):
            calls["predict"] += 1
            return [_result(None)]

    monkeypatch.setattr(segmentation, "_load_model", lambda *_args: EmptyModel())
    monkeypatch.setattr(
        segmentation,
        "CUSTOM_MODEL_PATH",
        segmentation.PROJECT_ROOT / "missing-best.pt",
    )
    detections = segmentation.segment_objects(image)

    assert calls["predict"] == 1
    assert detections
    assert all(item["class_name"] == "object" for item in detections)
    assert detections[0]["mask"].shape == image.shape[:2]
    assert detections[0]["polygon"]
    assert detections[0]["detection_source"] == "contour_fallback"


def test_tracker_calls_yolo_persistently_and_preserves_track_ids(monkeypatch) -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((1, 20, 20), dtype=np.float32)
    mask[0, 3:14, 3:14] = 1
    result = _result(mask, track_ids=[7])

    class FakeModel:
        def track(self, received_frame, **kwargs):
            assert received_frame is image
            assert kwargs == {
                "persist": True,
                "tracker": "bytetrack.yaml",
                "conf": 0.15,
                    "iou": 0.45,
                    "agnostic_nms": True,
                "verbose": False,
                "retina_masks": True,
            }
            return [result]

    monkeypatch.setattr(segmentation, "_load_model", lambda *_args: FakeModel())
    monkeypatch.setattr(
        segmentation,
        "CUSTOM_MODEL_PATH",
        segmentation.PROJECT_ROOT / "missing-best.pt",
    )
    first = segmentation.track_objects(image)
    second = segmentation.track_objects(image)

    assert first[0]["track_id"] == second[0]["track_id"] == 7


def test_contour_fallback_tracking_reuses_id_for_overlapping_boxes(monkeypatch) -> None:
    image = np.full((160, 200, 3), 235, dtype=np.uint8)
    model = SimpleNamespace(track=lambda *_args, **_kwargs: [_result(None)])
    monkeypatch.setattr(segmentation, "_load_model", lambda *_args: model)
    monkeypatch.setattr(
        segmentation,
        "CUSTOM_MODEL_PATH",
        segmentation.PROJECT_ROOT / "missing-best.pt",
    )
    monkeypatch.setattr(segmentation, "_FALLBACK_TRACKS", {})
    monkeypatch.setattr(segmentation, "_NEXT_FALLBACK_TRACK_ID", 1_000_000)
    monkeypatch.setattr(segmentation, "_CONSECUTIVE_YOLO_MISSES", 0)

    cv2.rectangle(image, (55, 45), (150, 120), (35, 35, 35), thickness=-1)
    assert segmentation.track_objects(image) == []
    assert segmentation.track_objects(image) == []
    first = segmentation.track_objects(image)
    moved = np.full_like(image, 235)
    cv2.rectangle(moved, (57, 46), (152, 121), (35, 35, 35), thickness=-1)
    second = segmentation.track_objects(moved)

    assert first
    assert second
    assert first[0]["track_id"] == second[0]["track_id"]


def test_tracking_fallback_waits_for_three_misses_and_resets_on_yolo(monkeypatch) -> None:
    image = np.full((160, 200, 3), 235, dtype=np.uint8)
    cv2.rectangle(image, (55, 45), (150, 120), (35, 35, 35), thickness=-1)
    mask = np.zeros((1, 160, 200), dtype=np.float32)
    mask[0, 45:121, 55:151] = 1
    results = [_result(None), _result(None), _result(None), _result(mask, track_ids=[7])]

    class Model:
        def track(self, *_args, **_kwargs):
            return [results.pop(0)]

    monkeypatch.setattr(segmentation, "_load_model", lambda *_args: Model())
    monkeypatch.setattr(
        segmentation,
        "CUSTOM_MODEL_PATH",
        segmentation.PROJECT_ROOT / "missing-best.pt",
    )
    monkeypatch.setattr(segmentation, "_CONSECUTIVE_YOLO_MISSES", 0)
    monkeypatch.setattr(segmentation, "_FALLBACK_TRACKS", {})

    assert segmentation.track_objects(image) == []
    assert segmentation.track_objects(image) == []
    fallback = segmentation.track_objects(image)
    recovered = segmentation.track_objects(image)

    assert fallback
    assert fallback[0]["detection_source"] == "contour_fallback"
    assert recovered[0]["detection_source"] == "yolo"
    assert recovered[0]["track_id"] == 7
    assert segmentation._CONSECUTIVE_YOLO_MISSES == 0
