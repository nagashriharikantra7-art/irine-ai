from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src import segmentation


def _result(
    masks: np.ndarray,
    class_ids: list[int] | None = None,
    confidences: list[float] | None = None,
    names: dict[int, str] | None = None,
) -> SimpleNamespace:
    """Create a small Ultralytics-like result object for model-free tests."""
    count = len(masks)
    return SimpleNamespace(
        masks=SimpleNamespace(data=masks),
        boxes=SimpleNamespace(
            cls=np.asarray(class_ids or [0] * count, dtype=np.float32),
            conf=np.asarray(confidences or [0.9] * count, dtype=np.float32),
        ),
        names=names or {0: "bottle"},
    )


def test_universal_returns_common_yolo_segmentation(monkeypatch) -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    mask = np.zeros((20, 30), dtype=np.float32)
    mask[5:15, 8:22] = 1
    result = _result(mask[np.newaxis], names={0: "bottle"})
    model = SimpleNamespace(predict=lambda **_: [result])
    model_names = []

    def load_model(name: str, model_type: str = "yolo"):
        model_names.append((name, model_type))
        return model

    monkeypatch.setattr(segmentation, "_load_model", load_model)

    detections = segmentation.segment_objects(image)

    assert model_names == [("yolo26n-seg.pt", "yolo")]
    assert len(detections) == 1
    assert detections[0]["class_name"] == "bottle"
    assert detections[0]["mask"].dtype == np.uint8
    assert set(np.unique(detections[0]["mask"])) == {0, 255}
    assert detections[0]["polygon"].ndim == 2


def test_unknown_yolo_class_triggers_center_prompted_fastsam(monkeypatch) -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    yolo_result = _result(
        np.ones((1, 20, 30), dtype=np.float32),
        class_ids=[0],
        names={0: "unknown gadget"},
    )
    prompted_mask = np.zeros((20, 30), dtype=np.float32)
    prompted_mask[5:16, 8:23] = 1
    oversized_mask = np.ones((20, 30), dtype=np.float32)
    fastsam_result = _result(
        np.stack([prompted_mask, oversized_mask]),
        confidences=[0.8, 0.99],
    )
    calls: list[tuple[str, dict]] = []

    class FakeModel:
        def __init__(self, source: str):
            self.source = source

        def predict(self, **kwargs):
            calls.append((self.source, kwargs))
            return [yolo_result] if self.source == "yolo26n-seg.pt" else [fastsam_result]

    monkeypatch.setattr(
        segmentation,
        "_load_model",
        lambda source, model_type="yolo": FakeModel(source),
    )

    detections = segmentation.segment_objects(image)

    assert len(detections) == 1
    assert detections[0]["class_id"] == 0
    assert detections[0]["class_name"] == "object"
    assert calls[1][1]["points"] == [[15, 10]]
    assert calls[1][1]["labels"] == [1]
    assert np.count_nonzero(detections[0]["mask"]) / detections[0]["mask"].size <= 0.8


def test_fastsam_masks_overlapping_exclusion_polygon_are_removed(monkeypatch) -> None:
    image = np.zeros((30, 30, 3), dtype=np.uint8)
    prompt_mask = np.zeros((30, 30), dtype=np.float32)
    prompt_mask[5:25, 5:25] = 1
    result = _result(prompt_mask[np.newaxis])

    class FakeModel:
        def predict(self, **_):
            return [result]

    monkeypatch.setattr(
        segmentation,
        "_load_model",
        lambda source, model_type="yolo": (
            SimpleNamespace(predict=lambda **_: [])
            if model_type == "yolo"
            else FakeModel()
        ),
    )
    marker_polygon = np.array([[14, 14], [18, 14], [18, 18], [14, 18]])

    detections = segmentation.segment_objects(
        image,
        exclude_polygon=marker_polygon,
    )

    assert detections == []


def test_custom_mode_preserves_custom_class_name(monkeypatch, tmp_path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.float32)
    mask[4:16, 4:16] = 1
    model = SimpleNamespace(
        predict=lambda **_: [
            _result(mask[np.newaxis], names={0: "custom bracket"})
        ]
    )
    monkeypatch.setattr(segmentation, "CUSTOM_MODEL_PATH", weights)
    monkeypatch.setattr(
        segmentation,
        "_load_model",
        lambda source, model_type="yolo": model,
    )

    detections = segmentation.segment_objects(image, model_mode="custom")

    assert len(detections) == 1
    assert detections[0]["class_name"] == "custom bracket"


def test_custom_mode_errors_when_weights_are_missing(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        segmentation,
        "CUSTOM_MODEL_PATH",
        tmp_path / "missing-best.pt",
    )

    with pytest.raises(FileNotFoundError, match="Custom segmentation weights not found"):
        segmentation.segment_objects(
            np.zeros((10, 10, 3), dtype=np.uint8),
            model_mode="custom",
        )


def test_track_objects_uses_persistent_ids_and_smooths_boxes(monkeypatch) -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    model = SimpleNamespace(names={0: "bottle"})
    boxes = iter(([2, 2, 12, 12], [4, 4, 14, 14]))

    def track(_frame, **kwargs):
        assert kwargs == {"persist": True, "conf": 0.25, "verbose": False}
        mask = np.zeros((1, 20, 20), dtype=np.float32)
        mask[0, 3:14, 3:14] = 1
        return [
            SimpleNamespace(
                masks=SimpleNamespace(data=mask),
                boxes=SimpleNamespace(
                    cls=np.array([0]),
                    conf=np.array([0.9]),
                    id=np.array([7]),
                    xyxy=np.asarray([next(boxes)], dtype=np.float32),
                ),
                names={0: "bottle"},
            )
        ]

    model.track = track
    monkeypatch.setattr(segmentation, "_load_model", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(segmentation, "_TRACK_STATE", {})

    first = segmentation.track_objects(image)
    second = segmentation.track_objects(image)

    assert first[0]["track_id"] == second[0]["track_id"] == 7
    assert second[0]["bbox"] == pytest.approx((2.9, 2.9, 12.9, 12.9))
    assert second[0]["mask"].shape == image.shape[:2]


def test_track_objects_derives_bbox_for_fastsam_masks(monkeypatch) -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[4:15, 6:18] = 255
    fastsam_instance = {
        "class_id": 0,
        "class_name": "object",
        "confidence": 0.9,
        "mask": mask,
        "polygon": np.array([[6, 4], [17, 4], [17, 14], [6, 14]]),
    }

    class EmptyModel:
        def track(self, *_args, **_kwargs):
            return []

    monkeypatch.setattr(segmentation, "_TRACK_STATE", {})
    monkeypatch.setattr(segmentation, "_load_model", lambda *_args, **_kwargs: EmptyModel())
    monkeypatch.setattr(
        segmentation,
        "_run_fastsam",
        lambda *_args, **_kwargs: [fastsam_instance.copy()],
    )

    detections = segmentation.track_objects(image)

    assert detections[0]["bbox"] == (6.0, 4.0, 17.0, 14.0)
    assert detections[0]["center"] == (11.5, 9.0)
    assert detections[0]["track_id"] > 0
