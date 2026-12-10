import numpy as np

from src import monocular_depth


def test_object_distance_uses_object_mask_not_background_depth() -> None:
    depth_map = np.full((12, 12), 4.0, dtype=np.float32)
    object_mask = np.zeros((12, 12), dtype=np.uint8)
    object_mask[3:9, 3:9] = 255
    depth_map[3:9, 3:9] = 0.72

    assert monocular_depth.object_distance_mm(depth_map, object_mask) == 720.0


def test_object_distance_returns_none_for_invalid_depths() -> None:
    depth_map = np.zeros((8, 8), dtype=np.float32)
    object_mask = np.ones((8, 8), dtype=np.uint8)

    assert monocular_depth.object_distance_mm(depth_map, object_mask) is None


def test_estimator_reuses_recent_depth_map(monkeypatch) -> None:
    calls = 0
    depth_map = np.ones((8, 8), dtype=np.float32)

    def fake_inference(frame: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return depth_map

    monkeypatch.setattr(monocular_depth, "estimate_metric_depth_map", fake_inference)
    estimator = monocular_depth.MetricDepthEstimator(cache_seconds=1.0)
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    first = estimator.get_depth_map(frame)
    second = estimator.get_depth_map(frame)

    assert first is depth_map
    assert second is depth_map
    assert calls == 1
