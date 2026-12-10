"""YOLO instance segmentation with lightweight OpenCV contour fallback."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import numpy as np

from config.settings import (
    CUSTOM_MODEL_PATH,
    DEFAULT_CONFIDENCE,
    FALLBACK_MODEL_NAME,
    MIN_CONTOUR_AREA,
    PROJECT_ROOT,
)

_INFERENCE_LOCK = Lock()
_FALLBACK_TRACKS: dict[int, tuple[int, int, int, int]] = {}
_NEXT_FALLBACK_TRACK_ID = 1_000_000
_CONSECUTIVE_YOLO_MISSES = 0
_CONTOUR_FALLBACK_AFTER = 3
_ACTIVE_MODEL_FILENAME: str | None = None
_ACTIVE_MODEL_PATH: str | None = None
_IGNORED_CLASSES = frozenset(
    {"person", "dining table", "chair", "couch", "bed", "tv"}
)
_MIN_MASK_AREA_FRACTION = 0.015
_NMS_IOU_THRESHOLD = 0.45


def _class_agnostic_nms(
    detections: list[dict[str, Any]],
    iou_threshold: float = _NMS_IOU_THRESHOLD,
) -> list[dict[str, Any]]:
    """Suppress overlapping duplicate boxes regardless of class label."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(
        detections,
        key=lambda item: float(item.get("confidence", 0.0)),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    kept_boxes: list[tuple[int, int, int, int]] = []
    for detection in ordered:
        box = _box_from_mask(detection["mask"])
        if any(_iou(box, prev_box) > iou_threshold for prev_box in kept_boxes):
            continue
        kept.append(detection)
        kept_boxes.append(box)
    return kept


def _model_display_path(model_path: str | Path) -> str:
    """Return a project-relative model path where possible."""
    path = Path(model_path)
    if path.is_absolute() and path.is_relative_to(PROJECT_ROOT):
        return str(path.relative_to(PROJECT_ROOT))
    return str(model_path)


def _set_active_model(model_path: str | Path) -> None:
    """Record the weights used for the most recent inference."""
    global _ACTIVE_MODEL_FILENAME, _ACTIVE_MODEL_PATH
    _ACTIVE_MODEL_FILENAME = Path(model_path).name
    _ACTIVE_MODEL_PATH = _model_display_path(model_path)


@lru_cache(maxsize=2)
def _load_model(model_choice: str = "pretrained") -> Any:
    """Load the explicitly selected segmentation checkpoint."""
    global _ACTIVE_MODEL_FILENAME, _ACTIVE_MODEL_PATH
    if model_choice not in {"pretrained", "custom"}:
        raise ValueError("model_choice must be either 'pretrained' or 'custom'.")
    if model_choice == "custom":
        if not CUSTOM_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Custom segmentation weights not found: {CUSTOM_MODEL_PATH}"
            )
        model_path: str | Path = CUSTOM_MODEL_PATH
    else:
        model_path = FALLBACK_MODEL_NAME
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "Ultralytics is required for segmentation; install requirements.txt."
        ) from error
    try:
        model = YOLO(str(model_path))
        _set_active_model(model_path)
        return model
    except Exception as error:
        raise RuntimeError(
            f"Unable to load segmentation model {model_path!s}."
        ) from error


def _load_fallback_model() -> Any:
    """Reuse the cached pretrained model for custom-model miss recovery."""
    return _load_model("pretrained")


def get_active_model_filename() -> str:
    """Return the filename of the selected runtime segmentation weights."""
    if _ACTIVE_MODEL_FILENAME is not None:
        return _ACTIVE_MODEL_FILENAME
    return Path(FALLBACK_MODEL_NAME).name


def get_active_model_path() -> str:
    """Return the exact project-relative path used for runtime weights."""
    if _ACTIVE_MODEL_PATH is not None:
        return _ACTIVE_MODEL_PATH
    return FALLBACK_MODEL_NAME


def _to_numpy(value: Any) -> np.ndarray:
    """Convert Ultralytics tensors and array-like values to NumPy."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _exclusion_mask(
    polygon: np.ndarray | None,
    shape: tuple[int, int],
) -> np.ndarray | None:
    """Rasterize an optional marker polygon at the frame's exact dimensions."""
    if polygon is None:
        return None
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(points) < 3 or not np.isfinite(points).all():
        return None
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
    return mask


def _mask_polygon(mask: np.ndarray) -> list[list[int]]:
    """Return the largest external contour as JSON-friendly coordinate pairs."""
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    return contour.reshape(-1, 2).astype(int).tolist()


def _yolo_instances(
    results: Any,
    image: np.ndarray,
    marker_mask: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Convert a YOLO result's masks, classes, confidence, and IDs."""
    if not results:
        return []
    result = results[0]
    masks = getattr(getattr(result, "masks", None), "data", None)
    boxes = getattr(result, "boxes", None)
    if masks is None or boxes is None:
        return []

    raw_masks = _to_numpy(masks)
    classes = _to_numpy(getattr(boxes, "cls", np.empty(0))).reshape(-1)
    confidences = _to_numpy(getattr(boxes, "conf", np.empty(0))).reshape(-1)
    ids_value = getattr(boxes, "id", None)
    track_ids = None if ids_value is None else _to_numpy(ids_value).reshape(-1)
    names = getattr(result, "names", {})
    height, width = image.shape[:2]
    min_mask_pixels = max(1, int(round(_MIN_MASK_AREA_FRACTION * height * width)))
    detections: list[dict[str, Any]] = []

    for index, raw_mask in enumerate(raw_masks):
        mask = np.asarray(raw_mask > 0.5, dtype=np.uint8) * 255
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        mask_pixels = cv2.countNonZero(mask)
        if mask_pixels == 0 or mask_pixels < min_mask_pixels:
            continue
        if marker_mask is not None and cv2.countNonZero(
            cv2.bitwise_and(mask, marker_mask)
        ):
            continue
        class_id = int(classes[index]) if index < len(classes) else 0
        if isinstance(names, dict):
            raw_class_name = names.get(class_id, str(class_id))
        elif isinstance(names, (list, tuple)) and class_id < len(names):
            raw_class_name = names[class_id]
        else:
            raw_class_name = class_id
        class_name = str(raw_class_name or "").strip() or "object"
        if class_name.lower() in _IGNORED_CLASSES:
            continue
        detection: dict[str, Any] = {
            "detection_source": "yolo",
            "class_id": class_id,
            "class_name": str(class_name),
            "confidence": (
                float(confidences[index]) if index < len(confidences) else 0.0
            ),
            "mask": mask,
            "polygon": _mask_polygon(mask),
        }
        if track_ids is not None and index < len(track_ids):
            track_id = float(track_ids[index])
            if np.isfinite(track_id):
                detection["track_id"] = int(track_id)
        detections.append(detection)
    return _class_agnostic_nms(detections)


def _contains_ignored_class(results: Any) -> bool:
    if not results:
        return False
    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return False
    classes = _to_numpy(getattr(boxes, "cls", np.empty(0))).reshape(-1)
    names = getattr(result, "names", {})
    for raw_class_id in classes:
        class_id = int(raw_class_id)
        name = names.get(class_id, "") if isinstance(names, dict) else (
            names[class_id] if isinstance(names, (list, tuple)) and class_id < len(names) else ""
        )
        if str(name).strip().lower() in _IGNORED_CLASSES:
            return True
    return False


def _contour_fallback(
    image: np.ndarray,
    marker_mask: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Find large foreground silhouettes using blurred Otsu thresholding."""
    height, width = image.shape[:2]
    if min(height, width) < 3:
        return []
    grayscale = (
        image
        if image.ndim == 2
        else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    )
    grayscale = cv2.GaussianBlur(grayscale, (5, 5), 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    candidates: list[tuple[float, np.ndarray]] = []
    minimum_area = 0.02 * height * width

    for threshold_type in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, threshold = cv2.threshold(
            grayscale,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU | threshold_type,
        )
        if marker_mask is not None:
            threshold[marker_mask > 0] = 0
        threshold = cv2.morphologyEx(
            threshold, cv2.MORPH_CLOSE, kernel, iterations=2
        )
        contours, _ = cv2.findContours(
            threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = float(cv2.contourArea(contour))
            x, y, box_width, box_height = cv2.boundingRect(contour)
            if area < minimum_area or area > height * width * 0.8:
                continue
            if x <= 1 or y <= 1 or x + box_width >= width - 1 or y + box_height >= height - 1:
                continue
            candidate_box = (x, y, box_width, box_height)
            if any(
                _iou(
                    candidate_box,
                    cv2.boundingRect(existing),
                )
                > 0.8
                for _, existing in candidates
            ):
                continue
            candidates.append((area, contour))

    detections: list[dict[str, Any]] = []
    for _, contour in sorted(candidates, key=lambda item: item[0], reverse=True):
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        if marker_mask is not None and cv2.countNonZero(
            cv2.bitwise_and(mask, marker_mask)
        ):
            continue
        detections.append(
            {
                "detection_source": "contour_fallback",
                "class_id": -1,
                "class_name": "object",
                "confidence": 0.25,
                "mask": mask,
                "polygon": contour.reshape(-1, 2).astype(int).tolist(),
            }
        )
    return detections


def _box_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return an axis-aligned box for fallback track association."""
    points = cv2.findNonZero(mask)
    if points is None:
        return (0, 0, 0, 0)
    return tuple(int(value) for value in cv2.boundingRect(points))


def _iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    """Compute intersection-over-union for two xywh boxes."""
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2 = min(first[0] + first[2], second[0] + second[2])
    y2 = min(first[1] + first[3], second[1] + second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return intersection / union if union > 0 else 0.0


def _assign_fallback_track_ids(
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Give contour-fallback objects stable IDs while their boxes overlap."""
    global _FALLBACK_TRACKS, _NEXT_FALLBACK_TRACK_ID
    previous = _FALLBACK_TRACKS
    current: dict[int, tuple[int, int, int, int]] = {}
    used_ids: set[int] = set()
    for detection in detections:
        box = _box_from_mask(detection["mask"])
        if "track_id" in detection:
            track_id = int(detection["track_id"])
        else:
            matches = [
                (candidate_id, _iou(box, old_box))
                for candidate_id, old_box in previous.items()
                if candidate_id not in used_ids
            ]
            track_id, overlap = max(
                matches,
                key=lambda item: item[1],
                default=(0, 0.0),
            )
            if overlap < 0.3:
                track_id = _NEXT_FALLBACK_TRACK_ID
                _NEXT_FALLBACK_TRACK_ID += 1
        used_ids.add(track_id)
        current[track_id] = box
        detection["track_id"] = track_id
    _FALLBACK_TRACKS = current
    return detections


def _run_segmentation(
    image: np.ndarray,
    conf_threshold: float,
    exclude_polygon: np.ndarray | None,
    *,
    track: bool,
    model_choice: str,
) -> list[dict[str, Any]]:
    """Run the selected model, then custom fallback and contours on misses."""
    global _CONSECUTIVE_YOLO_MISSES
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty grayscale or color image.")
    if not np.isfinite(conf_threshold) or not 0 <= conf_threshold <= 1:
        raise ValueError("conf_threshold must be between 0 and 1.")
    if model_choice not in {"pretrained", "custom"}:
        raise ValueError("model_choice must be either 'pretrained' or 'custom'.")
    marker_mask = _exclusion_mask(exclude_polygon, image.shape[:2])
    ignored_class_present = False
    with _INFERENCE_LOCK:
        model = _load_model(model_choice)
        custom_model_active = model_choice == "custom"
        primary_path = (
            CUSTOM_MODEL_PATH if custom_model_active else FALLBACK_MODEL_NAME
        )
        try:
            if track:
                predictions = model.track(
                    image,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=conf_threshold,
                    iou=_NMS_IOU_THRESHOLD,
                    agnostic_nms=True,
                    verbose=False,
                    retina_masks=True,
                )
            else:
                predictions = model.predict(
                    source=image,
                    conf=conf_threshold,
                    iou=_NMS_IOU_THRESHOLD,
                    agnostic_nms=True,
                    verbose=False,
                    retina_masks=True,
                )
            detections = _yolo_instances(predictions, image, marker_mask)
            ignored_class_present = _contains_ignored_class(predictions)
            detection_model_path: str | Path = primary_path
            if not detections and custom_model_active:
                fallback_model = _load_fallback_model()
                if track:
                    fallback_predictions = fallback_model.track(
                        image,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=conf_threshold,
                        iou=_NMS_IOU_THRESHOLD,
                        agnostic_nms=True,
                        verbose=False,
                        retina_masks=True,
                    )
                else:
                    fallback_predictions = fallback_model.predict(
                        source=image,
                        conf=conf_threshold,
                        iou=_NMS_IOU_THRESHOLD,
                        agnostic_nms=True,
                        verbose=False,
                        retina_masks=True,
                    )
                detections = _yolo_instances(
                    fallback_predictions,
                    image,
                    marker_mask,
                )
                ignored_class_present = ignored_class_present or _contains_ignored_class(fallback_predictions)
                detection_model_path = FALLBACK_MODEL_NAME

            if track:
                _CONSECUTIVE_YOLO_MISSES = (
                    0 if detections else _CONSECUTIVE_YOLO_MISSES + 1
                )
            if not detections and not ignored_class_present and (
                not track
                or _CONSECUTIVE_YOLO_MISSES >= _CONTOUR_FALLBACK_AFTER
            ):
                detections = _contour_fallback(image, marker_mask)
            _set_active_model(detection_model_path)
            for detection in detections:
                detection["model_path"] = _model_display_path(detection_model_path)
            if track:
                if detections:
                    detections = _assign_fallback_track_ids(detections)
        except Exception as error:
            raise RuntimeError("YOLO segmentation inference failed.") from error
    return detections


def segment_objects(
    image: np.ndarray,
    conf_threshold: float = DEFAULT_CONFIDENCE,
    exclude_polygon: np.ndarray | None = None,
    model_choice: str = "pretrained",
) -> list[dict[str, Any]]:
    """Segment objects with YOLO and a no-detection contour fallback."""
    return _run_segmentation(
        image,
        conf_threshold,
        exclude_polygon,
        track=False,
        model_choice=model_choice,
    )


def reset_tracker() -> None:
    """Clear fallback and Ultralytics tracker state for a fresh live session."""
    global _FALLBACK_TRACKS, _NEXT_FALLBACK_TRACK_ID, _CONSECUTIVE_YOLO_MISSES
    with _INFERENCE_LOCK:
        _FALLBACK_TRACKS.clear()
        _NEXT_FALLBACK_TRACK_ID = 1_000_000
        _CONSECUTIVE_YOLO_MISSES = 0
        for choice in ("pretrained", "custom"):
            try:
                model = _load_model(choice)
            except Exception:
                continue
            if hasattr(model, "predictor") and model.predictor is not None:
                model.predictor = None


def track_objects(
    frame: np.ndarray,
    conf_threshold: float = DEFAULT_CONFIDENCE,
    exclude_polygon: np.ndarray | None = None,
    model_choice: str = "pretrained",
) -> list[dict[str, Any]]:
    """Track YOLO instances persistently, falling back to OpenCV when empty."""
    return _run_segmentation(
        frame,
        conf_threshold,
        exclude_polygon,
        track=True,
        model_choice=model_choice,
    )
