"""Universal and custom YOLO/FastSAM instance segmentation.

Public API
----------
segment_objects            – Still-image segmentation (universal / custom mode).
track_objects              – Full-featured live tracking with optional ArUco
                             exclusion polygon and configurable model mode.
track_objects_realtime     – Thin convenience entry point for real-time loops;
                             calls track_objects() with sensible defaults.
"""

import logging
import threading
from functools import lru_cache
from typing import Any, Literal, TypedDict

import cv2
import numpy as np

from config.settings import (
    CUSTOM_MODEL_PATH,
    DEFAULT_CONFIDENCE,
    FALLBACK_MODEL_NAME,
)

logger = logging.getLogger(__name__)

UNIVERSAL_MODEL_NAMES = ("yolo26n-seg.pt", FALLBACK_MODEL_NAME)
FASTSAM_MODEL_NAME = "FastSAM-s.pt"

_KNOWN_OBJECT_CLASSES = frozenset(
    {
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "airplane",
        "bus",
        "train",
        "truck",
        "boat",
        "traffic light",
        "fire hydrant",
        "stop sign",
        "parking meter",
        "bench",
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
        "backpack",
        "umbrella",
        "handbag",
        "tie",
        "suitcase",
        "frisbee",
        "skis",
        "snowboard",
        "sports ball",
        "kite",
        "baseball bat",
        "baseball glove",
        "skateboard",
        "surfboard",
        "tennis racket",
        "bottle",
        "wine glass",
        "cup",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
        "chair",
        "couch",
        "potted plant",
        "bed",
        "dining table",
        "toilet",
        "tv",
        "laptop",
        "mouse",
        "remote",
        "keyboard",
        "cell phone",
        "microwave",
        "oven",
        "toaster",
        "sink",
        "refrigerator",
        "book",
        "clock",
        "vase",
        "scissors",
        "teddy bear",
        "hair drier",
        "toothbrush",
    }
)


class SegmentationInstance(TypedDict):
    """One detected object and its image-space segmentation."""

    class_id: int
    class_name: str
    confidence: float
    mask: np.ndarray
    polygon: np.ndarray


class TrackedSegmentationInstance(SegmentationInstance, total=False):
    """Segmentation instance annotated with live tracking geometry."""

    track_id: int
    bbox: tuple[float, float, float, float]
    center: tuple[float, float]


@lru_cache(maxsize=4)
def _load_model(model_source: str, model_type: str = "yolo") -> Any:
    """Load a model lazily and cache it by its weights and architecture."""
    from ultralytics import FastSAM, YOLO

    if model_type == "fastsam":
        return FastSAM(model_source)
    if model_type != "yolo":
        raise ValueError(f"Unsupported model type: {model_type}")
    return YOLO(model_source)


_TRACK_LOCK = threading.RLock()
_TRACK_STATE: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
_NEXT_TRACK_ID = 1
_TRACK_MASK_ALPHA = 0.55
_TRACK_MATCH_IOU = 0.2


def _as_numpy(value: Any) -> np.ndarray:
    """Convert NumPy or tensor-like Ultralytics output to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _polygon_from_mask(mask: np.ndarray) -> np.ndarray:
    """Return the largest external contour as an ``(n, 2)`` polygon."""
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return np.empty((0, 2), dtype=np.int32)
    return max(contours, key=cv2.contourArea).reshape(-1, 2)


def _exclusion_mask(
    polygon: np.ndarray | None,
    image_shape: tuple[int, int],
) -> np.ndarray | None:
    """Rasterize an exclusion polygon, validating its image-space points."""
    if polygon is None:
        return None
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim == 3 and points.shape[1:] == (1, 2):
        points = points.reshape(-1, 2)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or points.shape[0] < 3
        or not np.isfinite(points).all()
    ):
        raise ValueError("exclude_polygon must contain at least three finite (x, y) points.")

    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask


def _prediction_instances(
    predictions: Any,
    model: Any,
    image_shape: tuple[int, int],
    conf_threshold: float,
    exclusion: np.ndarray | None,
    require_known_class: bool = False,
) -> tuple[list[SegmentationInstance], bool]:
    """Normalize YOLO predictions and report any unknown foreground classes."""
    height, width = image_shape
    instances: list[SegmentationInstance] = []
    has_unknown_class = False
    for result in predictions or []:
        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        if masks is None or boxes is None:
            continue

        mask_data = _as_numpy(masks.data)
        if mask_data.ndim == 2:
            mask_data = mask_data[np.newaxis, ...]
        if mask_data.ndim != 3:
            raise ValueError("Segmentation masks must have shape (n, height, width).")

        class_ids = _as_numpy(boxes.cls).reshape(-1)
        confidences = _as_numpy(boxes.conf).reshape(-1)
        if len(mask_data) != len(class_ids) or len(mask_data) != len(confidences):
            raise ValueError("Segmentation masks and box metadata have inconsistent lengths.")

        names = getattr(result, "names", getattr(model, "names", {}))
        if names is None:
            names = {}
        for raw_mask, raw_class_id, raw_confidence in zip(
            mask_data, class_ids, confidences, strict=True
        ):
            confidence = float(raw_confidence)
            if confidence < conf_threshold:
                continue
            class_id = int(raw_class_id)
            if isinstance(names, dict):
                class_name = str(names.get(class_id, ""))
            elif 0 <= class_id < len(names):
                class_name = str(names[class_id])
            else:
                class_name = ""
            if not class_name:
                class_name = str(class_id)
            if require_known_class and class_name not in _KNOWN_OBJECT_CLASSES:
                has_unknown_class = True
                continue

            resized = cv2.resize(
                raw_mask.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            binary_mask = np.where(resized > 0.5, 255, 0).astype(np.uint8)
            if not np.any(binary_mask):
                continue
            if exclusion is not None and np.any(
                (binary_mask != 0) & (exclusion != 0)
            ):
                continue
            instances.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "mask": binary_mask,
                    "polygon": _polygon_from_mask(binary_mask),
                }
            )
    return instances, has_unknown_class


def _run_universal_yolo(
    image: np.ndarray,
    conf_threshold: float,
    exclusion: np.ndarray | None,
) -> tuple[list[SegmentationInstance], bool]:
    """Try the current universal model first, then the compatible YOLOv8 model."""
    errors: list[Exception] = []
    for model_name in UNIVERSAL_MODEL_NAMES:
        try:
            model = _load_model(model_name)
            predictions = model.predict(
                source=image,
                conf=conf_threshold,
                verbose=False,
            )
            return _prediction_instances(
                predictions,
                model,
                image.shape[:2],
                conf_threshold,
                exclusion,
                require_known_class=True,
            )
        except Exception as error:
            errors.append(error)
            logger.warning(
                "Universal segmentation model %s failed: %s",
                model_name,
                error,
            )
    raise RuntimeError("Unable to run either universal YOLO segmentation model.") from errors[-1]


def _run_fastsam(
    image: np.ndarray,
    conf_threshold: float,
    exclusion: np.ndarray | None,
) -> list[SegmentationInstance]:
    """Prompt FastSAM at the image center and keep a plausible object mask."""
    height, width = image.shape[:2]
    center_point = [width // 2, height // 2]
    model = _load_model(FASTSAM_MODEL_NAME, "fastsam")
    predictions = model.predict(
        source=image,
        points=[center_point],
        labels=[1],
        conf=conf_threshold,
        imgsz=1024,
        retina_masks=True,
        verbose=False,
    )
    if predictions is None:
        return []

    instances: list[SegmentationInstance] = []
    for result in predictions:
        masks = getattr(result, "masks", None)
        if masks is None:
            continue
        mask_data = _as_numpy(masks.data)
        if mask_data.ndim == 2:
            mask_data = mask_data[np.newaxis, ...]
        if mask_data.ndim != 3:
            raise ValueError("FastSAM masks must have shape (n, height, width).")

        boxes = getattr(result, "boxes", None)
        confidences = (
            _as_numpy(boxes.conf).reshape(-1)
            if boxes is not None and getattr(boxes, "conf", None) is not None
            else np.ones(len(mask_data), dtype=np.float32)
        )
        if len(confidences) != len(mask_data):
            confidences = np.ones(len(mask_data), dtype=np.float32)

        for raw_mask, raw_confidence in zip(mask_data, confidences, strict=True):
            resized = cv2.resize(
                raw_mask.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            binary_mask = np.where(resized > 0.5, 255, 0).astype(np.uint8)
            foreground = binary_mask > 0
            area_fraction = float(np.count_nonzero(foreground) / foreground.size)
            if area_fraction == 0 or area_fraction > 0.8:
                continue
            if not foreground[center_point[1], center_point[0]]:
                continue
            if exclusion is not None and np.any(foreground & (exclusion != 0)):
                continue
            instances.append(
                {
                    "class_id": 0,
                    "class_name": "object",
                    "confidence": float(raw_confidence),
                    "mask": binary_mask,
                    "polygon": _polygon_from_mask(binary_mask),
                }
            )

    if not instances:
        return []
    return [max(instances, key=lambda instance: np.count_nonzero(instance["mask"]))]


def segment_objects(
    image: np.ndarray,
    conf_threshold: float = DEFAULT_CONFIDENCE,
    exclude_polygon: np.ndarray | None = None,
    model_mode: Literal["universal", "custom"] = "universal",
) -> list[SegmentationInstance]:
    """Segment recognized or arbitrary objects using universal/custom models.

    Universal mode runs YOLO26n segmentation (with YOLOv8n fallback) first.
    If no known object is found, or YOLO reports an unlisted class, FastSAM
    receives a positive point prompt at ``[width // 2, height // 2]``. FastSAM
    masks intersecting the excluded marker or covering more than 80% of the
    frame are discarded.

    Custom mode uses the project's ``best.pt`` weights and never silently
    substitutes a different custom checkpoint. All returned detections share
    the same ``class_id``, ``class_name``, ``confidence``, ``mask``, and
    ``polygon`` structure.
    """
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty 2D or 3D array.")
    if not np.isfinite(conf_threshold) or not 0 <= conf_threshold <= 1:
        raise ValueError("conf_threshold must be between 0 and 1.")
    if model_mode not in {"universal", "custom"}:
        raise ValueError("model_mode must be either 'universal' or 'custom'.")

    height, width = image.shape[:2]
    exclusion = _exclusion_mask(exclude_polygon, (height, width))
    if model_mode == "custom":
        if not CUSTOM_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Custom segmentation weights not found: {CUSTOM_MODEL_PATH}"
            )
        model = _load_model(str(CUSTOM_MODEL_PATH))
        predictions = model.predict(
            source=image,
            conf=conf_threshold,
            verbose=False,
        )
        instances, _ = _prediction_instances(
            predictions,
            model,
            (height, width),
            conf_threshold,
            exclusion,
        )
        return instances

    yolo_instances, has_unknown_class = _run_universal_yolo(
        image,
        conf_threshold,
        exclusion,
    )
    if yolo_instances and not has_unknown_class:
        return yolo_instances
    return yolo_instances + _run_fastsam(image, conf_threshold, exclusion)


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate intersection-over-union for two xyxy boxes."""
    left = max(float(first[0]), float(second[0]))
    top = max(float(first[1]), float(second[1]))
    right = min(float(first[2]), float(second[2]))
    bottom = min(float(first[3]), float(second[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _tracked_yolo_instances(
    predictions: Any,
    model: Any,
    image_shape: tuple[int, int],
    conf_threshold: float,
    exclusion: np.ndarray | None,
    require_known_class: bool = True,
) -> tuple[list[TrackedSegmentationInstance], bool]:
    """Normalize YOLO tracking predictions without changing still-image output."""
    height, width = image_shape
    instances: list[TrackedSegmentationInstance] = []
    has_unknown_class = False

    for result in predictions or []:
        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        if masks is None or boxes is None:
            continue
        mask_data = _as_numpy(masks.data)
        if mask_data.ndim == 2:
            mask_data = mask_data[np.newaxis, ...]
        class_ids = _as_numpy(boxes.cls).reshape(-1)
        confidences = _as_numpy(boxes.conf).reshape(-1)
        raw_ids = getattr(boxes, "id", None)
        track_ids = (
            _as_numpy(raw_ids).reshape(-1)
            if raw_ids is not None
            else np.full(len(class_ids), np.nan)
        )
        raw_boxes = getattr(boxes, "xyxy", None)
        box_data = (
            _as_numpy(raw_boxes).reshape(-1, 4)
            if raw_boxes is not None
            else None
        )
        if not (len(mask_data) == len(class_ids) == len(confidences)):
            raise ValueError("Tracking masks and box metadata have inconsistent lengths.")

        names = getattr(result, "names", getattr(model, "names", {})) or {}
        for index, (raw_mask, raw_class_id, raw_confidence) in enumerate(
            zip(mask_data, class_ids, confidences, strict=True)
        ):
            confidence = float(raw_confidence)
            if confidence < conf_threshold:
                continue
            class_id = int(raw_class_id)
            if isinstance(names, dict):
                class_name = str(names.get(class_id, ""))
            elif 0 <= class_id < len(names):
                class_name = str(names[class_id])
            else:
                class_name = ""
            if not class_name:
                class_name = str(class_id)
            if require_known_class and class_name not in _KNOWN_OBJECT_CLASSES:
                has_unknown_class = True
                continue

            resized = cv2.resize(
                raw_mask.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            binary_mask = np.where(resized > 0.5, 255, 0).astype(np.uint8)
            if not np.any(binary_mask):
                continue
            if exclusion is not None and np.any(
                (binary_mask != 0) & (exclusion != 0)
            ):
                continue
            if box_data is not None and index < len(box_data):
                bbox_array = box_data[index].astype(np.float32)
            else:
                ys, xs = np.nonzero(binary_mask)
                bbox_array = np.array(
                    [xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32
                )
            raw_track_id = track_ids[index] if index < len(track_ids) else np.nan
            item: TrackedSegmentationInstance = {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "mask": binary_mask,
                "polygon": _polygon_from_mask(binary_mask),
                "bbox": tuple(float(value) for value in bbox_array),
            }
            if np.isfinite(raw_track_id):
                item["track_id"] = int(raw_track_id)
            instances.append(item)
    return instances, has_unknown_class


def _stabilize_tracks(
    instances: list[TrackedSegmentationInstance],
) -> list[TrackedSegmentationInstance]:
    """Assign missing IDs and smooth tracked boxes and masks over time."""
    global _NEXT_TRACK_ID
    updated_state: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    with _TRACK_LOCK:
        matched_ids: set[int] = set()
        for instance in instances:
            raw_box = instance.get("bbox")
            if raw_box is None:
                ys, xs = np.nonzero(instance["mask"])
                if xs.size == 0:
                    continue
                raw_box = (xs.min(), ys.min(), xs.max(), ys.max())
                instance["bbox"] = tuple(float(value) for value in raw_box)
            current_box = np.asarray(raw_box, dtype=np.float32)
            track_id = instance.get("track_id")
            if track_id is None:
                best_id = None
                best_iou = _TRACK_MATCH_IOU
                for candidate_id, (previous_box, _, missed_frames) in _TRACK_STATE.items():
                    if missed_frames > 3 or candidate_id in matched_ids:
                        continue
                    score = _box_iou(current_box, previous_box)
                    if score > best_iou:
                        best_id, best_iou = candidate_id, score
                if best_id is None:
                    track_id = _NEXT_TRACK_ID
                    _NEXT_TRACK_ID += 1
                else:
                    track_id = best_id
                instance["track_id"] = track_id

            previous = _TRACK_STATE.get(track_id)
            if (
                previous is not None
                and previous[2] <= 3
                and previous[1].shape == instance["mask"].shape
            ):
                previous_box, previous_mask, _ = previous
                current_box = (
                    0.55 * previous_box + 0.45 * current_box
                ).astype(np.float32)
                mask_probability = (
                    _TRACK_MASK_ALPHA * (previous_mask.astype(np.float32) / 255.0)
                    + (1.0 - _TRACK_MASK_ALPHA)
                    * (instance["mask"].astype(np.float32) / 255.0)
                )
                smoothed_mask = np.where(mask_probability >= 0.5, 255, 0).astype(
                    np.uint8
                )
                if np.any(smoothed_mask):
                    instance["mask"] = smoothed_mask
                    instance["polygon"] = _polygon_from_mask(smoothed_mask)

            bbox = tuple(float(value) for value in current_box)
            instance["bbox"] = bbox
            instance["center"] = (
                (bbox[0] + bbox[2]) / 2.0,
                (bbox[1] + bbox[3]) / 2.0,
            )
            updated_state[track_id] = (current_box, instance["mask"].copy(), 0)
            matched_ids.add(track_id)
        for track_id, (previous_box, previous_mask, missed_frames) in _TRACK_STATE.items():
            if track_id not in matched_ids and missed_frames < 3:
                updated_state[track_id] = (
                    previous_box,
                    previous_mask,
                    missed_frames + 1,
                )
        _TRACK_STATE.clear()
        _TRACK_STATE.update(updated_state)
    return instances


def track_objects(
    frame: np.ndarray,
    conf_threshold: float = DEFAULT_CONFIDENCE,
    exclude_polygon: np.ndarray | None = None,
    model_mode: Literal["universal", "custom"] = "universal",
) -> list[TrackedSegmentationInstance]:
    """Track segmented objects between live frames, with arbitrary-object fallback.

    Universal YOLO uses Ultralytics' persistent tracker. When it cannot identify
    a common object, FastSAM supplies a center-prompted mask and an IoU tracker
    preserves that object's ID. Returned boxes and masks are smoothed against
    the previous frame to reduce overlay jitter.
    """
    if frame.ndim not in (2, 3) or frame.size == 0:
        raise ValueError("frame must be a non-empty 2D or 3D array.")
    if not np.isfinite(conf_threshold) or not 0 <= conf_threshold <= 1:
        raise ValueError("conf_threshold must be between 0 and 1.")
    if model_mode not in {"universal", "custom"}:
        raise ValueError("model_mode must be either 'universal' or 'custom'.")

    height, width = frame.shape[:2]
    exclusion = _exclusion_mask(exclude_polygon, (height, width))
    yolo_instances: list[TrackedSegmentationInstance] = []
    has_unknown_class = False
    model_errors: list[Exception] = []

    model_sources = (
        (str(CUSTOM_MODEL_PATH),)
        if model_mode == "custom"
        else UNIVERSAL_MODEL_NAMES
    )
    if model_mode == "custom" and not CUSTOM_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Custom segmentation weights not found: {CUSTOM_MODEL_PATH}"
        )

    with _TRACK_LOCK:
        for model_name in model_sources:
            try:
                model = _load_model(model_name)
                predictions = model.track(
                    frame,
                    persist=True,
                    conf=conf_threshold,
                    verbose=False,
                )
                yolo_instances, has_unknown_class = _tracked_yolo_instances(
                    predictions,
                    model,
                    (height, width),
                    conf_threshold,
                    exclusion,
                    require_known_class=model_mode == "universal",
                )
                break
            except Exception as error:
                model_errors.append(error)
                logger.warning("Live YOLO tracking with %s failed: %s", model_name, error)

    if model_mode == "universal" and (not yolo_instances or has_unknown_class):
        try:
            fallback = _run_fastsam(frame, conf_threshold, exclusion)
        except Exception as error:
            if model_errors and not yolo_instances:
                raise RuntimeError(
                    "Universal YOLO tracking and FastSAM fallback both failed."
                ) from error
            raise
        yolo_instances.extend(fallback)

    if not yolo_instances and model_errors:
        raise RuntimeError("Unable to run a live segmentation model.") from model_errors[-1]
    return _stabilize_tracks(yolo_instances)


def track_objects_realtime(
    frame: np.ndarray,
    conf_threshold: float = 0.25,
) -> list[TrackedSegmentationInstance]:
    """Convenience entry point for real-time tracking loops.

    This is a thin, clearly documented alias for :func:`track_objects` with
    defaults tuned for frame-by-frame live inference:

    - **Persistent IDs**: delegates to ``model.track(persist=True)`` so each
      detected object retains a stable ``track_id`` across consecutive frames.
    - **FastSAM fallback**: when no COCO-class object is detected by the
      universal YOLO model, FastSAM is queried with a positive point prompt at
      the frame centre.  Masks covering more than 80 % of the frame area are
      automatically excluded.
    - **ArUco exclusion**: this entry point passes ``exclude_polygon=None``.
      To exclude an ArUco marker region from segmentation, call
      :func:`track_objects` directly and supply the polygon via its
      ``exclude_polygon`` argument.
    - **Model mode**: always uses ``model_mode="universal"`` (YOLO26n-seg with
      YOLOv8n fallback).

    Parameters
    ----------
    frame:
        A non-empty 3-channel BGR image as a NumPy array, as returned by
        ``cv2.VideoCapture.read()``.
    conf_threshold:
        Minimum detection confidence in ``[0, 1]``.  Defaults to ``0.25``.

    Returns
    -------
    list[TrackedSegmentationInstance]
        Detected and tracked instances, each carrying ``class_id``,
        ``class_name``, ``confidence``, ``mask``, ``polygon``, ``bbox``,
        ``center``, and (when available) ``track_id``.

    Raises
    ------
    ValueError
        If *frame* is empty or not a 3-channel BGR array.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError(
            "frame must be a non-empty 3-channel BGR array "
            f"(got shape {getattr(frame, 'shape', None)!r})."
        )
    return track_objects(
        frame,
        conf_threshold=conf_threshold,
        exclude_polygon=None,
        model_mode="universal",
    )
