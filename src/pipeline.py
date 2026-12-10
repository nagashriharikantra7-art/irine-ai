"""Reusable 2D image measurement and live-frame processing services."""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.calibration_config import (
    ARUCO_DICT_NAME,
    DEFAULT_MARKER_SIZE_MM,
)
from config.settings import (
    CUSTOM_MODEL_PATH,
    DEFAULT_CONFIDENCE,
    FALLBACK_MODEL_NAME,
    MIN_CONTOUR_AREA,
    PROJECT_ROOT,
)
from dashboard.visualizations import draw_measurement_overlay
from src.calibration import get_pixels_per_metric
from src.contour_extraction import extract_primary_contour
from src.dimension_estimation import compute_accuracy_margin_mm, estimate_dimensions
from src.geometry import fit_oriented_bounding_box
from src.monocular_depth import (
    DEPTH_MODEL_LABEL,
    MetricDepthEstimator,
    object_distance_mm,
)
from src.preprocessing import denoise_image, load_image, preprocess_frame
from src.deformation import DeformationAnalyzer
from src.packaging import recommend_packaging
from src.segmentation import (
    get_active_model_path,
    reset_tracker,
    segment_objects,
    track_objects,
)
from src.tolerance_check import evaluate_tolerance

SAMPLE_PIXELS_PER_MM = 4.0
SAMPLE_LENGTH_MM = 100.0
SAMPLE_WIDTH_MM = 50.0
_LIVE_DIMENSION_CACHE: dict[tuple[int, str], tuple[float, float]] = {}
_LIVE_GEOMETRY_CACHE: dict[
    tuple[int, str],
    tuple[np.ndarray, np.ndarray],
] = {}
_LIVE_OUTLIER_CACHE: dict[tuple[int, str], tuple[float, float]] = {}
_LIVE_CONFIRMED_JUMPS: dict[tuple[int, str], tuple[float, float]] = {}
_LIVE_TRACK_STATE: dict[tuple[int, str], dict[str, Any]] = {}
_LIVE_FRAME_INDEX = 0
_LIVE_DIMENSION_LOCK = threading.Lock()
_EMA_ALPHA = 0.25
_OUTLIER_THRESHOLD = 0.25
_OUTLIER_CONSISTENCY = 0.1
_LIVE_CACHE_LIMIT = 512
_TRACK_TTL_FRAMES = 15
_REASSOC_MAX_AGE_FRAMES = 5
_REASSOC_MAX_DIST_PX = 45.0
_REASSOC_MAX_AREA_DIFF = 0.25
_VELOCITY_MAX_PX_PER_FRAME = 20.0
_AREA_JUMP_THRESHOLD = 0.25
_SETTLE_FRAMES_REQUIRED = 2
_NON_MEASURABLE_CLASSES = frozenset({"person", "dining table", "chair", "couch", "bed", "tv"})


def _filter_background_classes(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Guard the measurement layer from people or furniture labels."""
    return [item for item in detections if str(item.get("class_name", "")).strip().lower() not in _NON_MEASURABLE_CLASSES]


def reset_live_tracker_state() -> None:
    """Reset all per-track live smoothing caches and underlying tracker state."""
    global _LIVE_FRAME_INDEX
    with _LIVE_DIMENSION_LOCK:
        _LIVE_DIMENSION_CACHE.clear()
        _LIVE_GEOMETRY_CACHE.clear()
        _LIVE_OUTLIER_CACHE.clear()
        _LIVE_CONFIRMED_JUMPS.clear()
        _LIVE_TRACK_STATE.clear()
        _LIVE_FRAME_INDEX = 0
    reset_tracker()


def _encode_png(image: np.ndarray, *, image_is_rgb: bool = False) -> str:
    """Encode an image as a base64 PNG string."""
    bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image_is_rgb else image
    success, encoded = cv2.imencode(".png", bgr_image)
    if not success:
        raise RuntimeError("Unable to encode measurement image as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def generate_sample_test_image(
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
) -> tuple[bytes, np.ndarray]:
    """Generate an ArUco marker beside a rotated 100 by 50 mm rectangle."""
    if marker_size_mm <= 0 or not np.isfinite(marker_size_mm):
        raise ValueError("marker_size_mm must be a finite positive value.")
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "The sample requires OpenCV ArUco support; install opencv-contrib-python."
        )
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, ARUCO_DICT_NAME))
    marker_size_px = int(marker_size_mm * SAMPLE_PIXELS_PER_MM)
    if hasattr(aruco, "generateImageMarker"):
        marker = aruco.generateImageMarker(dictionary, 0, marker_size_px)
    else:
        marker = np.zeros((marker_size_px, marker_size_px), dtype=np.uint8)
        aruco.drawMarker(dictionary, 0, marker_size_px, marker, 1)

    image = np.full((720, 1100, 3), 245, dtype=np.uint8)
    marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    image[45 : 45 + marker_size_px, 45 : 45 + marker_size_px] = marker_bgr

    rectangle = (
        (735.0, 390.0),
        (
            SAMPLE_LENGTH_MM * SAMPLE_PIXELS_PER_MM,
            SAMPLE_WIDTH_MM * SAMPLE_PIXELS_PER_MM,
        ),
        27.0,
    )
    corners = np.rint(cv2.boxPoints(rectangle)).astype(np.int32)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [corners], 255)
    cv2.fillPoly(image, [corners], (45, 105, 220))
    return _encode_source_png(image), mask


def _encode_source_png(image: np.ndarray) -> bytes:
    """Encode a BGR source image for service/API handoff."""
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise RuntimeError("Unable to encode generated sample image.")
    return encoded.tobytes()


def _validate_config(
    *,
    calibration_mode: str,
    unit: str,
    nominal: dict[str, float],
    calibration_multiplier: float = 1.0,
    object_height_mm: float = 0.0,
    camera_distance_mm: float = 400.0,
    model_choice: str = "pretrained",
) -> None:
    """Validate shared settings for both image and live-frame measurement."""
    if calibration_mode not in {"aruco", "manual", "auto"}:
        raise ValueError("calibration_mode must be 'aruco', 'manual', or 'auto'.")
    if model_choice not in {"pretrained", "custom"}:
        raise ValueError("model_choice must be either 'pretrained' or 'custom'.")
    if unit not in {"mm", "cm"}:
        raise ValueError("unit must be either 'mm' or 'cm'.")
    if (
        not np.isfinite([calibration_multiplier, object_height_mm, camera_distance_mm]).all()
        or calibration_multiplier <= 0
        or object_height_mm < 0
        or camera_distance_mm <= 0
    ):
        raise ValueError(
            "calibration_multiplier and camera_distance_mm must be positive; "
            "object_height_mm must be non-negative."
        )
    if not nominal or set(nominal) - {"length", "width"}:
        raise ValueError("nominal must provide one or both of length and width.")


def _tolerance_result(
    measurement: dict[str, float | str],
    nominal: dict[str, float],
    tolerances: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate only the dimensions configured for the inspection."""
    values = {
        dimension: float(measurement[dimension])
        for dimension in nominal
    }
    return evaluate_tolerance(values, nominal, tolerances)


def _debug_status_line(
    model_filename: str,
    detection_source: str,
    calibration_source: str,
    unit: str,
    *,
    ppm: float | None = None,
    camera_distance_mm: float = 400.0,
    latency_ms: float | None = None,
) -> str:
    """Build the single compact Irine AI on-frame status line."""
    if calibration_source.startswith("aruco"):
        calibration_label = "ArUco"
    elif calibration_source == "manual":
        calibration_label = "Manual"
    elif calibration_source == "focal_estimated":
        calibration_label = f"Estimated ({int(round(camera_distance_mm))} mm dist)"
    else:
        calibration_label = "Needed (ArUco / Manual)"
    ppm_text = f" ({ppm:.1f} px/mm)" if ppm is not None else ""
    latency_text = f" · {latency_ms:.0f} ms" if latency_ms is not None else ""
    return (
        f"Irine AI · {model_filename} · Calib: {calibration_label}{ppm_text}"
        f" · Unit: {unit}{latency_text}"
    )


def _run_measurement_pipeline(
    image_bytes: bytes,
    calibration_mode: str,
    manual_ppm: float,
    marker_size_mm: float,
    unit: str,
    conf_threshold: float,
    denoise_method: str,
    nominal: dict[str, float],
    tolerances: dict[str, Any],
    calibration_multiplier: float,
    object_height_mm: float,
    camera_distance_mm: float,
    *,
    sample_mask: np.ndarray | None = None,
    model_choice: str = "pretrained",
    background_filter_mode: str = "off",
    include_previews: bool = False,
    packaging_clearance_mm: float = 10.0,
) -> dict[str, Any]:
    """Run preprocessing, 2D calibration, segmentation, and tolerance checks."""
    _validate_config(
        calibration_mode=calibration_mode,
        unit=unit,
        nominal=nominal,
        calibration_multiplier=calibration_multiplier,
        object_height_mm=object_height_mm,
        camera_distance_mm=camera_distance_mm,
        model_choice=model_choice,
    )
    if not image_bytes:
        raise ValueError("image_bytes must not be empty.")

    started_at = time.perf_counter()
    original_image = load_image(image_bytes)
    image = (
        original_image
        if denoise_method == "none"
        else denoise_image(original_image, method=denoise_method)
    )
    prepared_image = preprocess_frame(
        image, mode=background_filter_mode, include_previews=include_previews,
        denoise_method="none",
    )
    calibration = get_pixels_per_metric(
        image,
        mode=calibration_mode,
        manual_ppm=(
            SAMPLE_PIXELS_PER_MM
            if sample_mask is not None and calibration_mode == "aruco"
            else manual_ppm
        ),
        marker_size_mm=marker_size_mm,
        use_scale_cache=False,
        allow_focal_fallback=True,
        camera_distance_mm=camera_distance_mm,
    )
    marker_corners = calibration["marker_corners"]
    if sample_mask is None:
        detections = segment_objects(
            prepared_image["image"],
            conf_threshold=conf_threshold,
            exclude_polygon=marker_corners,
            model_choice=model_choice,
        )
    else:
        if sample_mask.shape != image.shape[:2]:
            raise ValueError("sample_mask must match the input image dimensions.")
        detections = [
            {
                "detection_source": "synthetic",
                "class_id": 0,
                "class_name": "Synthetic test object",
                "confidence": 1.0,
                "mask": sample_mask,
                "polygon": [],
            }
        ]
    detections = _filter_background_classes(detections)

    prepared_detections: list[dict[str, Any]] = []
    for detection in detections:
        contour = extract_primary_contour(
            detection["mask"],
            min_area=MIN_CONTOUR_AREA,
        )
        if contour is None:
            continue
        prepared_detections.append(
            {
                "detection": detection,
                "contour": contour,
                "pixel_geometry": fit_oriented_bounding_box(contour),
            }
        )

    measurement_ppm = calibration["ppm"]
    measurement_homography = calibration.get("homography")
    measurement_source = str(calibration["source"])

    objects: list[dict[str, Any]] = []
    overlay_objects: list[dict[str, Any]] = []
    raw_pixel_dimensions: dict[str, float] | None = None
    for entry in prepared_detections:
        detection = entry["detection"]
        contour = entry["contour"]
        geometry = (
            fit_oriented_bounding_box(contour, homography=measurement_homography)
            if measurement_homography is not None
            else entry["pixel_geometry"]
        )
        if raw_pixel_dimensions is None:
            raw_pixel_dimensions = {
                "length_px": float(geometry["length_px"]),
                "width_px": float(geometry["width_px"]),
            }
        if measurement_ppm is None:
            overlay_objects.append(
                {
                    **detection,
                    "contour": contour,
                    "pixel_dimensions": {
                        "length_px": float(geometry["length_px"]),
                        "width_px": float(geometry["width_px"]),
                    },
                    "status": "UNCALIBRATED",
                }
            )
            continue
        measurement = estimate_dimensions(
            geometry["length_px"],
            geometry["width_px"],
            float(measurement_ppm),
            unit=unit,
            calibration_multiplier=calibration_multiplier,
            object_height_mm=object_height_mm,
            camera_distance_mm=camera_distance_mm,
            length_mm=geometry.get("length_mm"),
            width_mm=geometry.get("width_mm"),
            prefer_rectified_dimensions=False,
            calibration_source=measurement_source,
        )
        tolerance = _tolerance_result(measurement, nominal, tolerances)
        item: dict[str, Any] = {
            "class_id": int(detection["class_id"]),
            "class_name": str(detection["class_name"]),
            "confidence": float(detection["confidence"]),
            "detection_source": str(detection["detection_source"]),
            "pixel_dimensions": {
                "length_px": float(geometry["length_px"]),
                "width_px": float(geometry["width_px"]),
            },
            "dimensions": {
                "length": measurement["length"],
                "width": measurement["width"],
                "unit": unit,
            },
            "accuracy_margin_mm": float(measurement["accuracy_margin_mm"]),
            "center": [float(value) for value in geometry["center"]],
            "box_points": [
                [float(value) for value in point] for point in geometry["box_points"]
            ],
            "polygon": np.asarray(detection["polygon"], dtype=float)
            .reshape(-1, 2)
            .tolist(),
            "tolerance": tolerance,
            "status": tolerance["overall_status"],
            "packaging": recommend_packaging(
                str(detection["class_name"]), contour, measurement["length"],
                measurement["width"], unit, packaging_clearance_mm,
            ),
        }
        if "track_id" in detection:
            item["track_id"] = int(detection["track_id"])
        objects.append(item)
        overlay_objects.append(
            {
                **item,
                "mask": detection["mask"],
                "contour": contour,
                "measurement": measurement,
                "tolerance_result": tolerance,
            }
        )

    model_path = (
        str(detections[0].get("model_path"))
        if detections and detections[0].get("model_path")
        else (
            str(CUSTOM_MODEL_PATH.relative_to(PROJECT_ROOT))
            if model_choice == "custom"
            else FALLBACK_MODEL_NAME
        )
    )
    model_filename = Path(model_path).name
    detection_source = _aggregate_detection_source(detections)
    latency_ms = (time.perf_counter() - started_at) * 1000.0
    annotated_rgb = draw_measurement_overlay(
        image,
        overlay_objects,
        marker_corners=marker_corners,
        calibration_locked=measurement_ppm is not None,
        pixels_per_mm=None,
        debug_status=_debug_status_line(
            model_filename,
            detection_source,
            measurement_source,
            unit,
            ppm=float(measurement_ppm) if measurement_ppm is not None else None,
            camera_distance_mm=camera_distance_mm,
            latency_ms=latency_ms,
        ),
        uncalibrated=measurement_ppm is None,
    )
    overall_status = (
        "PASS"
        if objects and all(item["status"] == "PASS" for item in objects)
        else "FAIL"
    )
    response = {
        "objects": objects,
        "model_filename": model_filename,
        "model_path": model_path,
        "detection_source": detection_source,
        "overall_status": overall_status,
        "raw_pixel_dimensions": raw_pixel_dimensions,
        "calibration": {
            "ppm": (
                float(measurement_ppm)
                if measurement_ppm is not None
                else None
            ),
            "source": measurement_source,
            "marker_corners": (
                np.asarray(marker_corners, dtype=float).reshape(-1, 2).tolist()
                if marker_corners is not None
                else None
            ),
            "homography": (
                np.asarray(measurement_homography, dtype=float).tolist()
                if measurement_homography is not None
                else None
            ),
        },
        "latency_ms": float(latency_ms),
        "original_image_base64": _encode_png(original_image),
        "annotated_image_base64": _encode_png(annotated_rgb, image_is_rgb=True),
    }
    if include_previews:
        response["background_filtered_base64"] = _encode_png(prepared_image["background_filtered"])
        response["noise_reduced_base64"] = _encode_png(prepared_image["noise_reduced"])
    return response


def run_measurement_pipeline(
    image_bytes: bytes,
    calibration_mode: str,
    manual_ppm: float,
    marker_size_mm: float,
    unit: str,
    conf_threshold: float,
    denoise_method: str,
    nominal: dict[str, float],
    tolerances: dict[str, Any],
    calibration_multiplier: float = 1.0,
    object_height_mm: float = 0.0,
    camera_distance_mm: float = 400.0,
    model_choice: str = "pretrained",
    background_filter_mode: str = "off",
    include_previews: bool = False,
    packaging_clearance_mm: float = 10.0,
) -> dict[str, Any]:
    """Run the reusable 2D measurement service for an uploaded image."""
    return _run_measurement_pipeline(
        image_bytes,
        calibration_mode,
        manual_ppm,
        marker_size_mm,
        unit,
        conf_threshold,
        denoise_method,
        nominal,
        tolerances,
        calibration_multiplier,
        object_height_mm,
        camera_distance_mm,
        model_choice=model_choice,
        background_filter_mode=background_filter_mode,
        include_previews=include_previews,
        packaging_clearance_mm=packaging_clearance_mm,
    )


def _smooth_dimensions(
    track_id: int,
    unit: str,
    length: float,
    width: float,
) -> tuple[float, float]:
    """Smooth measurements and reject unconfirmed single-frame size spikes."""
    key = (track_id, unit)
    with _LIVE_DIMENSION_LOCK:
        previous = _LIVE_DIMENSION_CACHE.get(key)
        if previous is None:
            current = (length, width)
            _LIVE_OUTLIER_CACHE.pop(key, None)
            _LIVE_CONFIRMED_JUMPS.pop(key, None)
        else:
            candidate = (length, width)
            confirmed_jump = _LIVE_CONFIRMED_JUMPS.get(key)
            if confirmed_jump is not None and _dimensions_are_consistent(
                candidate,
                confirmed_jump,
                _OUTLIER_CONSISTENCY,
            ):
                _LIVE_OUTLIER_CACHE.pop(key, None)
            else:
                _LIVE_CONFIRMED_JUMPS.pop(key, None)
                is_outlier = any(
                    abs(value - baseline)
                    > _OUTLIER_THRESHOLD * max(abs(baseline), np.finfo(float).eps)
                    for value, baseline in zip(candidate, previous, strict=True)
                )
                if is_outlier:
                    pending = _LIVE_OUTLIER_CACHE.get(key)
                    if pending is None or not _dimensions_are_consistent(
                        candidate,
                        pending,
                        _OUTLIER_CONSISTENCY,
                    ):
                        _LIVE_OUTLIER_CACHE[key] = candidate
                        while len(_LIVE_OUTLIER_CACHE) > _LIVE_CACHE_LIMIT:
                            _LIVE_OUTLIER_CACHE.pop(
                                next(iter(_LIVE_OUTLIER_CACHE))
                            )
                        return previous
                    _LIVE_OUTLIER_CACHE.pop(key, None)
                    _LIVE_CONFIRMED_JUMPS[key] = candidate
                else:
                    _LIVE_OUTLIER_CACHE.pop(key, None)
            current = (
                _EMA_ALPHA * length + (1.0 - _EMA_ALPHA) * previous[0],
                _EMA_ALPHA * width + (1.0 - _EMA_ALPHA) * previous[1],
            )
        _LIVE_DIMENSION_CACHE.pop(key, None)
        _LIVE_DIMENSION_CACHE[key] = current
        for cache in (
            _LIVE_DIMENSION_CACHE,
            _LIVE_OUTLIER_CACHE,
            _LIVE_CONFIRMED_JUMPS,
        ):
            while len(cache) > _LIVE_CACHE_LIMIT:
                cache.pop(next(iter(cache)))
    return current


def _dimensions_are_consistent(
    first: tuple[float, float],
    second: tuple[float, float],
    tolerance: float,
) -> bool:
    """Return whether consecutive dimension pairs agree within a relative bound."""
    return all(
        abs(value - reference)
        <= tolerance * max(abs(reference), np.finfo(float).eps)
        for value, reference in zip(first, second, strict=True)
    )


def _align_box_points(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Choose the cyclic corner order that best matches the previous frame."""
    candidates = [
        np.roll(points, shift, axis=0)
        for shift in range(len(points))
    ]
    reversed_points = points[::-1]
    candidates.extend(
        np.roll(reversed_points, shift, axis=0)
        for shift in range(len(points))
    )
    return min(
        candidates,
        key=lambda candidate: float(np.sum((candidate - reference) ** 2)),
    )


def _smooth_live_geometry(
    track_id: int,
    unit: str,
    bbox: list[float],
    box_points: list[list[float]],
) -> tuple[list[float], list[list[float]], list[float]]:
    """Apply per-track EMA to the box, then keep it enclosing the smoothed corners."""
    key = (track_id, unit)
    current_bbox = np.asarray(bbox, dtype=np.float32)
    current_points = np.asarray(box_points, dtype=np.float32)
    with _LIVE_DIMENSION_LOCK:
        previous = _LIVE_GEOMETRY_CACHE.get(key)
        if previous is None:
            smoothed_bbox = current_bbox
            smoothed_points = current_points
        else:
            previous_bbox, previous_points = previous
            aligned_points = _align_box_points(current_points, previous_points)
            smoothed_bbox = (
                _EMA_ALPHA * current_bbox + (1.0 - _EMA_ALPHA) * previous_bbox
            )
            smoothed_points = (
                _EMA_ALPHA * aligned_points
                + (1.0 - _EMA_ALPHA) * previous_points
            )
        smoothed_bbox = smoothed_bbox.copy()
        smoothed_bbox[0] = min(smoothed_bbox[0], float(smoothed_points[:, 0].min()))
        smoothed_bbox[1] = min(smoothed_bbox[1], float(smoothed_points[:, 1].min()))
        smoothed_bbox[2] = max(smoothed_bbox[2], float(smoothed_points[:, 0].max()))
        smoothed_bbox[3] = max(smoothed_bbox[3], float(smoothed_points[:, 1].max()))
        _LIVE_GEOMETRY_CACHE[key] = (
            smoothed_bbox.copy(),
            smoothed_points.copy(),
        )
        while len(_LIVE_GEOMETRY_CACHE) > _LIVE_CACHE_LIMIT:
            _LIVE_GEOMETRY_CACHE.pop(next(iter(_LIVE_GEOMETRY_CACHE)))
    center = smoothed_points.mean(axis=0)
    return (
        smoothed_bbox.astype(float).tolist(),
        smoothed_points.astype(float).tolist(),
        center.astype(float).tolist(),
    )


def _prune_expired_tracks(frame_idx: int) -> None:
    """Remove track state entries not seen for more than _TRACK_TTL_FRAMES."""
    with _LIVE_DIMENSION_LOCK:
        expired = [
            key
            for key, state in _LIVE_TRACK_STATE.items()
            if frame_idx - int(state.get("last_seen", 0)) > _TRACK_TTL_FRAMES
        ]
        for key in expired:
            _LIVE_TRACK_STATE.pop(key, None)
            _LIVE_DIMENSION_CACHE.pop(key, None)
            _LIVE_GEOMETRY_CACHE.pop(key, None)
            _LIVE_OUTLIER_CACHE.pop(key, None)
            _LIVE_CONFIRMED_JUMPS.pop(key, None)


def _reassociate_track_if_needed(
    track_id: int,
    unit: str,
    center: tuple[float, float],
    area: float,
    frame_idx: int,
) -> None:
    """Inherit smoothed dimensions from a recently vanished nearby track."""
    key = (track_id, unit)
    with _LIVE_DIMENSION_LOCK:
        if key in _LIVE_DIMENSION_CACHE or key in _LIVE_TRACK_STATE:
            return
        best_key: tuple[int, str] | None = None
        best_dist = float("inf")
        for old_key, state in _LIVE_TRACK_STATE.items():
            if old_key[1] != unit:
                continue
            age = frame_idx - int(state.get("last_seen", 0))
            if not (0 < age <= _REASSOC_MAX_AGE_FRAMES):
                continue
            old_cx, old_cy = state["center"]
            dist = float(np.hypot(center[0] - old_cx, center[1] - old_cy))
            if dist > _REASSOC_MAX_DIST_PX:
                continue
            old_area = float(state["area"])
            area_diff = abs(area - old_area) / max(old_area, 1e-6)
            if area_diff > _REASSOC_MAX_AREA_DIFF:
                continue
            if dist < best_dist:
                best_dist = dist
                best_key = old_key
        if best_key is not None:
            old_dims = _LIVE_DIMENSION_CACHE.pop(best_key, None)
            old_state = _LIVE_TRACK_STATE.pop(best_key, None)
            _LIVE_GEOMETRY_CACHE.pop(best_key, None)
            _LIVE_OUTLIER_CACHE.pop(best_key, None)
            _LIVE_CONFIRMED_JUMPS.pop(best_key, None)
            if old_dims is not None:
                _LIVE_DIMENSION_CACHE[key] = old_dims
            if old_state is not None:
                _LIVE_TRACK_STATE[key] = {
                    **old_state,
                    "center": center,
                    "area": area,
                    "last_seen": frame_idx,
                }


def _update_track_motion_and_dimensions(
    track_id: int,
    unit: str,
    center: tuple[float, float],
    area: float,
    raw_length: float,
    raw_width: float,
    frame_idx: int,
) -> tuple[float, float, float]:
    """Dampen motion-blur spikes and return (length, width, jitter_mm)."""
    key = (track_id, unit)
    unit_to_mm = 10.0 if unit == "cm" else 1.0
    with _LIVE_DIMENSION_LOCK:
        state = _LIVE_TRACK_STATE.get(key)
        cached_dims = _LIVE_DIMENSION_CACHE.get(key)
        if state is None:
            _LIVE_TRACK_STATE[key] = {
                "center": center,
                "area": area,
                "last_seen": frame_idx,
                "settled_count": _SETTLE_FRAMES_REQUIRED,
                "jitter_mm": 0.0,
            }
            freeze = False
            jitter_mm = 0.0
        else:
            prev_cx, prev_cy = state["center"]
            prev_area = float(state["area"])
            dist = float(np.hypot(center[0] - prev_cx, center[1] - prev_cy))
            area_diff = abs(area - prev_area) / max(prev_area, 1e-6)
            is_fast_or_blurred = (
                dist > _VELOCITY_MAX_PX_PER_FRAME
                or area_diff > _AREA_JUMP_THRESHOLD
            )
            if is_fast_or_blurred:
                settled_count = 0
                freeze = cached_dims is not None
            else:
                settled_count = min(
                    _SETTLE_FRAMES_REQUIRED,
                    int(state.get("settled_count", 0)) + 1,
                )
                freeze = (
                    settled_count < _SETTLE_FRAMES_REQUIRED
                    and cached_dims is not None
                )
            prev_jitter = float(state.get("jitter_mm", 0.0))
            if cached_dims is not None and not freeze:
                frame_jitter_mm = max(
                    abs(raw_length - cached_dims[0]),
                    abs(raw_width - cached_dims[1]),
                ) * unit_to_mm
                jitter_mm = 0.3 * frame_jitter_mm + 0.7 * prev_jitter
            else:
                jitter_mm = prev_jitter
            state["center"] = center
            state["area"] = area
            state["last_seen"] = frame_idx
            state["settled_count"] = settled_count
            state["jitter_mm"] = jitter_mm

    if freeze and cached_dims is not None:
        return cached_dims[0], cached_dims[1], jitter_mm
    smoothed_length, smoothed_width = _smooth_dimensions(
        track_id,
        unit,
        raw_length,
        raw_width,
    )
    return smoothed_length, smoothed_width, jitter_mm


def _aggregate_detection_source(detections: list[dict[str, Any]]) -> str:
    """Summarize which detector produced the objects in this frame."""
    sources = {str(item.get("detection_source", "unknown")) for item in detections}
    if not sources:
        return "none"
    return next(iter(sources)) if len(sources) == 1 else "mixed"


def run_live_frame(
    frame: np.ndarray,
    *,
    estimate_distance: bool = False,
    depth_estimator: MetricDepthEstimator | None = None,
    calibration_mode: str = "aruco",
    manual_ppm: float = 5.0,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    unit: str = "mm",
    conf_threshold: float = DEFAULT_CONFIDENCE,
    denoise_method: str = "none",
    nominal: dict[str, float] | None = None,
    tolerances: dict[str, Any] | None = None,
    calibration_multiplier: float = 1.0,
    object_height_mm: float = 0.0,
    camera_distance_mm: float = 400.0,
    model_choice: str = "pretrained",
    background_filter_mode: str = "off",
    include_previews: bool = False,
    packaging_clearance_mm: float = 10.0,
    deformation_analyzer: DeformationAnalyzer | None = None,
) -> dict[str, Any]:
    """Track and measure a webcam frame without encoding full-frame images."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must be a non-empty three-channel BGR image.")
    nominal_dimensions = nominal or {"length": 100.0, "width": 50.0}
    tolerance_values = tolerances or {
        "length": {"neg_tol": 2.0, "pos_tol": 2.0},
        "width": {"neg_tol": 2.0, "pos_tol": 2.0},
    }
    _validate_config(
        calibration_mode=calibration_mode,
        unit=unit,
        nominal=nominal_dimensions,
        calibration_multiplier=calibration_multiplier,
        object_height_mm=object_height_mm,
        camera_distance_mm=camera_distance_mm,
        model_choice=model_choice,
    )

    started_at = time.perf_counter()
    with _LIVE_DIMENSION_LOCK:
        global _LIVE_FRAME_INDEX
        _LIVE_FRAME_INDEX += 1
        frame_idx = _LIVE_FRAME_INDEX
    processed = (
        frame.copy()
        if denoise_method == "none"
        else denoise_image(frame, method=denoise_method)
    )
    prepared_image = preprocess_frame(
        processed, mode=background_filter_mode, include_previews=include_previews,
        denoise_method="none",
    )
    calibration = get_pixels_per_metric(
        processed,
        mode=calibration_mode,
        manual_ppm=manual_ppm,
        marker_size_mm=marker_size_mm,
        use_scale_cache=True,
        allow_focal_fallback=True,
        camera_distance_mm=camera_distance_mm,
    )
    marker_corners = calibration["marker_corners"]
    detections = track_objects(
        prepared_image["image"],
        conf_threshold=conf_threshold,
        exclude_polygon=marker_corners,
        model_choice=model_choice,
    )
    detections = _filter_background_classes(detections)
    depth_map = None
    distance_error: str | None = None
    if estimate_distance and detections:
        estimator = depth_estimator or MetricDepthEstimator()
        try:
            depth_map = estimator.get_depth_map(processed)
        except RuntimeError as error:
            distance_error = str(error)

    prepared_detections: list[dict[str, Any]] = []
    for detection in detections:
        contour = extract_primary_contour(
            detection["mask"],
            min_area=MIN_CONTOUR_AREA,
        )
        if contour is None:
            continue
        prepared_detections.append(
            {
                "detection": detection,
                "contour": contour,
                "pixel_geometry": fit_oriented_bounding_box(contour),
            }
        )

    measurement_ppm = calibration["ppm"]
    measurement_homography = calibration.get("homography")
    measurement_source = str(calibration["source"])

    objects: list[dict[str, Any]] = []
    raw_pixel_dimensions: dict[str, float] | None = None
    for entry in prepared_detections:
        detection = entry["detection"]
        contour = entry["contour"]
        geometry = (
            fit_oriented_bounding_box(contour, homography=measurement_homography)
            if measurement_homography is not None
            else entry["pixel_geometry"]
        )
        if raw_pixel_dimensions is None:
            raw_pixel_dimensions = {
                "length_px": float(geometry["length_px"]),
                "width_px": float(geometry["width_px"]),
            }
        track_id = int(detection["track_id"])
        pixel_dimensions = {
            "length_px": float(geometry["length_px"]),
            "width_px": float(geometry["width_px"]),
        }
        box_points = [
            [float(value) for value in point] for point in geometry["box_points"]
        ]
        points = np.asarray(box_points, dtype=np.float32)
        bbox = [
            float(np.min(points[:, 0])),
            float(np.min(points[:, 1])),
            float(np.max(points[:, 0])),
            float(np.max(points[:, 1])),
        ]
        raw_center = (
            float((bbox[0] + bbox[2]) * 0.5),
            float((bbox[1] + bbox[3]) * 0.5),
        )
        raw_area = float(max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))
        _reassociate_track_if_needed(
            track_id,
            unit,
            raw_center,
            raw_area,
            frame_idx,
        )
        bbox, box_points, center = _smooth_live_geometry(
            track_id,
            unit,
            bbox,
            box_points,
        )
        base_object: dict[str, Any] = {
            "track_id": track_id,
            "class_id": int(detection["class_id"]),
            "class_name": str(detection.get("class_name") or "").strip() or "object",
            "confidence": float(detection["confidence"]),
            "detection_source": str(detection["detection_source"]),
            "box_points": box_points,
            "polygon": np.asarray(detection["polygon"], dtype=float)
            .reshape(-1, 2)
            .tolist(),
            "bbox": bbox,
            "center": center,
            "pixel_dimensions": pixel_dimensions,
            "distance_mm": (
                object_distance_mm(depth_map, detection["mask"])
                if depth_map is not None
                else None
            ),
        }
        if measurement_ppm is None:
            with _LIVE_DIMENSION_LOCK:
                _LIVE_TRACK_STATE[track_id, unit] = {
                    "center": raw_center,
                    "area": raw_area,
                    "last_seen": frame_idx,
                    "settled_count": _SETTLE_FRAMES_REQUIRED,
                    "jitter_mm": 0.0,
                }
            live_object = {
                    **base_object,
                    "length": None,
                    "width": None,
                    "accuracy_margin_mm": None,
                    "unit": unit,
                    "status": "UNCALIBRATED",
                    "ppm": None,
                }
            if deformation_analyzer is not None:
                live_object["deformation"] = deformation_analyzer.analyze(
                    track_id, contour, None, None, unit, None,
                )
            objects.append(live_object)
            continue
        measurement = estimate_dimensions(
            geometry["length_px"],
            geometry["width_px"],
            float(measurement_ppm),
            unit=unit,
            calibration_multiplier=calibration_multiplier,
            object_height_mm=object_height_mm,
            camera_distance_mm=camera_distance_mm,
            length_mm=geometry.get("length_mm"),
            width_mm=geometry.get("width_mm"),
            prefer_rectified_dimensions=False,
            calibration_source=measurement_source,
        )
        length, width, jitter_mm = _update_track_motion_and_dimensions(
            track_id,
            unit,
            raw_center,
            raw_area,
            measurement["length"],
            measurement["width"],
            frame_idx,
        )
        accuracy_margin_mm = compute_accuracy_margin_mm(
            calibration_source=measurement_source,
            jitter_mm=jitter_mm,
        )
        measurement["length"] = length
        measurement["width"] = width
        measurement["accuracy_margin_mm"] = accuracy_margin_mm
        tolerance = _tolerance_result(measurement, nominal_dimensions, tolerance_values)
        live_object = {
                **base_object,
                "length": length,
                "width": width,
                "accuracy_margin_mm": accuracy_margin_mm,
                "unit": unit,
                "status": tolerance["overall_status"],
                "ppm": float(measurement_ppm),
                "packaging": recommend_packaging(
                    str(detection.get("class_name", "object")), contour,
                    length, width, unit, packaging_clearance_mm,
                ),
            }
        if deformation_analyzer is not None:
            live_object["deformation"] = deformation_analyzer.analyze(
                track_id, contour, length, width, unit, float(measurement_ppm),
            )
        objects.append(live_object)

    _prune_expired_tracks(frame_idx)

    model_path = (
        str(detections[0].get("model_path"))
        if detections and detections[0].get("model_path")
        else get_active_model_path()
    )
    response = {
        "objects": objects,
        "model_filename": Path(model_path).name,
        "model_path": model_path,
        "detection_source": _aggregate_detection_source(detections),
        "depth_model": DEPTH_MODEL_LABEL if depth_map is not None else None,
        "distance_error": distance_error,
        "ppm": (
            float(measurement_ppm)
            if measurement_ppm is not None
            else None
        ),
        "calibration_source": measurement_source,
        "frame_width": int(processed.shape[1]),
        "frame_height": int(processed.shape[0]),
        "marker_corners": (
            np.asarray(marker_corners, dtype=float).reshape(-1, 2).tolist()
            if marker_corners is not None
            else None
        ),
        "homography": (
            np.asarray(measurement_homography, dtype=float).tolist()
            if measurement_homography is not None
            else None
        ),
        "raw_pixel_dimensions": raw_pixel_dimensions,
        "calibration_locked": measurement_ppm is not None,
        "latency_ms": (time.perf_counter() - started_at) * 1000.0,
    }
    if include_previews:
        response["background_filtered_base64"] = _encode_png(prepared_image["background_filtered"])
        response["noise_reduced_base64"] = _encode_png(prepared_image["noise_reduced"])
    return response


def run_sample_measurement_pipeline(
    *,
    calibration_mode: str = "aruco",
    manual_ppm: float = SAMPLE_PIXELS_PER_MM,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    unit: str = "mm",
    conf_threshold: float = DEFAULT_CONFIDENCE,
    denoise_method: str = "bilateral",
    nominal: dict[str, float] | None = None,
    tolerances: dict[str, Any] | None = None,
    calibration_multiplier: float = 1.0,
    object_height_mm: float = 0.0,
    camera_distance_mm: float = 400.0,
    model_choice: str = "pretrained",
    background_filter_mode: str = "off",
    include_previews: bool = False,
    packaging_clearance_mm: float = 10.0,
) -> dict[str, Any]:
    """Generate and process the deterministic marker-and-object demo."""
    image_bytes, sample_mask = generate_sample_test_image(marker_size_mm)
    divisor = 10.0 if unit == "cm" else 1.0
    return _run_measurement_pipeline(
        image_bytes,
        calibration_mode=calibration_mode,
        manual_ppm=manual_ppm,
        marker_size_mm=marker_size_mm,
        unit=unit,
        conf_threshold=conf_threshold,
        denoise_method=denoise_method,
        nominal=nominal
        or {
            "length": SAMPLE_LENGTH_MM / divisor,
            "width": SAMPLE_WIDTH_MM / divisor,
        },
        tolerances=tolerances
        or {
            "length": {"neg_tol": 2.0 / divisor, "pos_tol": 2.0 / divisor},
            "width": {"neg_tol": 2.0 / divisor, "pos_tol": 2.0 / divisor},
        },
        calibration_multiplier=calibration_multiplier,
        object_height_mm=object_height_mm,
        camera_distance_mm=camera_distance_mm,
        sample_mask=sample_mask,
        model_choice=model_choice,
        background_filter_mode=background_filter_mode,
        include_previews=include_previews,
        packaging_clearance_mm=packaging_clearance_mm,
    )
