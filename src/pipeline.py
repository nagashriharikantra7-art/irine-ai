"""Reusable image-to-measurement application service."""

import base64
import collections
import threading
import time
from typing import Any

import cv2
import numpy as np

from config.calibration_config import (
    ARUCO_DICT_NAME,
    DEFAULT_MARKER_SIZE_MM,
)
from config.settings import (
    DEFAULT_CONFIDENCE,
    MIN_CONTOUR_AREA,
)
from dashboard.visualizations import draw_measurement_overlay
from src.calibration import get_pixels_per_metric
from src.contour_extraction import extract_primary_contour
from src.dimension_estimation import estimate_dimensions
from src.geometry import fit_oriented_bounding_box
from src.preprocessing import denoise_image, load_image
from src.segmentation import segment_objects, track_objects
from src.tolerance_check import evaluate_tolerance

SAMPLE_PIXELS_PER_MM = 4.0
SAMPLE_LENGTH_MM = 100.0
SAMPLE_WIDTH_MM = 50.0
_LIVE_SCALE_CACHE: dict[tuple[str, float], float] = {}
_LIVE_SCALE_LOCK = threading.Lock()
_FPS_TIMES: collections.deque = collections.deque(maxlen=30)


def _encode_png(image: np.ndarray, *, image_is_rgb: bool = False) -> str:
    """Encode an image as a base64 PNG string."""
    bgr_image = (
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image_is_rgb else image
    )
    success, encoded = cv2.imencode(".png", bgr_image)
    if not success:
        raise RuntimeError("Unable to encode measurement image as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def generate_sample_test_image(
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
) -> tuple[bytes, np.ndarray]:
    """Generate an ArUco marker and a rotated 100 by 50 mm rectangle image."""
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


def _json_number(value: object) -> float | None:
    """Convert NumPy or Python numeric scalars to JSON-safe floats."""
    if value is None:
        return None
    return float(value)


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
    *,
    model_mode: str = "universal",
    sample_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run image preprocessing, calibration, segmentation, and inspection.

    Nominal values and tolerances must use the same unit as ``unit``. The
    returned dictionary contains only JSON-serializable values, including
    base64 PNGs for the original and annotated views.
    """
    if unit not in {"mm", "cm"}:
        raise ValueError("unit must be either 'mm' or 'cm'.")
    if not nominal:
        raise ValueError("At least one nominal dimension is required.")
    if not image_bytes:
        raise ValueError("image_bytes must not be empty.")

    started_at = time.perf_counter()
    original_image = load_image(image_bytes)
    if denoise_method == "none":
        image = original_image
    else:
        image = denoise_image(original_image, method=denoise_method)
    calibration_info = get_pixels_per_metric(
        image,
        mode=calibration_mode,
        manual_ppm=(
            SAMPLE_PIXELS_PER_MM
            if sample_mask is not None and calibration_mode == "aruco"
            else manual_ppm
        ),
        marker_size_mm=marker_size_mm,
    )
    marker_corners = calibration_info["marker_corners"]
    if sample_mask is None:
        detections = segment_objects(
            image,
            conf_threshold=conf_threshold,
            exclude_polygon=marker_corners,
            model_mode=model_mode,
        )
    else:
        if sample_mask.shape != image.shape[:2]:
            raise ValueError("sample_mask must match the input image dimensions.")
        detections = [
            {
                "class_id": 0,
                "class_name": "Synthetic test object",
                "confidence": 1.0,
                "mask": sample_mask,
                "polygon": [],
            }
        ]

    objects: list[dict[str, Any]] = []
    for detection in detections:
        contour = extract_primary_contour(
            detection["mask"],
            min_area=MIN_CONTOUR_AREA,
        )
        if contour is None:
            continue
        geometry = fit_oriented_bounding_box(contour)
        measurement = estimate_dimensions(
            geometry["length_px"],
            geometry["width_px"],
            calibration_info["ppm"],
            unit=unit,
        )
        dimensions_to_check = {
            dimension: measurement[dimension]
            for dimension in nominal
            if dimension in {"length", "width", "height"}
            and measurement.get(dimension) is not None
        }
        tolerance_result = evaluate_tolerance(
            dimensions_to_check,
            nominal,
            tolerances,
        )
        if "height" in nominal and measurement["height"] is None:
            tolerance_result = {
                **tolerance_result,
                "overall_status": "FAIL",
                "unmeasured_dimensions": ["height"],
            }

        polygon = np.asarray(detection["polygon"])
        objects.append(
            {
                "class_id": int(detection["class_id"]),
                "class_name": str(detection["class_name"]),
                "confidence": float(detection["confidence"]),
                "pixel_dimensions": {
                    "length_px": float(geometry["length_px"]),
                    "width_px": float(geometry["width_px"]),
                },
                "dimensions": {
                    "length": float(measurement["length"]),
                    "width": float(measurement["width"]),
                    "height": _json_number(measurement["height"]),
                    "unit": unit,
                },
                "center": [float(value) for value in geometry["center"]],
                "box_points": [
                    [float(value) for value in point]
                    for point in geometry["box_points"]
                ],
                "polygon": polygon.astype(float).reshape(-1, 2).tolist(),
                "tolerance": tolerance_result,
                "status": tolerance_result["overall_status"],
            }
        )

    annotated_rgb = draw_measurement_overlay(
        image,
        [
            {
                **item,
                "measurement": item["dimensions"],
                "tolerance_result": item["tolerance"],
            }
            for item in objects
        ],
        marker_corners=marker_corners,
    )
    latency_ms = (time.perf_counter() - started_at) * 1000.0
    overall_status = (
        "PASS"
        if objects and all(item["status"] == "PASS" for item in objects)
        else "FAIL"
    )
    return {
        "objects": objects,
        "overall_status": overall_status,
        "calibration": {
            "ppm": float(calibration_info["ppm"]),
            "source": str(calibration_info["source"]),
            "marker_corners": (
                np.asarray(marker_corners, dtype=float).reshape(-1, 2).tolist()
                if marker_corners is not None
                else None
            ),
        },
        "latency_ms": float(latency_ms),
        "original_image_base64": _encode_png(original_image),
        "annotated_image_base64": _encode_png(annotated_rgb, image_is_rgb=True),
    }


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
    model_mode: str = "universal",
) -> dict[str, Any]:
    """Run the reusable measurement service for an uploaded image."""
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
        model_mode=model_mode,
    )


def run_live_frame(
    frame: np.ndarray,
    *,
    calibration_mode: str = "aruco",
    manual_ppm: float = 5.0,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    unit: str = "mm",
    conf_threshold: float = DEFAULT_CONFIDENCE,
    denoise_method: str = "none",
    nominal: dict[str, float] | None = None,
    tolerances: dict[str, Any] | None = None,
    model_mode: str = "universal",
) -> dict[str, Any]:
    """Track and measure a single webcam frame without encoding full images.

    An ArUco-derived scale is retained per calibration mode and marker size,
    then reused while the marker is temporarily outside the frame.
    """
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must be a non-empty three-channel BGR image.")
    if unit not in {"mm", "cm"}:
        raise ValueError("unit must be either 'mm' or 'cm'.")
    if calibration_mode not in {"aruco", "manual"}:
        raise ValueError("calibration_mode must be either 'aruco' or 'manual'.")
    if model_mode not in {"universal", "custom"}:
        raise ValueError("model_mode must be either 'universal' or 'custom'.")

    started_at = time.perf_counter()
    _FPS_TIMES.append(started_at)
    processed = (
        frame.copy()
        if denoise_method == "none"
        else denoise_image(frame, method=denoise_method)
    )
    calibration = get_pixels_per_metric(
        processed,
        mode=calibration_mode,
        manual_ppm=manual_ppm,
        marker_size_mm=marker_size_mm,
    )
    cache_key = (calibration_mode, float(marker_size_mm))
    calibration_source = str(calibration["source"])
    if calibration_mode == "aruco":
        if calibration_source == "aruco":
            with _LIVE_SCALE_LOCK:
                _LIVE_SCALE_CACHE[cache_key] = float(calibration["ppm"])
        else:
            with _LIVE_SCALE_LOCK:
                cached_ppm = _LIVE_SCALE_CACHE.get(cache_key)
            if cached_ppm is not None:
                calibration["ppm"] = cached_ppm
                calibration_source = "aruco_locked"
            else:
                calibration_source = "manual_fallback"

    marker_corners = calibration["marker_corners"]
    detections = track_objects(
        processed,
        conf_threshold=conf_threshold,
        exclude_polygon=marker_corners,
        model_mode=model_mode,
    )
    nominal_dimensions = nominal or {}
    tolerance_values = tolerances or {}
    objects: list[dict[str, Any]] = []
    for detection in detections:
        contour = extract_primary_contour(
            detection["mask"],
            min_area=MIN_CONTOUR_AREA,
        )
        if contour is None:
            continue
        geometry = fit_oriented_bounding_box(contour)
        measurement = estimate_dimensions(
            geometry["length_px"],
            geometry["width_px"],
            float(calibration["ppm"]),
            unit=unit,
        )
        checked_dimensions = {
            dimension: float(measurement[dimension])
            for dimension in nominal_dimensions
            if dimension in {"length", "width", "height"}
            and measurement.get(dimension) is not None
        }
        tolerance_result = evaluate_tolerance(
            checked_dimensions,
            nominal_dimensions,
            tolerance_values,
        )
        if "height" in nominal_dimensions and measurement["height"] is None:
            tolerance_result = {
                **tolerance_result,
                "overall_status": "FAIL",
                "unmeasured_dimensions": ["height"],
            }

        bbox = detection.get("bbox")
        if bbox is None:
            points = np.asarray(geometry["box_points"], dtype=np.float32)
            bbox = (
                float(np.min(points[:, 0])),
                float(np.min(points[:, 1])),
                float(np.max(points[:, 0])),
                float(np.max(points[:, 1])),
            )
        objects.append(
            {
                "track_id": int(detection["track_id"]),
                "class_id": int(detection["class_id"]),
                "class_name": str(detection["class_name"]),
                "confidence": float(detection["confidence"]),
                "box_points": [
                    [float(value) for value in point]
                    for point in geometry["box_points"]
                ],
                "bbox": [float(value) for value in bbox],
                "center": [float(value) for value in geometry["center"]],
                "length": float(measurement["length"]),
                "width": float(measurement["width"]),
                "height": _json_number(measurement["height"]),
                "unit": unit,
                "status": str(tolerance_result["overall_status"]),
                "ppm": float(calibration["ppm"]),
            }
        )

    latency_ms = (time.perf_counter() - started_at) * 1000.0
    fps = 0.0
    if len(_FPS_TIMES) >= 2:
        elapsed = _FPS_TIMES[-1] - _FPS_TIMES[0]
        fps = (len(_FPS_TIMES) - 1) / elapsed if elapsed > 0 else 0.0
    return {
        "objects": objects,
        "ppm": float(calibration["ppm"]),
        "calibration_source": calibration_source,
        "frame_width": int(processed.shape[1]),
        "frame_height": int(processed.shape[0]),
        "marker_corners": (
            np.asarray(marker_corners, dtype=float).reshape(-1, 2).tolist()
            if marker_corners is not None
            else None
        ),
        "latency_ms": latency_ms,
        "fps": round(fps, 1),
    }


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
    model_mode: str = "universal",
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
        model_mode=model_mode,
        sample_mask=sample_mask,
    )
