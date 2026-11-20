"""Ground-truth CSV templates and dataset-level measurement evaluation.

The project targets MVTec D2S (21,000 images across 60 product classes) for
segmentation training, the VGM Dataset (221 RGB images with ground-truth
width/height and camera distance) for measurement validation, and COCO
Instance Segmentation as a broader segmentation benchmark.
"""

import csv
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np

from config.settings import DEFAULT_TOLERANCE_MM
from src.contour_extraction import extract_primary_contour
from src.dimension_estimation import estimate_dimensions
from src.evaluation import compute_measurement_errors
from src.geometry import fit_oriented_bounding_box
from src.preprocessing import preprocess_pipeline
from src.segmentation import segment_objects
from src.tolerance_check import evaluate_tolerance

GROUND_TRUTH_COLUMNS = (
    "image_id",
    "object_id",
    "object_class",
    "image_path",
    "annotation_path",
    "actual_length",
    "actual_width",
    "actual_height",
    "camera_distance",
    "lighting_condition",
    "orientation",
    "calibration_id",
)


class DatasetEvaluation(TypedDict):
    """Aggregated measurement accuracy and dataset processing counts."""

    evaluated_images: int
    evaluated_dimensions: int
    skipped_images: list[dict[str, str]]
    overall_mae: float | None
    mean_percentage_error: float | None
    tolerance_agreement_pct: float | None


def create_ground_truth_template(csv_path: Path) -> None:
    """Create an empty annotation CSV for D2S, VGM, COCO, or custom captures."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(GROUND_TRUTH_COLUMNS)


def evaluate_dataset_csv(
    csv_path: Path,
    pixels_per_mm: float,
) -> DatasetEvaluation:
    """Measure labeled images and summarize MAE, MPE, and tolerance agreement.

    CSV image paths may be absolute or relative to the CSV file. Ground-truth
    dimensions are interpreted as millimeters; rows without a measurable
    object or labeled dimensions are listed in ``skipped_images``. Height is
    evaluated only when both the row and a depth-capable measurement provide it.
    A fixed symmetric ``DEFAULT_TOLERANCE_MM`` is used for tolerance agreement.

    This evaluator is intended for measurement validation such as the VGM
    Dataset's 221 RGB images and camera-distance labels. MVTec D2S's 21,000
    images and 60 product classes, together with COCO Instance Segmentation,
    are useful segmentation training/benchmark sources but do not by
    themselves provide the metric ground truth needed for these scores.
    """
    if not np.isfinite(pixels_per_mm) or pixels_per_mm <= 0:
        raise ValueError("pixels_per_mm must be a finite positive value.")
    csv_path = Path(csv_path)
    required_columns = {"image_path", "actual_length", "actual_width"}

    with csv_path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError("Ground-truth CSV must include a header row.")
        missing_columns = required_columns - set(reader.fieldnames)
        if missing_columns:
            raise ValueError(
                f"Ground-truth CSV is missing columns: {', '.join(sorted(missing_columns))}."
            )

        absolute_errors: list[float] = []
        percentage_errors: list[float] = []
        tolerance_passes = 0
        tolerance_checks = 0
        evaluated_images = 0
        skipped_images: list[dict[str, str]] = []

        for row_number, row in enumerate(reader, start=2):
            image_value = (row.get("image_path") or "").strip()
            image_id = (row.get("image_id") or str(row_number)).strip()
            if not image_value:
                skipped_images.append(
                    {"image_id": image_id, "reason": "image_path is empty"}
                )
                continue

            image_path = Path(image_value)
            if not image_path.is_absolute():
                image_path = csv_path.parent / image_path
            if not image_path.is_file():
                skipped_images.append(
                    {"image_id": image_id, "reason": f"image not found: {image_path}"}
                )
                continue

            image = preprocess_pipeline(image_path)
            detections = segment_objects(image)
            candidates: list[tuple[float, np.ndarray]] = []
            for detection in detections:
                contour = extract_primary_contour(detection["mask"])
                if contour is not None:
                    candidates.append((cv2.contourArea(contour), contour))
            if not candidates:
                skipped_images.append(
                    {"image_id": image_id, "reason": "no measurable segmented object"}
                )
                continue

            _, contour = max(candidates, key=lambda candidate: candidate[0])
            box = fit_oriented_bounding_box(contour)
            measured = estimate_dimensions(
                box["length_px"],
                box["width_px"],
                pixels_per_mm,
                unit="mm",
            )

            predicted_values = {
                "length": measured["length"],
                "width": measured["width"],
            }
            truth_values: dict[str, float] = {}
            for dimension, column in (
                ("length", "actual_length"),
                ("width", "actual_width"),
                ("height", "actual_height"),
            ):
                value = (row.get(column) or "").strip()
                if value:
                    actual_value = float(value)
                    if not np.isfinite(actual_value) or actual_value <= 0:
                        raise ValueError(
                            f"Row {row_number} has invalid {column}: {value!r}."
                        )
                    truth_values[dimension] = actual_value
                    if dimension == "height" and measured["height"] is not None:
                        predicted_values["height"] = measured["height"]

            shared_predictions = {
                key: value for key, value in predicted_values.items() if key in truth_values
            }
            if not shared_predictions:
                skipped_images.append(
                    {"image_id": image_id, "reason": "no ground-truth dimensions"}
                )
                continue
            shared_truth = {
                key: truth_values[key] for key in shared_predictions
            }
            errors = compute_measurement_errors(shared_predictions, shared_truth)
            absolute_errors.extend(errors["absolute_errors"].values())
            percentage_errors.extend(errors["percentage_errors"].values())

            tolerance_result = evaluate_tolerance(
                shared_predictions,
                shared_truth,
                {key: DEFAULT_TOLERANCE_MM for key in shared_predictions},
            )
            for dimension_result in tolerance_result["dimensions"].values():
                tolerance_checks += 1
                if dimension_result["status"] == "PASS":
                    tolerance_passes += 1
            evaluated_images += 1

    dimension_count = len(absolute_errors)
    return {
        "evaluated_images": evaluated_images,
        "evaluated_dimensions": dimension_count,
        "skipped_images": skipped_images,
        "overall_mae": (
            float(np.mean(absolute_errors)) if absolute_errors else None
        ),
        "mean_percentage_error": (
            float(np.mean(percentage_errors)) if percentage_errors else None
        ),
        "tolerance_agreement_pct": (
            float(tolerance_passes / tolerance_checks * 100.0)
            if tolerance_checks
            else None
        ),
    }
