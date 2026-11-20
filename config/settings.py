"""Shared paths and default application settings."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
"""Absolute path to the project root."""

DATA_DIR = PROJECT_ROOT / "data"
"""Directory containing datasets and images."""

MODELS_DIR = PROJECT_ROOT / "models"
"""Directory containing model weights."""

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
"""Directory for generated results and reports."""

CUSTOM_MODEL_PATH = MODELS_DIR / "segmentation" / "best.pt"
"""Path to project-specific YOLO segmentation weights."""

FALLBACK_MODEL_NAME = "yolov8n-seg.pt"
"""Ultralytics model name used when custom weights are unavailable."""

DEFAULT_CONFIDENCE = 0.25
"""Minimum confidence threshold for model detections."""

MIN_CONTOUR_AREA = 500
"""Minimum contour area, in pixels, considered during measurement."""

SUPPORTED_UNITS = ("mm", "cm")
"""Units accepted by the measurement interface."""

DEFAULT_UNIT = "mm"
"""Default unit used to report measurements."""

DEFAULT_NOMINAL_MM = 100.0
"""Default nominal dimension for tolerance checks, in millimeters."""

DEFAULT_TOLERANCE_MM = 2.0
"""Default tolerance around the nominal dimension, in millimeters."""