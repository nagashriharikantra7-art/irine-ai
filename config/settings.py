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
"""Optional checkpoint output path used by the offline training script."""

FALLBACK_MODEL_NAME = "yolo26n-seg.pt"
"""Pretrained fallback instance-segmentation model used by the application."""

DEFAULT_CONFIDENCE = 0.15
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