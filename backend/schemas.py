"""Pydantic request and response models for the InspectAI API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

InspectionStatus = Literal["PASS", "FAIL"]
MeasurementUnit = Literal["mm", "cm"]


class ToleranceBounds(BaseModel):
    """Negative and positive tolerance bounds in the active display unit."""

    neg_tol: float = Field(ge=0)
    pos_tol: float = Field(ge=0)


class ToleranceConfig(BaseModel):
    """Tolerance values configured for measurable dimensions."""

    length: ToleranceBounds
    width: ToleranceBounds
    height: ToleranceBounds | None = None


class DimensionToleranceResult(BaseModel):
    """Limits, deviation, and result for an inspected dimension."""

    lower_limit: float
    upper_limit: float
    deviation: float
    status: InspectionStatus


class ToleranceResult(BaseModel):
    """Per-dimension and overall inspection tolerance results."""

    dimensions: dict[str, DimensionToleranceResult]
    overall_status: InspectionStatus
    unmeasured_dimensions: list[str] = Field(default_factory=list)


class PixelDimensions(BaseModel):
    """Measured oriented rectangle dimensions in pixels."""

    length_px: float
    width_px: float


class PhysicalDimensions(BaseModel):
    """Measured physical dimensions in the selected unit."""

    length: float
    width: float
    height: float | None = None
    unit: MeasurementUnit


class MeasuredObject(BaseModel):
    """One detected instance with pixel, metric, and tolerance results."""

    class_id: int
    class_name: str
    confidence: float
    pixel_dimensions: PixelDimensions
    dimensions: PhysicalDimensions
    center: list[float]
    box_points: list[list[float]]
    polygon: list[list[float]]
    tolerance: ToleranceResult
    status: InspectionStatus


class CalibrationMetadata(BaseModel):
    """Active scale and optional ArUco marker coordinates."""

    ppm: float
    source: str
    marker_corners: list[list[float]] | None = None


class MeasurementResponse(BaseModel):
    """Full pipeline result, including images encoded as base64 PNGs."""

    objects: list[MeasuredObject]
    overall_status: InspectionStatus
    calibration: CalibrationMetadata
    latency_ms: float
    original_image_base64: str
    annotated_image_base64: str


class InspectionHistoryCreate(BaseModel):
    """One completed object inspection to persist in SQLite."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str | None = None
    object_class: str
    length: float = Field(ge=0)
    width: float = Field(ge=0)
    height: float | None = Field(default=None, ge=0)
    unit: MeasurementUnit
    status: InspectionStatus


class InspectionHistorySaveRequest(BaseModel):
    """Batch of completed object records to persist."""

    records: list[InspectionHistoryCreate] = Field(min_length=1)


class InspectionHistoryRecord(InspectionHistoryCreate):
    """Persisted inspection record with its SQLite identifier."""

    id: int


class HealthResponse(BaseModel):
    """API and local model availability."""

    api_ready: bool
    model_ready: bool
    model_source: str
    detail: str


class MeasurementFormConfig(BaseModel):
    """Measurement options accepted as multipart form parameters."""

    calibration_mode: Literal["aruco", "manual"] = "aruco"
    model_mode: Literal["universal", "custom"] = "universal"
    manual_ppm: float = Field(default=5.0, gt=0)
    marker_size_mm: float = Field(default=50.0, gt=0)
    unit: MeasurementUnit = "mm"
    conf_threshold: float = Field(default=0.25, ge=0, le=1)
    denoise_method: Literal["bilateral", "gaussian", "none"] = "bilateral"
    nominal_length: float = Field(default=100.0, gt=0)
    nominal_width: float = Field(default=50.0, gt=0)
    nominal_height: float | None = Field(default=None, gt=0)
    length_neg_tol: float = Field(default=2.0, ge=0)
    length_pos_tol: float = Field(default=2.0, ge=0)
    width_neg_tol: float = Field(default=2.0, ge=0)
    width_pos_tol: float = Field(default=2.0, ge=0)
    height_neg_tol: float = Field(default=2.0, ge=0)
    height_pos_tol: float = Field(default=2.0, ge=0)
