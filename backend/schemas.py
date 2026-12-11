"""Pydantic request and response models for the Irine AI API."""

from typing import Any, Literal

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


class PixelDimensions(BaseModel):
    """Measured oriented rectangle dimensions in pixels."""

    length_px: float
    width_px: float


class PhysicalDimensions(BaseModel):
    """Measured planar dimensions in the selected unit."""

    length: float
    width: float
    unit: MeasurementUnit


class MeasuredObject(BaseModel):
    """One detected instance with pixel, metric, and tolerance results."""

    class_id: int
    class_name: str
    confidence: float
    detection_source: str
    track_id: int | None = None
    pixel_dimensions: PixelDimensions
    dimensions: PhysicalDimensions
    accuracy_margin_mm: float = 0.5
    center: list[float]
    box_points: list[list[float]]
    polygon: list[list[float]]
    tolerance: ToleranceResult
    status: InspectionStatus
    packaging: dict[str, object] | None = None


class CalibrationMetadata(BaseModel):
    """Active scale and optional ArUco marker coordinates."""

    ppm: float | None
    source: str
    marker_corners: list[list[float]] | None = None
    homography: list[list[float]] | None = None


class MeasurementResponse(BaseModel):
    """Full pipeline result, including images encoded as base64 PNGs."""

    objects: list[MeasuredObject]
    model_filename: str
    model_path: str
    detection_source: str
    overall_status: InspectionStatus
    calibration: CalibrationMetadata
    raw_pixel_dimensions: PixelDimensions | None = None
    latency_ms: float
    original_image_base64: str
    annotated_image_base64: str
    background_filtered_base64: str | None = None
    noise_reduced_base64: str | None = None


class InspectionHistoryCreate(BaseModel):
    """One completed object inspection to persist in SQLite."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str | None = None
    object_class: str
    length: float = Field(ge=0)
    width: float = Field(ge=0)
    unit: MeasurementUnit
    status: InspectionStatus


class InspectionHistorySaveRequest(BaseModel):
    """Batch of completed object records to persist."""

    records: list[InspectionHistoryCreate] = Field(min_length=1)


class InspectionHistoryRecord(InspectionHistoryCreate):
    """Persisted inspection record with its SQLite identifier."""

    id: int


class SessionExportRecord(BaseModel):
    timestamp: str
    object_class: str
    length: float
    width: float
    unit: MeasurementUnit
    precision_margin_mm: float | None = None
    deformation_status: str = "Unable to Determine"
    packaging_tier: str = "Unavailable"
    packaging_dimensions: str = "Unavailable"


class SessionExportRequest(BaseModel):
    records: list[SessionExportRecord] = Field(min_length=1, max_length=1000)


class HealthResponse(BaseModel):
    """API and local model availability."""

    api_ready: bool
    model_ready: bool
    model_source: str
    detail: str


class MeasurementFormConfig(BaseModel):
    """Measurement options accepted as multipart form parameters."""

    model_choice: Literal["pretrained", "custom"] = "pretrained"
    estimate_distance: bool = False
    calibration_mode: Literal["aruco", "manual", "auto"] = "aruco"
    manual_ppm: float = Field(default=5.0, gt=0)
    calibration_multiplier: float = Field(default=1.0, gt=0)
    object_height_mm: float = Field(default=0.0, ge=0)
    camera_distance_mm: float = Field(default=400.0, gt=0)
    marker_size_mm: float = Field(default=50.0, gt=0)
    unit: MeasurementUnit = "mm"
    conf_threshold: float = Field(default=0.15, ge=0, le=1)
    denoise_method: Literal["bilateral", "gaussian", "none"] = "bilateral"
    background_filter_mode: Literal["off", "workspace_roi", "desk_subtraction"] = "off"
    include_previews: bool = False
    packaging_clearance_mm: float = Field(default=10.0, ge=0, le=200)
    nominal_length: float = Field(default=100.0, gt=0)
    nominal_width: float = Field(default=50.0, gt=0)
    length_neg_tol: float = Field(default=2.0, ge=0)
    length_pos_tol: float = Field(default=2.0, ge=0)
    width_neg_tol: float = Field(default=2.0, ge=0)
    width_pos_tol: float = Field(default=2.0, ge=0)


class PackagingChatQuickReply(BaseModel):
    """One-click material confirmation option for the Smart Packaging Chatbot."""

    id: str
    label: str


class PackagingChatRequest(BaseModel):
    """Request payload for interactive Smart Packaging Assistant replies."""

    class_name: str = Field(min_length=1)
    length: float = Field(gt=0)
    breadth: float = Field(gt=0)
    unit: MeasurementUnit = "mm"
    base_clearance_mm: float = Field(default=10.0, ge=0, le=200)
    message: str = ""
    material_choice: Literal["glass_ceramic", "electronics", "plastic_metal", "soft_fabric"] | None = None
    current_material: str | None = None
    shape_profile: str | None = None
    solidity: float | None = Field(default=None, ge=0, le=1)
    circularity: float | None = Field(default=None, ge=0, le=1)


class PackagingChatResponse(BaseModel):
    """Chatbot response with updated recommendation and quick-reply choices."""

    reply: str
    recommendation: dict[str, Any]
    quick_replies: list[PackagingChatQuickReply]
    confirmed_material: str | None = None
