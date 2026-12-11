export type Unit = "mm" | "cm";
export type Status = "PASS" | "FAIL";
export type LiveStatus = Status | "UNCALIBRATED";
export type CalibrationMode = "aruco" | "auto" | "manual";
export type ModelChoice = "pretrained" | "custom";
export type OperationMode = "standard" | "background" | "packaging";
export type PackagingMaterialChoice =
  | "glass_ceramic"
  | "electronics"
  | "plastic_metal"
  | "soft_fabric";
export type BackgroundFilterMode = "off" | "workspace_roi" | "desk_subtraction";

export interface DimensionTolerance {
  lower_limit: number;
  upper_limit: number;
  deviation: number;
  status: Status;
}

export interface ToleranceResult {
  dimensions: Record<string, DimensionTolerance>;
  overall_status: Status;
}

export interface MeasurementObject {
  class_id: number;
  class_name: string;
  confidence: number;
  detection_source: string;
  track_id?: number;
  pixel_dimensions: { length_px: number; width_px: number };
  dimensions: {
    length: number;
    width: number;
    unit: Unit;
  };
  accuracy_margin_mm?: number;
  center: number[];
  box_points: number[][];
  polygon: number[][];
  tolerance: ToleranceResult;
  status: Status;
  packaging?: PackagingRecommendation;
}

export interface PackagingRecommendation {
  category: string;
  shape_profile: string;
  fragility_estimate: string;
  actual_dimensions: { length: number; breadth: number; unit: Unit };
  clearance_padding_mm: number;
  recommended_internal_dimensions: { length: number; breadth: number; unit: Unit };
  box_tier: string;
  footprint_fill_percent: number;
  protective_materials: string[];
  packing_instructions?: string[];
  cushioning_summary?: string;
  risk_alerts: string[];
  solidity: number;
  circularity?: number;
  material_certainty?: string;
  material_category?: string;
  needs_material_confirmation?: boolean;
  clarifying_question?: string | null;
  confirmed_material?: string | null;
}

export interface PackagingChatQuickReply {
  id: PackagingMaterialChoice;
  label: string;
}

export interface PackagingChatRequest {
  class_name: string;
  length: number;
  breadth: number;
  unit: Unit;
  base_clearance_mm: number;
  message?: string;
  material_choice?: PackagingMaterialChoice | null;
  current_material?: string | null;
  shape_profile?: string | null;
  solidity?: number | null;
  circularity?: number | null;
}

export interface PackagingChatResponse {
  reply: string;
  recommendation: PackagingRecommendation;
  quick_replies: PackagingChatQuickReply[];
  confirmed_material: string | null;
}

export interface PackagingChatMessage {
  id: string;
  role: "assistant" | "user";
  text: string;
  quickReplies?: PackagingChatQuickReply[];
}

export interface MeasurementResponse {
  objects: MeasurementObject[];
  model_filename: string;
  model_path: string;
  detection_source: string;
  overall_status: Status;
  calibration: {
    ppm: number | null;
    source: string;
    marker_corners: number[][] | null;
    homography: number[][] | null;
  };
  raw_pixel_dimensions: { length_px: number; width_px: number } | null;
  background_filtered_base64?: string | null;
  noise_reduced_base64?: string | null;
  latency_ms: number;
  original_image_base64: string;
  annotated_image_base64: string;
}

export interface LiveTrackedObject {
  track_id: number;
  class_id: number;
  class_name: string;
  confidence: number;
  detection_source: string;
  box_points: number[][];
  polygon: number[][];
  bbox: number[];
  center: number[];
  length: number | null;
  width: number | null;
  pixel_dimensions: { length_px: number; width_px: number };
  distance_mm: number | null;
  unit: Unit;
  status: LiveStatus;
  ppm: number | null;
  accuracy_margin_mm?: number | null;
  packaging?: PackagingRecommendation;
}

export interface LiveFrameResponse {
  frame_id?: number | null;
  objects: LiveTrackedObject[];
  model_filename: string;
  model_path: string;
  detection_source: string;
  depth_model: string | null;
  distance_error?: string | null;
  ppm: number | null;
  calibration_source: string;
  calibration_locked: boolean;
  marker_corners: number[][] | null;
  homography: number[][] | null;
  latency_ms: number;
  frame_width: number;
  frame_height: number;
  raw_pixel_dimensions: { length_px: number; width_px: number } | null;
  background_filtered_base64?: string | null;
  noise_reduced_base64?: string | null;
  error?: string;
}

export interface InspectionHistoryRecord {
  id: number;
  timestamp: string;
  object_class: string;
  length: number;
  width: number;
  unit: Unit;
  status: Status;
}

export interface HealthResponse {
  api_ready: boolean;
  model_ready: boolean;
  model_source: string;
  detail: string;
}

export interface Tolerance {
  neg_tol: number;
  pos_tol: number;
}

export interface InspectionSettings {
  unit: Unit;
  modelChoice: ModelChoice;
  estimateDistance: boolean;
  calibrationMode: CalibrationMode;
  manualPpm: number;
  calibrationMultiplier: number;
  objectHeightMm: number;
  cameraDistanceMm: number;
  markerSizeMm: number;
  confidence: number;
  nominalLength: number;
  nominalWidth: number;
  lengthTolerance: Tolerance;
  widthTolerance: Tolerance;
  operationMode: OperationMode;
  backgroundFilterMode: BackgroundFilterMode;
  includePreviews: boolean;
  packagingClearanceMm: number;
}

export interface SessionInspectionRecord {
  timestamp: string;
  object_class: string;
  length: number;
  width: number;
  unit: Unit;
  precision_margin_mm: number | null;
  deformation_status: string;
  packaging_tier: string;
  packaging_dimensions: string;
}
