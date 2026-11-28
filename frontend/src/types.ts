export type Unit = "mm" | "cm";
export type Status = "PASS" | "FAIL";
export type LiveStatus = Status | "UNCALIBRATED";
export type CalibrationMode = "aruco" | "auto" | "manual";
export type ModelChoice = "pretrained" | "custom";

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
  accuracy_margin_mm?: number | null;
  pixel_dimensions: { length_px: number; width_px: number };
  distance_mm: number | null;
  unit: Unit;
  status: LiveStatus;
  ppm: number | null;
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
}
