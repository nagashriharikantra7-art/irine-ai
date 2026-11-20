export type Unit = "mm" | "cm";
export type Status = "PASS" | "FAIL";
export type CalibrationMode = "aruco" | "manual";
export type ModelMode = "universal" | "custom";

export interface DimensionTolerance {
  lower_limit: number;
  upper_limit: number;
  deviation: number;
  status: Status;
}

export interface ToleranceResult {
  dimensions: Record<string, DimensionTolerance>;
  overall_status: Status;
  unmeasured_dimensions?: string[];
}

export interface MeasurementObject {
  class_id: number;
  class_name: string;
  confidence: number;
  pixel_dimensions: { length_px: number; width_px: number };
  dimensions: {
    length: number;
    width: number;
    height: number | null;
    unit: Unit;
  };
  center: number[];
  box_points: number[][];
  polygon: number[][];
  tolerance: ToleranceResult;
  status: Status;
}

export interface MeasurementResponse {
  objects: MeasurementObject[];
  overall_status: Status;
  calibration: {
    ppm: number;
    source: string;
    marker_corners: number[][] | null;
  };
  latency_ms: number;
  original_image_base64: string;
  annotated_image_base64: string;
}

export interface LiveTrackedObject {
  track_id: number;
  class_name: string;
  confidence: number;
  box_points: number[][];
  bbox: number[];
  center: number[];
  length: number;
  width: number;
  height: number | null;
  unit: Unit;
  status: Status;
  ppm: number;
}

export interface LiveFrameResponse {
  objects: LiveTrackedObject[];
  ppm: number;
  calibration_source: string;
  marker_corners: number[][] | null;
  latency_ms: number;
  fps?: number;
  frame_width: number;
  frame_height: number;
  error?: string;
}

export interface InspectionHistoryRecord {
  id: number;
  timestamp: string;
  object_class: string;
  length: number;
  width: number;
  height: number | null;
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
  calibrationMode: CalibrationMode;
  modelMode: ModelMode;
  manualPpm: number;
  markerSizeMm: number;
  confidence: number;
  nominalLength: number;
  nominalWidth: number;
  nominalHeight: number;
  checkHeight: boolean;
  lengthTolerance: Tolerance;
  widthTolerance: Tolerance;
  heightTolerance: Tolerance;
}
