import type {
  HealthResponse,
  InspectionHistoryRecord,
  InspectionSettings,
  MeasurementResponse,
} from "./types";

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

function appendSettings(form: FormData, settings: InspectionSettings): void {
  form.append("calibration_mode", settings.calibrationMode);
  form.append("model_mode", settings.modelMode);
  form.append("manual_ppm", String(settings.manualPpm));
  form.append("marker_size_mm", String(settings.markerSizeMm));
  form.append("unit", settings.unit);
  form.append("conf_threshold", String(settings.confidence));
  form.append("denoise_method", "bilateral");
  form.append("nominal_length", String(settings.nominalLength));
  form.append("nominal_width", String(settings.nominalWidth));
  if (settings.checkHeight) {
    form.append("nominal_height", String(settings.nominalHeight));
  }
  form.append("length_neg_tol", String(settings.lengthTolerance.neg_tol));
  form.append("length_pos_tol", String(settings.lengthTolerance.pos_tol));
  form.append("width_neg_tol", String(settings.widthTolerance.neg_tol));
  form.append("width_pos_tol", String(settings.widthTolerance.pos_tol));
  form.append("height_neg_tol", String(settings.heightTolerance.neg_tol));
  form.append("height_pos_tol", String(settings.heightTolerance.pos_tol));
}

function settingsQuery(settings: InspectionSettings): string {
  const params = new URLSearchParams();
  params.set("calibration_mode", settings.calibrationMode);
  params.set("model_mode", settings.modelMode);
  params.set("manual_ppm", String(settings.manualPpm));
  params.set("marker_size_mm", String(settings.markerSizeMm));
  params.set("unit", settings.unit);
  params.set("conf_threshold", String(settings.confidence));
  params.set("denoise_method", "bilateral");
  params.set("nominal_length", String(settings.nominalLength));
  params.set("nominal_width", String(settings.nominalWidth));
  if (settings.checkHeight) {
    params.set("nominal_height", String(settings.nominalHeight));
  }
  params.set("length_neg_tol", String(settings.lengthTolerance.neg_tol));
  params.set("length_pos_tol", String(settings.lengthTolerance.pos_tol));
  params.set("width_neg_tol", String(settings.widthTolerance.neg_tol));
  params.set("width_pos_tol", String(settings.widthTolerance.pos_tol));
  params.set("height_neg_tol", String(settings.heightTolerance.neg_tol));
  params.set("height_pos_tol", String(settings.heightTolerance.pos_tol));
  return params.toString();
}

export async function fetchHealth(): Promise<HealthResponse> {
  return readJson<HealthResponse>(await fetch("/api/health"));
}

export async function fetchHistory(): Promise<InspectionHistoryRecord[]> {
  return readJson<InspectionHistoryRecord[]>(await fetch("/api/history"));
}

export async function measureImage(
  image: File,
  settings: InspectionSettings,
): Promise<MeasurementResponse> {
  const form = new FormData();
  form.append("image", image);
  appendSettings(form, settings);
  return readJson<MeasurementResponse>(
    await fetch("/api/measure", { method: "POST", body: form }),
  );
}

export async function runSample(
  settings: InspectionSettings,
): Promise<MeasurementResponse> {
  return readJson<MeasurementResponse>(
    await fetch(`/api/sample?${settingsQuery(settings)}`),
  );
}

export async function saveHistory(
  records: Omit<InspectionHistoryRecord, "id">[],
): Promise<InspectionHistoryRecord[]> {
  return readJson<InspectionHistoryRecord[]>(
    await fetch("/api/history", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records }),
    }),
  );
}
