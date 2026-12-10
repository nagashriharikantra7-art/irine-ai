import {
  Activity,
  AlertCircle,
  ArrowDownToLine,
  ChevronDown,
  CircleHelp,
  Clock3,
  Cloud,
  FileImage,
  Gauge,
  History,
  ImagePlus,
  Layers3,
  LoaderCircle,
  LockKeyhole,
  Play,
  Ruler,
  ScanLine,
  Settings2,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Webcam,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import {
  fetchHealth,
  fetchHistory,
  measureImage,
  runSample,
  saveHistory,
  uploadBackgroundReference,
  exportSession,
} from "./api";
import type {
  HealthResponse,
  InspectionHistoryRecord,
  InspectionSettings,
  LiveFrameResponse,
  MeasurementResponse,
  OperationMode,
  SessionInspectionRecord,
  Unit,
} from "./types";

const initialSettings: InspectionSettings = {
  unit: "mm",
  modelChoice: "pretrained",
  estimateDistance: false,
  calibrationMode: "aruco",
  manualPpm: 5,
  calibrationMultiplier: 1,
  objectHeightMm: 0,
  cameraDistanceMm: 400,
  markerSizeMm: 50,
  confidence: 0.15,
  nominalLength: 100,
  nominalWidth: 50,
  lengthTolerance: { neg_tol: 2, pos_tol: 2 },
  widthTolerance: { neg_tol: 2, pos_tol: 2 },
  operationMode: "standard",
  backgroundFilterMode: "off",
  includePreviews: false,
  packagingClearanceMm: 10,
};

function formatValue(value: number | null | undefined, unit: Unit): string {
  return value == null ? "N/A" : `${value.toFixed(2)} ${unit}`;
}

function formatClassName(value: string | null | undefined): string {
  const words = (value ?? "object")
    .trim()
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .toLowerCase();
  return words.replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}

function formatCalibrationSource(
  value: string,
  cameraDistanceMm = 400,
): string {
  if (value.startsWith("aruco")) return "ArUco";
  if (value === "manual") return "Manual";
  if (value === "focal_estimated") {
    return `Estimated (${Math.round(cameraDistanceMm)} mm dist)`;
  }
  return "Needed (ArUco / Manual)";
}

function downloadCsv(rows: InspectionHistoryRecord[]): void {
  const columns = [
    "timestamp",
    "object_class",
    "length",
    "width",
    "unit",
    "status",
  ] as const;
  const escape = (value: string | number | null) =>
    `"${String(value ?? "").replaceAll('"', '""')}"`;
  const csv = [
    columns.join(","),
    ...rows.map((row) => columns.map((column) => escape(row[column])).join(",")),
  ].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download =   "irine-ai-history.csv";
  link.click();
  URL.revokeObjectURL(url);
}

function drawLiveHud(
  canvas: HTMLCanvasElement,
  frame: LiveFrameResponse | null,
  cameraDistanceMm: number,
  operationMode: OperationMode,
  clearanceMm: number,
): void {
  const context = canvas.getContext("2d");
  if (!context) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!frame || !frame.frame_width || !frame.frame_height) return;

  const scaleX = canvas.width / frame.frame_width;
  const scaleY = canvas.height / frame.frame_height;
  context.save();
  context.setTransform(scaleX, 0, 0, scaleY, 0, 0);

  const calibrationLabel = formatCalibrationSource(
    frame.calibration_source,
    cameraDistanceMm,
  );
  const statusLine =
    `Irine AI · ${frame.model_filename} · Calib: ${calibrationLabel} · ${frame.latency_ms.toFixed(0)} ms`;
  let statusFontSize = 11;
  context.font = `600 ${statusFontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  while (
    statusFontSize > 7 &&
    context.measureText(statusLine).width > frame.frame_width - 24
  ) {
    statusFontSize -= 0.5;
    context.font = `600 ${statusFontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  }
  const statusWidth = Math.min(
    frame.frame_width - 16,
    context.measureText(statusLine).width + 20,
  );
  context.fillStyle = "rgba(7,16,23,0.88)";
  context.beginPath();
  context.roundRect(8, 8, statusWidth, 24, 6);
  context.fill();
  context.strokeStyle = frame.calibration_locked
    ? "rgba(183,243,74,0.45)"
    : "rgba(251,191,36,0.45)";
  context.lineWidth = 1;
  context.beginPath();
  context.roundRect(8, 8, statusWidth, 24, 6);
  context.stroke();
  context.fillStyle = "#f4f7fa";
  context.textBaseline = "middle";
  context.font = `600 ${statusFontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  context.fillText(statusLine, 18, 20, frame.frame_width - 28);

  const palette = [
    "#00e6ff", "#34d399", "#fbbf24", "#a78bfa", "#38bdf8",
    "#2dd4bf", "#c084fc", "#facc15", "#22d3ee", "#4ade80",
  ];
  const placedPills: Array<{ x: number; y: number; w: number; h: number }> = [
    { x: 8, y: 8, w: statusWidth, h: 24 },
  ];

  const overlapsPlaced = (x: number, y: number, w: number, h: number) =>
    placedPills.some(
      (rect) =>
        x < rect.x + rect.w + 4 &&
        x + w + 4 > rect.x &&
        y < rect.y + rect.h + 4 &&
        y + h + 4 > rect.y,
    );

  for (const object of frame.objects) {
    const color = palette[Math.abs(object.track_id) % palette.length];
    const points = object.box_points;
    if (points.length !== 4) continue;

    const [left, top, right, bottom] = object.bbox;
    if (operationMode === "packaging") {
      const paddingPx = (object.ppm ?? 0) * clearanceMm;
      context.strokeStyle = "rgba(183,243,74,0.9)";
      context.lineWidth = 1.5;
      context.setLineDash([7, 5]);
      context.strokeRect(left - paddingPx, top - paddingPx, right - left + 2 * paddingPx, bottom - top + 2 * paddingPx);
      context.setLineDash([]);
    }
    const analysis = object.deformation;
    if (operationMode === "deformation" && analysis && (analysis.status === "Possible Deformation" || analysis.status === "Deformation Detected") && object.polygon.length >= 3) {
      context.strokeStyle = "#fb7185"; context.lineWidth = 3; context.beginPath();
      object.polygon.forEach(([x, y], index) => index === 0 ? context.moveTo(x, y) : context.lineTo(x, y));
      context.closePath(); context.stroke();
      analysis.defect_points.forEach((point) => { context.beginPath(); context.arc(point.x, point.y, 4, 0, Math.PI * 2); context.fillStyle = "#fb7185"; context.fill(); });
    }

    const [centerX, centerY] = object.center;

    // Callout: object name | length x breadth | accuracy ± value unit
    const className = formatClassName(object.class_name);
    const marginMm = object.accuracy_margin_mm ?? 0.5;
    const marginText =
      object.unit === "cm"
        ? `± ${(marginMm / 10).toFixed(2)} cm`
        : `± ${marginMm.toFixed(1)} mm`;
    const label =
      object.length == null || object.width == null
        ? `${className} | CALIBRATION NEEDED`
        : `${className} | ${object.length.toFixed(1)} × ${object.width.toFixed(1)} ${object.unit} | ${marginText}`;
    let labelFontSize = 13;
    context.font = `700 ${labelFontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    while (
      labelFontSize > 8 &&
      context.measureText(label).width + 20 > frame.frame_width - 8
    ) {
      labelFontSize -= 0.5;
      context.font = `700 ${labelFontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    }
    const pillWidth = Math.min(frame.frame_width - 8, context.measureText(label).width + 20);
    const pillHeight = 28;
    const pillX = Math.max(4, Math.min(left, frame.frame_width - pillWidth - 4));
    let pillY =
      top - pillHeight - 10 >= 28
        ? top - pillHeight - 10
        : Math.min(bottom + 8, frame.frame_height - pillHeight - 4);
    let attempts = 0;
    while (overlapsPlaced(pillX, pillY, pillWidth, pillHeight) && attempts < 6) {
      const shiftedUp = pillY - (pillHeight + 6);
      if (shiftedUp >= 28) {
        pillY = shiftedUp;
      } else {
        pillY = Math.min(frame.frame_height - pillHeight - 4, pillY + pillHeight + 6);
      }
      attempts += 1;
    }
    placedPills.push({ x: pillX, y: pillY, w: pillWidth, h: pillHeight });

    // Crisp leader line from glowing center dot to pill edge
    const leaderTargetX = Math.max(pillX + 10, Math.min(centerX, pillX + pillWidth - 10));
    const leaderTargetY = pillY + pillHeight / 2 < centerY ? pillY + pillHeight : pillY;
    context.beginPath();
    context.moveTo(centerX, centerY);
    context.lineTo(leaderTargetX, leaderTargetY);
    context.strokeStyle = "rgba(8,10,16,0.8)";
    context.lineWidth = 4;
    context.stroke();
    context.beginPath();
    context.moveTo(centerX, centerY);
    context.lineTo(leaderTargetX, leaderTargetY);
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.stroke();

    // Pill fill (clean metrology accent colors, no alarming red FAIL)
    const pillFill =
      object.length == null || object.width == null ? "#fbbf24" : color;
    context.fillStyle = pillFill;
    context.beginPath();
    context.roundRect(pillX, pillY, pillWidth, pillHeight, 6);
    context.fill();
    context.strokeStyle = "rgba(240,248,255,0.75)";
    context.lineWidth = 1;
    context.beginPath();
    context.roundRect(pillX, pillY, pillWidth, pillHeight, 6);
    context.stroke();
    context.fillStyle = "#0a1014";
    context.textBaseline = "middle";
    context.font = `700 ${labelFontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    context.fillText(label, pillX + 10, pillY + pillHeight / 2);
  }

  context.restore();
}
export default function App() {
  const [settings, setSettings] = useState(initialSettings);
  const [inputMode, setInputMode] = useState<"upload" | "webcam">("upload");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [result, setResult] = useState<MeasurementResponse | null>(null);
  const [history, setHistory] = useState<InspectionHistoryRecord[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [baselineRevision, setBaselineRevision] = useState(0);
  const [livePreviewMode, setLivePreviewMode] = useState<"annotated" | "background_filtered" | "noise_reduced">("annotated");
  const [livePreviewImages, setLivePreviewImages] = useState<{ background?: string | null; noise?: string | null }>({});
  const [sessionLog, setSessionLog] = useState<SessionInspectionRecord[]>([]);
  const [liveFrame, setLiveFrame] = useState<LiveFrameResponse | null>(null);
  const [exporting, setExporting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [cameraError, setCameraError] = useState("");
  const [liveStatus, setLiveStatus] = useState("Connecting to live tracker…");
  const [stream, setStream] = useState<MediaStream | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const liveFrameRef = useRef<LiveFrameResponse | null>(null);
  const inFlightRef = useRef(false);
  const frameIdRef = useRef(0);
  const pendingFrameIdRef = useRef<number | null>(null);
  const lastDetectedFrameRef = useRef<{
    frame: LiveFrameResponse;
    timestamp: number;
  } | null>(null);

  const previewUrl = useMemo(
    () => (imageFile ? URL.createObjectURL(imageFile) : null),
    [imageFile],
  );

  useEffect(() => {
    if (!previewUrl) return;
    return () => URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  useEffect(() => {
    void fetchHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
    void refreshHistory();
  }, []);

  useEffect(() => {
    if (inputMode !== "webcam") {
      stream?.getTracks().forEach((track) => track.stop());
      setStream(null);
      return;
    }
    let active = true;
    let openedStream: MediaStream | null = null;
    setCameraError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("This browser does not support webcam capture.");
      return;
    }
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: "environment" }, audio: false })
      .then((cameraStream) => {
        if (!active) {
          cameraStream.getTracks().forEach((track) => track.stop());
          return;
        }
        openedStream = cameraStream;
        setStream(cameraStream);
      })
      .catch((cause: unknown) => {
        if (active) {
          setCameraError(
            cause instanceof Error ? cause.message : "Unable to access webcam.",
          );
        }
      });
    return () => {
      active = false;
      openedStream?.getTracks().forEach((track) => track.stop());
    };
  }, [inputMode]);

  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
    }
  }, [stream]);

  useEffect(() => {
    if (inputMode !== "webcam" || !stream) {
      setLiveStatus("Live tracking is off");
      liveFrameRef.current = null;
      lastDetectedFrameRef.current = null;
      pendingFrameIdRef.current = null;
      inFlightRef.current = false;
      return;
    }

    const video = videoRef.current;
    const overlayCanvas = overlayCanvasRef.current;
    const captureCanvas = canvasRef.current;
    if (!video || !overlayCanvas || !captureCanvas) return;

    const query = new URLSearchParams({
      model_choice: settings.modelChoice,
      estimate_distance: String(settings.estimateDistance),
      calibration_mode: settings.calibrationMode,
      manual_ppm: String(settings.manualPpm),
      calibration_multiplier: String(settings.calibrationMultiplier),
      object_height_mm: String(settings.objectHeightMm),
      camera_distance_mm: String(settings.cameraDistanceMm),
      marker_size_mm: String(settings.markerSizeMm),
      unit: settings.unit,
      conf_threshold: String(settings.confidence),
      denoise_method: "none",
      nominal_length: String(settings.nominalLength),
      nominal_width: String(settings.nominalWidth),
      length_neg_tol: String(settings.lengthTolerance.neg_tol),
      length_pos_tol: String(settings.lengthTolerance.pos_tol),
      width_neg_tol: String(settings.widthTolerance.neg_tol),
      width_pos_tol: String(settings.widthTolerance.pos_tol),
      background_filter_mode: settings.backgroundFilterMode,
      include_previews: String(settings.includePreviews),
      packaging_clearance_mm: String(settings.packagingClearanceMm),
      baseline_revision: String(baselineRevision),
    });

    const socketProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(
      `${socketProtocol}//${window.location.host}/ws/live?${query.toString()}`,
    );
    socket.binaryType = "arraybuffer";
    let active = true;
    let animationFrame = 0;
    let lastSentAt = 0;
    let lastCompletedAt = 0;
    let lastReceivedFrameId = 0;

    setLiveStatus("Connecting to live tracker…");
    liveFrameRef.current = null;
    lastDetectedFrameRef.current = null;
    pendingFrameIdRef.current = null;
    inFlightRef.current = false;
    socket.onopen = () => {
      if (active) setLiveStatus("Live tracking · awaiting detections");
    };
    socket.onmessage = (event: MessageEvent<string>) => {
      if (!active) return;
      let response: LiveFrameResponse;
      try {
        response = JSON.parse(event.data) as LiveFrameResponse;
      } catch {
        inFlightRef.current = false;
        pendingFrameIdRef.current = null;
        lastCompletedAt = performance.now();
        setLiveStatus("Tracker returned an invalid frame response");
        return;
      }
      if (
        response.frame_id == null ||
        response.frame_id !== pendingFrameIdRef.current ||
        response.frame_id <= lastReceivedFrameId
      ) {
        return;
      }
      lastReceivedFrameId = response.frame_id;
      pendingFrameIdRef.current = null;
      inFlightRef.current = false;
      lastCompletedAt = performance.now();
      if (response.error) {
        setLiveStatus(`Tracker error: ${response.error}`);
        return;
      }
      const receivedAt = performance.now();
      let overlayFrame = response;
      if (response.objects.length > 0) {
        lastDetectedFrameRef.current = { frame: response, timestamp: receivedAt };
      } else {
        const previous = lastDetectedFrameRef.current;
        if (
          previous &&
          receivedAt - previous.timestamp <= 350 &&
          previous.frame.frame_width === response.frame_width &&
          previous.frame.frame_height === response.frame_height
        ) {
          overlayFrame = { ...response, objects: previous.frame.objects };
        } else {
          lastDetectedFrameRef.current = null;
        }
      }
      liveFrameRef.current = overlayFrame;
      setLiveFrame(overlayFrame);
      setLivePreviewImages({
        background: response.background_filtered_base64,
        noise: response.noise_reduced_base64,
      });
      const distanceStatus = response.distance_error
        ? ` · Distance unavailable: ${response.distance_error}`
        : response.depth_model
          ? ` · ${response.depth_model}`
          : "";
      setLiveStatus(
        `${response.objects.length} tracked · ${response.detection_source} · ${response.model_path} · ${response.latency_ms.toFixed(0)} ms${distanceStatus}`,
      );
    };
    socket.onerror = () => {
      if (!active) return;
      inFlightRef.current = false;
      pendingFrameIdRef.current = null;
      setLiveStatus("Live tracker connection failed");
    };
    socket.onclose = () => {
      if (!active) return;
      inFlightRef.current = false;
      pendingFrameIdRef.current = null;
      setLiveStatus("Live tracker disconnected");
    };

    const drawAndSend = (timestamp: number) => {
      if (!active) return;
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        if (overlayCanvas.width !== video.videoWidth || overlayCanvas.height !== video.videoHeight) {
          overlayCanvas.width = video.videoWidth;
          overlayCanvas.height = video.videoHeight;
        }
        drawLiveHud(overlayCanvas, liveFrameRef.current, settings.cameraDistanceMm, settings.operationMode, settings.packagingClearanceMm);

        if (inFlightRef.current && timestamp - lastSentAt > 5000) {
          inFlightRef.current = false;
          pendingFrameIdRef.current = null;
          lastCompletedAt = timestamp;
        }
        if (
          socket.readyState === WebSocket.OPEN &&
          !inFlightRef.current &&
          timestamp - lastCompletedAt >= 40
        ) {
          const targetWidth = Math.min(640, video.videoWidth);
          const targetHeight = Math.round(
            (video.videoHeight * targetWidth) / video.videoWidth,
          );
          captureCanvas.width = targetWidth;
          captureCanvas.height = targetHeight;
          captureCanvas.getContext("2d")?.drawImage(
            video,
            0,
            0,
            targetWidth,
            targetHeight,
          );
          inFlightRef.current = true;
          const frameId = frameIdRef.current + 1;
          frameIdRef.current = frameId;
          pendingFrameIdRef.current = frameId;
          lastSentAt = timestamp;
          captureCanvas.toBlob(
            (blob) => {
              if (!active || socket.readyState !== WebSocket.OPEN) {
                if (pendingFrameIdRef.current === frameId) {
                  pendingFrameIdRef.current = null;
                  inFlightRef.current = false;
                }
                return;
              }
              if (!blob) {
                pendingFrameIdRef.current = null;
                inFlightRef.current = false;
                setLiveStatus("Camera frame capture failed");
                return;
              }
              void blob.arrayBuffer().then((buffer) => {
                if (active && socket.readyState === WebSocket.OPEN) {
                  const packet = new Uint8Array(buffer.byteLength + 12);
                  packet.set([0x49, 0x52, 0x4e, 0x45], 0);
                  const dataView = new DataView(packet.buffer);
                  dataView.setUint32(
                    4,
                    Math.floor(frameId / 0x1_0000_0000),
                    false,
                  );
                  dataView.setUint32(8, frameId % 0x1_0000_0000, false);
                  packet.set(new Uint8Array(buffer), 12);
                  socket.send(packet);
                } else if (pendingFrameIdRef.current === frameId) {
                  pendingFrameIdRef.current = null;
                  inFlightRef.current = false;
                }
              }).catch((cause: unknown) => {
                if (!active) return;
                if (pendingFrameIdRef.current === frameId) {
                  pendingFrameIdRef.current = null;
                  inFlightRef.current = false;
                }
                setLiveStatus(
                  cause instanceof Error
                    ? `Unable to prepare camera frame: ${cause.message}`
                    : "Unable to prepare camera frame",
                );
              });
            },
            "image/jpeg",
            0.72,
          );
        }
      }
      animationFrame = window.requestAnimationFrame(drawAndSend);
    };
    animationFrame = window.requestAnimationFrame(drawAndSend);

    return () => {
      active = false;
      window.cancelAnimationFrame(animationFrame);
      inFlightRef.current = false;
      pendingFrameIdRef.current = null;
      lastDetectedFrameRef.current = null;
      socket.close();
    };
  }, [inputMode, stream, settings, baselineRevision]);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await fetchHistory());
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to load history.");
    }
  }, []);

  function updateSetting<K extends keyof InspectionSettings>(
    key: K,
    value: InspectionSettings[K],
  ) {
    setSettings((current) => ({ ...current, [key]: value }));
  }

  function changeUnit(unit: Unit) {
    if (unit === settings.unit) return;
    const factor = unit === "cm" ? 0.1 : 10;
    setSettings((current) => ({
      ...current,
      unit,
      nominalLength: current.nominalLength * factor,
      nominalWidth: current.nominalWidth * factor,
      lengthTolerance: {
        neg_tol: current.lengthTolerance.neg_tol * factor,
        pos_tol: current.lengthTolerance.pos_tol * factor,
      },
      widthTolerance: {
        neg_tol: current.widthTolerance.neg_tol * factor,
        pos_tol: current.widthTolerance.pos_tol * factor,
      },
    }));
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    if (file) {
      setImageFile(file);
      setError("");
      setResult(null);
    }
  }

  async function handleCapture() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || !video.videoWidth || !video.videoHeight) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d")?.drawImage(video, 0, 0);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.92),
    );
    if (blob) {
      setImageFile(new File([blob], `webcam-${Date.now()}.jpg`, { type: "image/jpeg" }));
      setError("");
      setResult(null);
    }
  }

  async function handleCaptureBareDesk() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || !video.videoWidth || !video.videoHeight) {
      setError("Start the webcam before capturing a bare-desk reference.");
      return;
    }
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext("2d")?.drawImage(video, 0, 0);
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
    if (!blob) { setError("Unable to capture the bare-desk frame."); return; }
    try { await uploadBackgroundReference(blob); setError(""); }
    catch (cause) { setError(cause instanceof Error ? cause.message : "Unable to save background reference."); }
  }

  async function handleMeasure(event?: FormEvent) {
    event?.preventDefault();
    if (!imageFile) {
      setError("Choose an image or capture a webcam frame first.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      setResult(await measureImage(imageFile, settings));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Measurement failed.");
    } finally {
      setBusy(false);
    }
  }

  async function handleSample() {
    setBusy(true);
    setError("");
    try {
      setResult(await runSample(settings));
      setImageFile(null);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Sample run failed.");
    } finally {
      setBusy(false);
    }
  }

  async function handleSave() {
    if (!result?.objects.length) return;
    setSaving(true);
    setError("");
    try {
      const timestamp = new Date().toISOString();
      await saveHistory(
        result.objects.map((object) => ({
          timestamp,
          object_class: object.class_name,
          length: object.dimensions.length,
          width: object.dimensions.width,
          unit: object.dimensions.unit,
          status: object.status,
        })),
      );
      await refreshHistory();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to save inspection.");
    } finally {
      setSaving(false);
    }
  }

  function logCurrentMeasurement() {
    const objects = result?.objects.map((object) => ({
      object_class: object.class_name, length: object.dimensions.length, width: object.dimensions.width,
      unit: object.dimensions.unit, precision_margin_mm: object.accuracy_margin_mm ?? null,
      deformation_status: "Unable to Determine", packaging_tier: object.packaging?.box_tier ?? "",
      packaging_dimensions: object.packaging ? `${object.packaging.recommended_internal_dimensions.length.toFixed(1)} × ${object.packaging.recommended_internal_dimensions.breadth.toFixed(1)} ${object.dimensions.unit}` : "",
    })) ?? liveFrame?.objects.filter((object) => object.length != null && object.width != null).map((object) => ({
      object_class: object.class_name, length: object.length!, width: object.width!, unit: object.unit,
      precision_margin_mm: object.accuracy_margin_mm ?? null, deformation_status: object.deformation?.status ?? "Unable to Determine",
      packaging_tier: object.packaging?.box_tier ?? "", packaging_dimensions: object.packaging ? `${object.packaging.recommended_internal_dimensions.length.toFixed(1)} × ${object.packaging.recommended_internal_dimensions.breadth.toFixed(1)} ${object.unit}` : "",
    })) ?? [];
    if (!objects.length) return;
    const timestamp = new Date().toISOString();
    setSessionLog((current) => [...current, ...objects.map((object) => ({ timestamp, ...object }))]);
  }

  async function handleSessionExport(format: "csv" | "pdf") {
    if (!sessionLog.length) return;
    setExporting(true);
    setError("");
    try {
      const blob = await exportSession(format, sessionLog);
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `irine-ai-session.${format}`;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (cause) {
      if (format === "pdf") {
        try {
          const fallback = await exportSession("csv", sessionLog);
          const url = URL.createObjectURL(fallback);
          const link = document.createElement("a");
          link.href = url;
          link.download = "irine-ai-session.csv";
          link.click();
          window.setTimeout(() => URL.revokeObjectURL(url), 1000);
          setError("PDF export is unavailable; downloaded the session as CSV instead.");
        } catch (fallbackCause) {
          setError(fallbackCause instanceof Error ? fallbackCause.message : "PDF and CSV export failed.");
        }
      } else {
        setError(cause instanceof Error ? cause.message : "Unable to export CSV.");
      }
    }
    finally { setExporting(false); }
  }

  return (
    <div className="min-h-screen bg-ink text-slate-100">
      <header className="border-b border-white/10 bg-[#111c25]">
        <div className="mx-auto flex max-w-[1600px] items-center justify-between px-5 py-4 lg:px-8">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent text-ink">
              <ScanLine size={22} strokeWidth={2.5} />
            </div>
            <div>
              <div className="font-semibold tracking-tight text-white">
                Irine<span className="text-accent"> AI</span>
              </div>
              <div className="text-xs text-slate-400">DIMENSIONAL INSPECTION</div>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3 py-1.5 text-xs text-slate-300 sm:flex">
              <span
                className={`h-2 w-2 rounded-full ${health?.api_ready ? "bg-accent shadow-[0_0_10px_#b7f34a]" : "bg-rose-400"}`}
              />
              {health?.api_ready ? "API CONNECTED" : "API OFFLINE"}
            </div>
            <div className="flex h-9 w-9 items-center justify-center rounded-full border border-white/10 bg-panel text-slate-300">
              <LockKeyhole size={15} />
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-[1600px] gap-6 px-4 py-6 lg:grid-cols-[310px_minmax(0,1fr)] lg:px-8">
        <aside className="space-y-5">
          <section className="panel-card p-5">
            <div className="mb-5 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Settings2 size={16} className="text-accent" />
                Inspection setup
              </div>
              <SlidersHorizontal size={16} className="text-slate-500" />
            </div>

            <div className="space-y-5">
              <div>
                <label className="field-label">Operation mode</label>
                <select className="field-input" value={settings.operationMode} onChange={(event) => {
                  const mode = event.target.value as OperationMode;
                  setSettings((current) => ({ ...current, operationMode: mode, includePreviews: mode === "background" }));
                }}>
                  <option value="standard">Standard 2D Measurement</option>
                  <option value="background">Background Noise Filtering</option>
                  <option value="deformation">Real-Time Deformation Detection</option>
                  <option value="packaging">AI Smart Packaging Mode</option>
                </select>
              </div>
              {settings.operationMode === "background" && <div className="space-y-3 rounded-lg border border-white/10 bg-white/[0.03] p-3">
                <div>
                  <label className="field-label">Filter mode</label>
                  <select className="field-input" value={settings.backgroundFilterMode} onChange={(event) => updateSetting("backgroundFilterMode", event.target.value as InspectionSettings["backgroundFilterMode"])}>
                    <option value="off">Off</option><option value="workspace_roi">Workspace ROI</option><option value="desk_subtraction">Bare Desk Subtraction</option>
                  </select>
                </div>
                {settings.backgroundFilterMode === "desk_subtraction" && <button type="button" onClick={() => void handleCaptureBareDesk()} disabled={!stream} className="btn-secondary w-full py-2 text-xs">Capture Bare Desk</button>}
                <div>
                  <label className="field-label">Viewport preview</label>
                  <select className="field-input" value={livePreviewMode} onChange={(event) => setLivePreviewMode(event.target.value as typeof livePreviewMode)}>
                    <option value="annotated">Annotated</option><option value="background_filtered">Background-Filtered</option><option value="noise_reduced">Noise-Reduced</option>
                  </select>
                </div>
              </div>}
              {settings.operationMode === "deformation" && <button type="button" onClick={() => setBaselineRevision((value) => value + 1)} className="btn-secondary w-full text-xs">Lock Reference Baseline</button>}
              {settings.operationMode === "packaging" && <NumberField label="Clearance Padding" suffix="mm" value={settings.packagingClearanceMm} min={0} max={200} onChange={(value) => updateSetting("packagingClearanceMm", value)} />}
              <div>
                <label className="field-label">Segmentation model</label>
                <select
                  className="field-input"
                  value={settings.modelChoice}
                  onChange={(event) =>
                    updateSetting(
                      "modelChoice",
                      event.target.value as InspectionSettings["modelChoice"],
                    )
                  }
                >
                  <option value="pretrained">
                    Pretrained YOLO26n-Seg (COCO labels)
                  </option>
                  <option value="custom">Custom best.pt</option>
                </select>
              </div>
              <div>
                <label className="field-label">Measurement unit</label>
                <div className="grid grid-cols-2 rounded-lg bg-ink p-1">
                  {(["mm", "cm"] as const).map((unit) => (
                    <button
                      key={unit}
                      className={`rounded-md px-3 py-2 text-sm font-medium transition ${settings.unit === unit ? "bg-accent text-ink" : "text-slate-400 hover:text-white"}`}
                      onClick={() => changeUnit(unit)}
                      type="button"
                    >
                      {unit}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="field-label">Calibration method</label>
                <div className="relative">
                  <select
                    className="field-input appearance-none pr-9"
                    value={settings.calibrationMode}
                    onChange={(event) =>
                      updateSetting(
                        "calibrationMode",
                        event.target.value as InspectionSettings["calibrationMode"],
                      )
                    }
                  >
                    <option value="aruco">ArUco Marker</option>
                    <option value="auto">Auto Depth / Camera Focal Scale</option>
                    <option value="manual">Manual Scale (px/mm)</option>
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-3 top-3 text-slate-500" size={15} />
                </div>
                {settings.calibrationMode === "aruco" ? (
                  <NumberField
                    label="Marker size"
                    suffix="mm"
                    value={settings.markerSizeMm}
                    min={1}
                    onChange={(value) => updateSetting("markerSizeMm", value)}
                  />
                ) : settings.calibrationMode === "manual" ? (
                  <NumberField
                    label="Pixels per millimeter"
                    suffix="px/mm"
                    value={settings.manualPpm}
                    min={0.1}
                    step={0.1}
                    onChange={(value) => updateSetting("manualPpm", value)}
                  />
                ) : (
                  <p className="mt-2 text-xs text-slate-400">
                    Uses pinhole focal scaling from camera distance when no ArUco marker is present.
                  </p>
                )}
                <div className="mt-3">
                  <div className="mb-2 flex items-center justify-between">
                    <label className="field-label mb-0">
                      Calibration multiplier
                    </label>
                    <span className="font-mono text-xs text-accent">
                      {settings.calibrationMultiplier.toFixed(3)}×
                    </span>
                  </div>
                  <input
                    className="range-control"
                    type="range"
                    min="0.5"
                    max="1.5"
                    step="0.005"
                    value={settings.calibrationMultiplier}
                    onChange={(event) =>
                      updateSetting(
                        "calibrationMultiplier",
                        Number(event.target.value),
                      )
                    }
                  />
                </div>
                <div className="mt-3 grid grid-cols-2 gap-3">
                  <NumberField
                    label="Object height"
                    suffix="mm"
                    value={settings.objectHeightMm}
                    min={0}
                    step={1}
                    onChange={(value) => updateSetting("objectHeightMm", value)}
                  />
                  <NumberField
                    label="Camera distance"
                    suffix="mm"
                    value={settings.cameraDistanceMm}
                    min={1}
                    step={10}
                    onChange={(value) =>
                      updateSetting("cameraDistanceMm", value)
                    }
                  />
                </div>
              </div>

              <label className="flex cursor-pointer items-start gap-2 rounded-lg border border-white/10 bg-white/[0.03] p-3">
                <input
                  className="mt-1 accent-lime-400"
                  type="checkbox"
                  checked={settings.estimateDistance}
                  onChange={(event) =>
                    updateSetting("estimateDistance", event.target.checked)
                  }
                />
                <span>
                  <span className="field-label mb-1 block">
                    Estimate object distance
                  </span>
                  <span className="text-xs leading-relaxed text-slate-400">
                    Approximate local depth to the visible surface; first use
                    downloads the model. Not tolerance-grade.
                  </span>
                </span>
              </label>

              <div>
                <div className="mb-2 flex items-center justify-between">
                  <label className="field-label mb-0">YOLO confidence</label>
                  <span className="font-mono text-xs text-accent">
                    {settings.confidence.toFixed(2)}
                  </span>
                </div>
                <input
                  className="range-control"
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.05"
                  value={settings.confidence}
                  onChange={(event) =>
                    updateSetting("confidence", Number(event.target.value))
                  }
                />
                <div className="mt-1 flex justify-between text-[10px] text-slate-500">
                  <span>MORE DETECTIONS</span>
                  <span>HIGHER CERTAINTY</span>
                </div>
              </div>
            </div>
          </section>

          <section className="panel-card p-4">
            <div className="flex items-start gap-3">
              <div className="rounded-lg bg-accent/10 p-2 text-accent">
                <CircleHelp size={16} />
              </div>
              <div>
                <div className="text-xs font-semibold text-slate-200">Calibration tip</div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                  Keep the ArUco marker in the same plane as the object for
                  accurate pixel-to-metric scaling.
                </p>
              </div>
            </div>
          </section>
        </aside>

        <section className="min-w-0 space-y-6">
          <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-end">
            <div>
              <div className="eyebrow">COMPUTER VISION · METROLOGY</div>
              <h1 className="mt-1 text-2xl font-semibold tracking-tight text-white sm:text-3xl">
                Irine AI · Precision Metrology
              </h1>
              <p className="mt-2 text-sm text-slate-400">
                Real-time computer vision metrology — measure physical objects with sub-millimeter precision.
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <Activity size={15} className="text-accent" />
              <span>
              {health?.model_source ?? "Segmentation model loading"}
              </span>
            </div>
          </div>

          <section className="panel-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] px-5 py-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <ImagePlus size={16} className="text-accent" />
                Image input
              </div>
              <div className="flex rounded-lg border border-white/10 bg-ink p-1">
                <button
                  type="button"
                  onClick={() => setInputMode("upload")}
                  className={`flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium ${inputMode === "upload" ? "bg-white/10 text-white" : "text-slate-500 hover:text-slate-300"}`}
                >
                  <Upload size={13} /> Upload Image
                </button>
                <button
                  type="button"
                  onClick={() => setInputMode("webcam")}
                  className={`flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium ${inputMode === "webcam" ? "bg-white/10 text-white" : "text-slate-500 hover:text-slate-300"}`}
                >
                  <Webcam size={13} /> Live Webcam
                </button>
              </div>
            </div>
            <div className={inputMode === "webcam" ? "block p-5" : "grid gap-4 p-5 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-center"}>
              <div className="min-w-0">
                {inputMode === "upload" ? (
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="flex min-h-[130px] w-full flex-col items-center justify-center rounded-xl border border-dashed border-white/15 bg-ink/60 px-5 text-center transition hover:border-accent/50 hover:bg-accent/[0.03]"
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/jpeg,image/png,image/webp"
                      className="hidden"
                      onChange={handleFileChange}
                    />
                    <FileImage size={24} className="mb-2 text-accent" />
                    <span className="text-sm font-medium text-slate-200">
                      {imageFile ? imageFile.name : "Choose an image or browse files"}
                    </span>
                    <span className="mt-1 text-xs text-slate-500">
                      JPG, PNG or WEBP · max 25 MB
                    </span>
                  </button>
                ) : (
                  <div className="relative aspect-video min-h-[180px] w-full overflow-hidden rounded-xl border border-white/10 bg-black">
                    {stream ? (
                      <video
                        ref={videoRef}
                        autoPlay
                        playsInline
                        muted
                        className="absolute inset-0 h-full w-full object-contain"
                      />
                    ) : (
                      <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 p-4 text-center text-xs text-slate-500">
                        {cameraError || "Connecting to camera…"}
                      </div>
                    )}
                    {stream && settings.operationMode === "background" && livePreviewMode !== "annotated" && (livePreviewMode === "background_filtered" ? livePreviewImages.background : livePreviewImages.noise) && <img src={`data:image/png;base64,${livePreviewMode === "background_filtered" ? livePreviewImages.background : livePreviewImages.noise}`} alt="Live preprocessing preview" className="absolute inset-0 z-[1] h-full w-full object-contain" />}
                    <canvas
                      ref={overlayCanvasRef}
                      className="pointer-events-none absolute inset-0 z-[2] h-full w-full object-contain"
                    />
                    <canvas ref={canvasRef} className="hidden" />
                    {stream && !liveFrameRef.current && (
                      <div className="absolute left-2 top-2 rounded-md border border-white/15 bg-black/70 px-2.5 py-1 font-mono text-[11px] text-white">
                        Irine AI · {liveStatus}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {inputMode === "webcam" && (
                <div className="mt-3 flex flex-wrap items-center gap-2">
                  {stream && (
                    <button
                      type="button"
                      onClick={() => void handleCapture()}
                      className="btn-secondary flex items-center gap-2 text-sm"
                    >
                      <Play size={14} />
                      Capture frame
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className={inputMode === "webcam" ? "flex w-full justify-center gap-3 px-5 pb-4" : "flex shrink-0 flex-col items-stretch gap-2 lg:w-[160px]"}>
              <button
                type="button"
                onClick={() => void handleMeasure()}
                disabled={busy || !imageFile}
                className="btn-primary flex w-full items-center justify-center gap-2"
              >
                {busy ? (
                  <LoaderCircle size={15} className="animate-spin" />
                ) : (
                  <Gauge size={15} />
                )}
                {busy ? "Analysing…" : "Measure"}
              </button>
              <button
                type="button"
                onClick={() => void handleSample()}
                disabled={busy}
                className="btn-secondary flex w-full items-center justify-center gap-2"
              >
                <Sparkles size={14} />
                Sample run
              </button>
            </div>

          {error && (
            <div className="flex items-start gap-2 border-t border-white/[0.08] px-5 py-3 text-sm text-rose-400">
              <AlertCircle size={15} className="mt-0.5 shrink-0" />
              {error}
            </div>
          )}
        </section>

        {(inputMode === "webcam" || result !== null) && <section className="panel-card space-y-4 p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-semibold text-white">{inputMode === "webcam" ? "Live inspection results" : "Session inspection results"}</h2>
            <div className="flex flex-wrap gap-2">
              <button type="button" className="btn-secondary py-1.5 text-xs" onClick={logCurrentMeasurement}>Log Measurement</button>
              <button type="button" className="btn-secondary py-1.5 text-xs" disabled={exporting || !sessionLog.length} onClick={() => void handleSessionExport("csv")}>Download CSV</button>
              <button type="button" className="btn-secondary py-1.5 text-xs" disabled={exporting || !sessionLog.length} onClick={() => void handleSessionExport("pdf")}>Download PDF</button>
            </div>
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            {(liveFrame?.objects ?? []).map((object) => <div key={object.track_id} className="rounded-xl border border-white/[0.08] bg-ink/60 p-4">
              <div className="font-semibold text-white">{formatClassName(object.class_name)} · {object.length == null || object.width == null ? "Calibration required" : `${object.length.toFixed(1)} × ${object.width.toFixed(1)} ${object.unit}`}</div>
              {settings.operationMode === "deformation" && object.deformation && <div className="mt-3 rounded-lg bg-white/[0.03] p-3 text-xs text-slate-300"><div className="font-semibold text-white">Deformation Analysis · {object.deformation.status}</div><div className="mt-1">{object.deformation.deformation_type} · Confidence {(object.deformation.confidence * 100).toFixed(0)}%</div><div className="mt-1">Reference {object.deformation.reference_dims ? `${object.deformation.reference_dims.length.toFixed(1)} × ${object.deformation.reference_dims.breadth.toFixed(1)} ${object.deformation.reference_dims.unit}` : "—"} → Current {object.deformation.current_dims ? `${object.deformation.current_dims.length.toFixed(1)} × ${object.deformation.current_dims.breadth.toFixed(1)} ${object.deformation.current_dims.unit}` : "—"}</div><div className="mt-1">ΔL {object.deformation.delta_pct?.length.toFixed(1) ?? "—"}% · ΔB {object.deformation.delta_pct?.breadth.toFixed(1) ?? "—"}%</div></div>}
              {settings.operationMode === "packaging" && object.packaging && <div className="mt-3 rounded-lg bg-white/[0.03] p-3 text-xs text-slate-300"><div className="font-semibold text-white">Smart Packaging Recommendation</div><div className="mt-1">Actual {object.packaging.actual_dimensions.length.toFixed(1)} × {object.packaging.actual_dimensions.breadth.toFixed(1)} {object.unit} · Internal {object.packaging.recommended_internal_dimensions.length.toFixed(1)} × {object.packaging.recommended_internal_dimensions.breadth.toFixed(1)} {object.unit}</div><div>{object.packaging.box_tier} · {object.packaging.shape_profile} · {object.packaging.fragility_estimate}</div><div className="mt-1">Materials: {object.packaging.protective_materials.join(", ")}</div><div>Risks: {object.packaging.risk_alerts.join(" · ")}</div></div>}
            </div>)}
          </div>
          {sessionLog.length > 0 && <div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr className="text-slate-500"><th className="py-2">Time</th><th>Name</th><th>Actual L × B</th><th>± mm</th><th>Deformation</th><th>Packaging</th></tr></thead><tbody>{sessionLog.map((row, index) => <tr key={`${row.timestamp}-${index}`} className="border-t border-white/[0.06] text-slate-300"><td className="py-2">{new Date(row.timestamp).toLocaleTimeString()}</td><td>{formatClassName(row.object_class)}</td><td>{row.length.toFixed(1)} × {row.width.toFixed(1)} {row.unit}</td><td>{row.precision_margin_mm?.toFixed(1) ?? "—"}</td><td>{row.deformation_status}</td><td>{row.packaging_tier} {row.packaging_dimensions}</td></tr>)}</tbody></table></div>}
        </section>}

        {result && (
          <section className="panel-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] px-5 py-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <ShieldCheck size={16} className="text-accent" />
                Measurement result
              </div>
              <div className="flex items-center gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-accent/15 px-3 py-1 text-xs font-semibold text-accent">
                  {result.objects.length} {result.objects.length === 1 ? "object" : "objects"} measured
                </span>
                <button
                  type="button"
                  onClick={() => void handleSave()}
                  disabled={saving}
                  className="btn-secondary flex items-center gap-1.5 py-1.5 text-xs"
                >
                  {saving ? (
                    <LoaderCircle size={12} className="animate-spin" />
                  ) : (
                    <ArrowDownToLine size={12} />
                  )}
                  Save
                </button>
              </div>
            </div>

            <div className="grid gap-5 p-5 md:grid-cols-2">
              <div className="space-y-3">
                {result.calibration.ppm == null && (
                  <div className="rounded-lg border border-amber-400/30 bg-amber-400/10 px-3 py-2 text-xs font-semibold text-amber-200">
                    Calibration needed: show an ArUco marker, select Auto Depth / Focal Scale, or set Manual Scale.
                  </div>
                )}
                {result.objects.map((object, index) => {
                  const marginMm = object.accuracy_margin_mm ?? 0.5;
                  const marginText =
                    object.dimensions.unit === "cm"
                      ? `accuracy ± ${(marginMm / 10).toFixed(2)} cm`
                      : `accuracy ± ${marginMm.toFixed(1)} mm`;
                  const dimensionLine = `${object.dimensions.length.toFixed(1)} x ${object.dimensions.width.toFixed(1)} | ${marginText}`;
                  return (
                    <div
                      key={index}
                      className="rounded-xl border border-white/[0.08] bg-ink/60 p-4"
                    >
                      <div className="mb-3 flex items-start justify-between gap-3">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2 text-sm font-semibold text-white">
                            <Layers3 size={14} className="text-accent" />
                            {formatClassName(object.class_name)}
                          </div>
                          <p className="mt-1 font-mono text-xs text-cyan-200">
                            {formatClassName(object.class_name)} | {dimensionLine}
                          </p>
                        </div>
                        <span className="shrink-0 rounded-full bg-cyan-400/15 px-2.5 py-0.5 font-mono text-xs font-semibold text-cyan-300">
                          {marginText}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-2">
                        {(["length", "width"] as const).map((dim) => (
                          <div
                            key={dim}
                            className="rounded-lg bg-white/[0.03] p-2"
                          >
                            <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
                              {dim === "width" ? "breadth" : dim}
                            </div>
                            <div className="font-mono text-sm font-semibold text-white">
                              {formatValue(
                                object.dimensions[dim],
                                object.dimensions.unit,
                              )}
                            </div>
                          </div>
                        ))}
                        <div className="rounded-lg bg-white/[0.03] p-2">
                          <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
                            precision
                          </div>
                          <div className="font-mono text-sm font-semibold text-cyan-300">
                            {marginText}
                          </div>
                        </div>
                      </div>
                      {settings.operationMode === "deformation" && <div className="mt-3 rounded-lg bg-white/[0.03] p-3 text-xs text-slate-300"><strong className="text-white">Deformation Analysis</strong><div className="mt-1">Status: Unable to Determine · Reference vs. current contour comparison requires a tracked live baseline.</div></div>}
                      {settings.operationMode === "packaging" && object.packaging && <div className="mt-3 rounded-lg bg-white/[0.03] p-3 text-xs text-slate-300"><strong className="text-white">Smart Packaging Recommendation</strong><div className="mt-1">Actual {object.packaging.actual_dimensions.length.toFixed(1)} × {object.packaging.actual_dimensions.breadth.toFixed(1)} {object.dimensions.unit} · Internal {object.packaging.recommended_internal_dimensions.length.toFixed(1)} × {object.packaging.recommended_internal_dimensions.breadth.toFixed(1)} {object.dimensions.unit}</div><div>{object.packaging.box_tier} · {object.packaging.shape_profile}</div><div>{object.packaging.fragility_estimate}</div><div className="mt-1">Materials: {object.packaging.protective_materials.join(", ")}</div><div>Risks: {object.packaging.risk_alerts.join(" · ")}</div></div>}
                    </div>
                  );
                })}
              </div>

              {settings.operationMode === "background" && <select className="field-input mb-2" value={livePreviewMode} onChange={(event) => setLivePreviewMode(event.target.value as typeof livePreviewMode)}><option value="annotated">Annotated</option><option value="background_filtered">Background-Filtered</option><option value="noise_reduced">Noise-Reduced</option></select>}
              {result.annotated_image_base64 && (
                <div className="relative overflow-hidden rounded-xl border border-white/10">
                  <img
                    src={`data:image/png;base64,${livePreviewMode === "background_filtered" ? result.background_filtered_base64 ?? result.annotated_image_base64 : livePreviewMode === "noise_reduced" ? result.noise_reduced_base64 ?? result.annotated_image_base64 : result.annotated_image_base64}`}
                    alt="Annotated result"
                    className="w-full object-contain"
                  />
                </div>
              )}
            </div>

            <div className="border-t border-white/[0.08] px-5 py-3">
              <div className="flex flex-wrap gap-4 text-xs text-slate-400">
                <div className="flex items-center gap-1.5">
                  <Cloud size={12} />
                  Calibration:{" "}
                  {formatCalibrationSource(
                    result.calibration.source,
                    settings.cameraDistanceMm,
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  <Activity size={12} />
                  Weights: {result.model_path} · {result.detection_source}
                </div>
                <div className="flex items-center gap-1.5">
                  <Ruler size={12} />
                  {result.calibration.ppm == null
                    ? "Metric calibration needed"
                    : "Metric scale active"}
                </div>
                <div className="flex items-center gap-1.5">
                  <Clock3 size={12} />
                  {result.latency_ms.toFixed(0)} ms
                </div>
              </div>
            </div>
          </section>
        )}

        {history.length > 0 && (
          <section className="panel-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] px-5 py-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <History size={16} className="text-accent" />
                Inspection history
                <span className="ml-1 rounded-full bg-accent/15 px-2 py-0.5 text-[10px] font-semibold text-accent">
                  {history.length}
                </span>
              </div>
              <button
                type="button"
                onClick={() => downloadCsv(history)}
                className="btn-secondary flex items-center gap-1.5 py-1.5 text-xs"
              >
                <ArrowDownToLine size={12} />
                Export CSV
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-white/[0.06] text-slate-500">
                    {["Time", "Class", "Length", "Breadth"].map(
                      (col) => (
                        <th key={col} className="px-5 py-3 font-medium">
                          {col}
                        </th>
                      ),
                    )}
                  </tr>
                </thead>
                <tbody>
                  {history.map((record) => (
                    <tr
                      key={record.id}
                      className="border-b border-white/[0.04] transition hover:bg-white/[0.02]"
                    >
                      <td className="px-5 py-3 font-mono text-slate-400">
                        {new Date(record.timestamp).toLocaleString()}
                      </td>
                      <td className="px-5 py-3 text-slate-200">
                        {formatClassName(record.object_class)}
                      </td>
                      <td className="px-5 py-3 font-mono text-slate-300">
                        {formatValue(record.length, record.unit)}
                      </td>
                      <td className="px-5 py-3 font-mono text-slate-300">
                        {formatValue(record.width, record.unit)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </section>
    </main>
  </div>
  );
}

interface NumberFieldProps {
  label: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  suffix?: string;
  onChange: (value: number) => void;
}

function NumberField({
  label,
  value,
  min,
  max,
  step = 1,
  suffix,
  onChange,
}: NumberFieldProps) {
  return (
    <div>
      <label className="field-label">{label}</label>
      <div className="relative">
        <input
          type="number"
          className="field-input pr-12"
          value={value}
          min={min}
          max={max}
          step={step}
          onChange={(event) => onChange(Number(event.target.value))}
        />
        {suffix && (
          <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-500">
            {suffix}
          </span>
        )}
      </div>
    </div>
  );
}
