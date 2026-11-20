import {
  Activity,
  AlertCircle,
  ArrowDownToLine,
  CheckCircle2,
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
} from "./api";
import type {
  HealthResponse,
  InspectionHistoryRecord,
  InspectionSettings,
  LiveFrameResponse,
  MeasurementResponse,
  Unit,
} from "./types";

const initialSettings: InspectionSettings = {
  unit: "mm",
  calibrationMode: "aruco",
  modelMode: "universal",
  manualPpm: 5,
  markerSizeMm: 50,
  confidence: 0.25,
  nominalLength: 100,
  nominalWidth: 50,
  nominalHeight: 50,
  checkHeight: false,
  lengthTolerance: { neg_tol: 2, pos_tol: 2 },
  widthTolerance: { neg_tol: 2, pos_tol: 2 },
  heightTolerance: { neg_tol: 2, pos_tol: 2 },
};

function formatValue(value: number | null | undefined, unit: Unit): string {
  return value == null ? "N/A" : `${value.toFixed(2)} ${unit}`;
}

function downloadCsv(rows: InspectionHistoryRecord[]): void {
  const columns = [
    "timestamp",
    "object_class",
    "length",
    "width",
    "height",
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
  link.download = "inspectai-history.csv";
  link.click();
  URL.revokeObjectURL(url);
}

function drawLiveHud(
  canvas: HTMLCanvasElement,
  frame: LiveFrameResponse | null,
): void {
  const context = canvas.getContext("2d");
  if (!context) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!frame || !frame.frame_width || !frame.frame_height) return;

  const scaleX = canvas.width / frame.frame_width;
  const scaleY = canvas.height / frame.frame_height;
  context.save();
  context.setTransform(scaleX, 0, 0, scaleY, 0, 0);

  const palette = [
    "#00e6ff", "#ff32dc", "#32ff64", "#ffb400", "#7850ff",
    "#ff3c3c", "#28c8ff", "#c8ff28", "#ff8cc8", "#50ffd8",
  ];

  for (const object of frame.objects) {
    const color = palette[Math.abs(object.track_id) % palette.length];
    const points = object.box_points;
    if (points.length !== 4) continue;

    // Translucent mask tint (simulated via bbox fill since mask pixels aren't sent)
    const [left, top, right, bottom] = object.bbox;
    context.save();
    context.globalAlpha = 0.12;
    context.fillStyle = color;
    context.fillRect(left, top, right - left, bottom - top);
    context.restore();

    // Rotated bounding box (minAreaRect contour)
    context.strokeStyle = color;
    context.lineWidth = 2.5;
    context.lineJoin = "round";
    context.beginPath();
    points.forEach(([x, y], index) => {
      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    });
    context.closePath();
    context.stroke();

    // Outer axis-aligned bounding box
    context.strokeStyle = color;
    context.lineWidth = 1;
    context.setLineDash([4, 3]);
    context.strokeRect(left, top, right - left, bottom - top);
    context.setLineDash([]);

    // Centroid dot
    const [centerX, centerY] = object.center;
    context.beginPath();
    context.arc(centerX, centerY, 9, 0, Math.PI * 2);
    context.fillStyle = "rgba(8,10,16,0.85)";
    context.fill();
    context.beginPath();
    context.arc(centerX, centerY, 6, 0, Math.PI * 2);
    context.fillStyle = color;
    context.fill();

    // Label pill
    const className = object.class_name ?? "object";
    const dimText = `${object.length.toFixed(1)} x ${object.width.toFixed(1)} ${object.unit}`;
    const label = `[${object.track_id}] ${className}  ${dimText}  ${object.status}`;
    context.font = "700 13px ui-monospace, SFMono-Regular, Menlo, monospace";
    const pillWidth = Math.min(frame.frame_width - 8, context.measureText(label).width + 20);
    const pillHeight = 28;
    const pillX = Math.max(4, Math.min(left, frame.frame_width - pillWidth - 4));
    const pillY =
      top - pillHeight - 10 >= 4
        ? top - pillHeight - 10
        : Math.min(bottom + 8, frame.frame_height - pillHeight - 4);

    // Leader line from centroid to TOP-LEFT corner of pill
    const leaderTargetX = pillX;
    const leaderTargetY = pillY;
    context.beginPath();
    context.moveTo(centerX, centerY);
    context.lineTo(leaderTargetX, leaderTargetY);
    context.strokeStyle = "rgba(8,10,16,0.75)";
    context.lineWidth = 4;
    context.stroke();
    context.beginPath();
    context.moveTo(centerX, centerY);
    context.lineTo(leaderTargetX, leaderTargetY);
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.stroke();

    // Pill fill
    const pillFill = object.status === "PASS" ? color : "#e01848";
    context.fillStyle = pillFill;
    context.beginPath();
    context.roundRect(pillX, pillY, pillWidth, pillHeight, 5);
    context.fill();
    // Pill border
    context.strokeStyle = "rgba(240,248,255,0.7)";
    context.lineWidth = 1;
    context.beginPath();
    context.roundRect(pillX, pillY, pillWidth, pillHeight, 5);
    context.stroke();
    // Pill text
    context.fillStyle = object.status === "PASS" ? "#0a1014" : "#ffffff";
    context.textBaseline = "middle";
    context.font = "700 13px ui-monospace, SFMono-Regular, Menlo, monospace";
    context.fillText(label, pillX + 10, pillY + pillHeight / 2);
  }

  // Scale locked indicator
  if (frame.calibration_source.startsWith("aruco")) {
    context.fillStyle = "rgba(7,16,23,0.82)";
    context.beginPath();
    context.roundRect(10, frame.frame_height - 34, 220, 24, 4);
    context.fill();
    context.fillStyle = "#f4d84a";
    context.font = "600 11px ui-monospace, monospace";
    context.textBaseline = "middle";
    context.fillText(
      `🔒 SCALE LOCKED · ${frame.ppm.toFixed(2)} px/mm`,
      18,
      frame.frame_height - 22,
    );
  }

  // FPS overlay (top-right)
  if (frame.fps != null && frame.fps > 0) {
    const fpsLabel = `${frame.fps.toFixed(1)} FPS`;
    context.fillStyle = "rgba(7,16,23,0.72)";
    context.beginPath();
    context.roundRect(frame.frame_width - 80, 8, 72, 22, 4);
    context.fill();
    context.fillStyle = "#a0f050";
    context.font = "600 11px ui-monospace, monospace";
    context.textBaseline = "middle";
    context.fillText(fpsLabel, frame.frame_width - 74, 19);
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
      return;
    }

    const video = videoRef.current;
    const overlayCanvas = overlayCanvasRef.current;
    const captureCanvas = canvasRef.current;
    if (!video || !overlayCanvas || !captureCanvas) return;

    const query = new URLSearchParams({
      calibration_mode: settings.calibrationMode,
      model_mode: settings.modelMode,
      manual_ppm: String(settings.manualPpm),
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
      height_neg_tol: String(settings.heightTolerance.neg_tol),
      height_pos_tol: String(settings.heightTolerance.pos_tol),
    });
    if (settings.checkHeight) {
      query.set("nominal_height", String(settings.nominalHeight));
    }

    const socketProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(
      `${socketProtocol}//${window.location.host}/ws/live?${query.toString()}`,
    );
    socket.binaryType = "arraybuffer";
    let active = true;
    let animationFrame = 0;
    let sending = false;
    let lastSentAt = 0;

    setLiveStatus("Connecting to live tracker…");
    liveFrameRef.current = null;
    socket.onopen = () => setLiveStatus("Live tracking · awaiting detections");
    socket.onmessage = (event: MessageEvent<string>) => {
      sending = false;
      const response = JSON.parse(event.data) as LiveFrameResponse;
      if (response.error) {
        setLiveStatus(`Tracker error: ${response.error}`);
        return;
      }
      liveFrameRef.current = response;
      setLiveStatus(
        `${response.objects.length} tracked · ${response.latency_ms.toFixed(0)} ms · ${response.fps?.toFixed(1) ?? "—"} fps`,
      );
    };
    socket.onerror = () => setLiveStatus("Live tracker connection failed");
    socket.onclose = () => {
      if (active) setLiveStatus("Live tracker disconnected");
    };

    const drawAndSend = (timestamp: number) => {
      if (!active) return;
      if (video.videoWidth > 0 && video.videoHeight > 0) {
        if (overlayCanvas.width !== video.videoWidth || overlayCanvas.height !== video.videoHeight) {
          overlayCanvas.width = video.videoWidth;
          overlayCanvas.height = video.videoHeight;
        }
        drawLiveHud(overlayCanvas, liveFrameRef.current);

        if (
          socket.readyState === WebSocket.OPEN &&
          !sending &&
          timestamp - lastSentAt >= 100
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
          sending = true;
          lastSentAt = timestamp;
          captureCanvas.toBlob(
            (blob) => {
              if (!active || !blob || socket.readyState !== WebSocket.OPEN) {
                sending = false;
                return;
              }
              void blob.arrayBuffer().then((buffer) => {
                if (active && socket.readyState === WebSocket.OPEN) {
                  socket.send(buffer);
                } else {
                  sending = false;
                }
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
      socket.close();
    };
  }, [inputMode, stream, settings]);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await fetchHistory());
    } catch {
      setHistory([]);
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
      nominalHeight: current.nominalHeight * factor,
      lengthTolerance: {
        neg_tol: current.lengthTolerance.neg_tol * factor,
        pos_tol: current.lengthTolerance.pos_tol * factor,
      },
      widthTolerance: {
        neg_tol: current.widthTolerance.neg_tol * factor,
        pos_tol: current.widthTolerance.pos_tol * factor,
      },
      heightTolerance: {
        neg_tol: current.heightTolerance.neg_tol * factor,
        pos_tol: current.heightTolerance.pos_tol * factor,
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
          height: object.dimensions.height,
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

  const isPass = result?.overall_status === "PASS";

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
                Inspect<span className="text-accent">AI</span>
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
                    <option value="manual">Manual PPM</option>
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
                ) : (
                  <NumberField
                    label="Pixels per millimeter"
                    suffix="px/mm"
                    value={settings.manualPpm}
                    min={0.1}
                    step={0.1}
                    onChange={(value) => updateSetting("manualPpm", value)}
                  />
                )}
              </div>

              <div>
                <label className="field-label">Segmentation model</label>
                <div className="relative">
                  <select
                    className="field-input appearance-none pr-9"
                    value={settings.modelMode}
                    onChange={(event) =>
                      updateSetting(
                        "modelMode",
                        event.target.value as InspectionSettings["modelMode"],
                      )
                    }
                  >
                    <option value="universal">
                      Universal Any-Object (YOLO + FastSAM)
                    </option>
                    <option value="custom">Custom Trained (best.pt)</option>
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-3 top-3 text-slate-500" size={15} />
                </div>
              </div>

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

              <div className="border-t border-white/[0.08] pt-4">
                <div className="mb-3 flex items-center justify-between">
                  <label className="field-label mb-0">
                    Nominal dimensions <span className="text-slate-500">({settings.unit})</span>
                  </label>
                  <Ruler size={14} className="text-slate-500" />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <NumberField
                    label="Length"
                    value={settings.nominalLength}
                    min={0.1}
                    step={1}
                    onChange={(value) => updateSetting("nominalLength", value)}
                  />
                  <NumberField
                    label="Width"
                    value={settings.nominalWidth}
                    min={0.1}
                    step={1}
                    onChange={(value) => updateSetting("nominalWidth", value)}
                  />
                </div>
                <ToleranceControl
                  label="Length tolerance"
                  value={settings.lengthTolerance}
                  onChange={(value) => updateSetting("lengthTolerance", value)}
                />
                <ToleranceControl
                  label="Width tolerance"
                  value={settings.widthTolerance}
                  onChange={(value) => updateSetting("widthTolerance", value)}
                />
                <label className="mt-4 flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={settings.checkHeight}
                    onChange={(event) => updateSetting("checkHeight", event.target.checked)}
                    className="accent-lime-400"
                  />
                  Include height tolerance check
                </label>
                {settings.checkHeight && (
                  <>
                    <div className="mt-3">
                      <NumberField
                        label="Height"
                        value={settings.nominalHeight}
                        min={0.1}
                        step={1}
                        onChange={(value) => updateSetting("nominalHeight", value)}
                      />
                    </div>
                    <ToleranceControl
                      label="Height tolerance"
                      value={settings.heightTolerance}
                      onChange={(value) => updateSetting("heightTolerance", value)}
                    />
                  </>
                )}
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
                Automated Object Dimension Measurement
              </h1>
              <p className="mt-2 text-sm text-slate-400">
                Inspect parts, validate tolerances, and record every result.
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <Activity size={15} className="text-accent" />
              YOLO segmentation pipeline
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
            <div className="grid gap-4 p-5 lg:grid-cols-[minmax(0,1fr)_auto] lg:items-center">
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
                  <div className="relative aspect-video min-h-[180px] overflow-hidden rounded-xl border border-white/10 bg-black">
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
                    <canvas
                      ref={overlayCanvasRef}
                      className="pointer-events-none absolute inset-0 h-full w-full object-contain"
                    />
                    <canvas ref={canvasRef} className="hidden" />
                    {stream && (
                      <div className="absolute left-2 top-2 rounded-md border border-white/15 bg-black/70 px-2 py-1 font-mono text-[10px] text-white">
                        {liveStatus}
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

            <div className="flex shrink-0 flex-col items-stretch gap-2 lg:w-[160px]">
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

        {result && (
          <section className="panel-card overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] px-5 py-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <ShieldCheck
                  size={16}
                  className={isPass ? "text-accent" : "text-rose-400"}
                />
                Inspection result
              </div>
              <div className="flex items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${isPass ? "bg-accent/15 text-accent" : "bg-rose-400/15 text-rose-400"}`}
                >
                  {isPass ? (
                    <CheckCircle2 size={12} />
                  ) : (
                    <AlertCircle size={12} />
                  )}
                  {result.overall_status}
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
                {result.objects.map((object, index) => (
                  <div
                    key={index}
                    className="rounded-xl border border-white/[0.08] bg-ink/60 p-4"
                  >
                    <div className="mb-3 flex items-center justify-between">
                      <div className="flex items-center gap-2 text-sm font-semibold text-white">
                        <Layers3 size={14} className="text-accent" />
                        {object.class_name}
                      </div>
                      <span
                        className={`text-xs font-semibold ${object.status === "PASS" ? "text-accent" : "text-rose-400"}`}
                      >
                        {object.status}
                      </span>
                    </div>
                    <div className="grid grid-cols-3 gap-2">
                      {(["length", "width", "height"] as const).map((dim) => {
                        const dimResult = object.tolerance?.dimensions[dim];
                        return (
                          <div
                            key={dim}
                            className={`rounded-lg p-2 ${dimResult ? (dimResult.status === "PASS" ? "bg-accent/[0.08]" : "bg-rose-400/[0.08]") : "bg-white/[0.03]"}`}
                          >
                            <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
                              {dim}
                            </div>
                            <div className="font-mono text-sm font-semibold text-white">
                              {formatValue(
                                object.dimensions[dim],
                                object.dimensions.unit,
                              )}
                            </div>
                            {dimResult && (
                              <div
                                className={`mt-0.5 text-[10px] font-medium ${dimResult.status === "PASS" ? "text-accent" : "text-rose-400"}`}
                              >
                                {dimResult.deviation >= 0 ? "+" : ""}
                                {dimResult.deviation.toFixed(2)}{" "}
                                {object.dimensions.unit}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>

              {result.annotated_image_base64 && (
                <div className="relative overflow-hidden rounded-xl border border-white/10">
                  <img
                    src={`data:image/jpeg;base64,${result.annotated_image_base64}`}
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
                  Calibration: {result.calibration.source}
                </div>
                <div className="flex items-center gap-1.5">
                  <Ruler size={12} />
                  {result.calibration.ppm.toFixed(2)} px/mm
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
                    {["Time", "Class", "Length", "Width", "Height", "Status"].map(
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
                        {record.object_class}
                      </td>
                      <td className="px-5 py-3 font-mono text-slate-300">
                        {formatValue(record.length, record.unit)}
                      </td>
                      <td className="px-5 py-3 font-mono text-slate-300">
                        {formatValue(record.width, record.unit)}
                      </td>
                      <td className="px-5 py-3 font-mono text-slate-300">
                        {formatValue(record.height, record.unit)}
                      </td>
                      <td className="px-5 py-3">
                        <span
                          className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${record.status === "PASS" ? "bg-accent/15 text-accent" : "bg-rose-400/15 text-rose-400"}`}
                        >
                          {record.status === "PASS" ? (
                            <CheckCircle2 size={10} />
                          ) : (
                            <AlertCircle size={10} />
                          )}
                          {record.status}
                        </span>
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

interface ToleranceControlProps {
  label: string;
  value: { neg_tol: number; pos_tol: number };
  onChange: (value: { neg_tol: number; pos_tol: number }) => void;
}

function ToleranceControl({ label, value, onChange }: ToleranceControlProps) {
  return (
    <div className="mt-3">
      <label className="field-label">{label}</label>
      <div className="grid grid-cols-2 gap-2">
        <div className="relative">
          <span className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-xs text-slate-500">
            −
          </span>
          <input
            type="number"
            className="field-input pl-7"
            value={value.neg_tol}
            min={0}
            step={0.5}
            onChange={(event) =>
              onChange({ ...value, neg_tol: Number(event.target.value) })
            }
          />
        </div>
        <div className="relative">
          <span className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-xs text-slate-500">
            +
          </span>
          <input
            type="number"
            className="field-input pl-7"
            value={value.pos_tol}
            min={0}
            step={0.5}
            onChange={(event) =>
              onChange({ ...value, pos_tol: Number(event.target.value) })
            }
          />
        </div>
      </div>
    </div>
  );
}
