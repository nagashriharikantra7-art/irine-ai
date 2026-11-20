"""FastAPI endpoints for InspectAI measurement and inspection history."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from backend import database
from backend.schemas import (
    HealthResponse,
    InspectionHistoryRecord,
    InspectionHistorySaveRequest,
    MeasurementFormConfig,
    MeasurementResponse,
)
from config.settings import CUSTOM_MODEL_PATH, FALLBACK_MODEL_NAME, PROJECT_ROOT
from src.pipeline import (
    run_live_frame,
    run_measurement_pipeline,
    run_sample_measurement_pipeline,
)

MAX_IMAGE_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize local persistence once when the API starts."""
    database.initialize_database()
    yield


app = FastAPI(
    title="InspectAI Measurement API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _current_model() -> tuple[str, bool]:
    """Resolve the preferred checkpoint and report whether it is on disk."""
    if CUSTOM_MODEL_PATH.is_file():
        return str(CUSTOM_MODEL_PATH), True
    fallback = Path(FALLBACK_MODEL_NAME)
    if not fallback.is_absolute():
        fallback = PROJECT_ROOT / fallback
    return FALLBACK_MODEL_NAME, fallback.is_file()


def _build_config(
    calibration_mode: str,
    model_mode: str,
    manual_ppm: float,
    marker_size_mm: float,
    unit: str,
    conf_threshold: float,
    denoise_method: str,
    nominal_length: float,
    nominal_width: float,
    nominal_height: float | None,
    length_neg_tol: float,
    length_pos_tol: float,
    width_neg_tol: float,
    width_pos_tol: float,
    height_neg_tol: float,
    height_pos_tol: float,
) -> tuple[MeasurementFormConfig, dict[str, float], dict[str, Any]]:
    """Validate form values and produce pipeline-ready dimensions/tolerances."""
    try:
        config = MeasurementFormConfig(
            calibration_mode=calibration_mode,
            model_mode=model_mode,
            manual_ppm=manual_ppm,
            marker_size_mm=marker_size_mm,
            unit=unit,
            conf_threshold=conf_threshold,
            denoise_method=denoise_method,
            nominal_length=nominal_length,
            nominal_width=nominal_width,
            nominal_height=nominal_height,
            length_neg_tol=length_neg_tol,
            length_pos_tol=length_pos_tol,
            width_neg_tol=width_neg_tol,
            width_pos_tol=width_pos_tol,
            height_neg_tol=height_neg_tol,
            height_pos_tol=height_pos_tol,
        )
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=error.errors()) from error

    nominal = {
        "length": config.nominal_length,
        "width": config.nominal_width,
    }
    tolerances: dict[str, Any] = {
        "length": {
            "neg_tol": config.length_neg_tol,
            "pos_tol": config.length_pos_tol,
        },
        "width": {
            "neg_tol": config.width_neg_tol,
            "pos_tol": config.width_pos_tol,
        },
    }
    if config.nominal_height is not None:
        nominal["height"] = config.nominal_height
        tolerances["height"] = {
            "neg_tol": config.height_neg_tol,
            "pos_tol": config.height_pos_tol,
        }
    return config, nominal, tolerances


def _run_pipeline(
    image_bytes: bytes,
    config: MeasurementFormConfig,
    nominal: dict[str, float],
    tolerances: dict[str, Any],
) -> dict[str, Any]:
    """Run the service and translate user-correctable processing errors."""
    try:
        return run_measurement_pipeline(
            image_bytes,
            calibration_mode=config.calibration_mode,
            model_mode=config.model_mode,
            manual_ppm=config.manual_ppm,
            marker_size_mm=config.marker_size_mm,
            unit=config.unit,
            conf_threshold=config.conf_threshold,
            denoise_method=config.denoise_method,
            nominal=nominal,
            tolerances=tolerances,
        )
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _live_parameters(
    query: Any,
) -> tuple[MeasurementFormConfig, dict[str, float], dict[str, Any]]:
    """Validate live WebSocket query settings and build tolerance mappings."""
    config_fields = set(MeasurementFormConfig.model_fields)
    values = {key: value for key, value in query.items() if key in config_fields}
    try:
        config = MeasurementFormConfig.model_validate(values)
    except ValidationError as error:
        raise ValueError(str(error)) from error

    nominal = {
        "length": config.nominal_length,
        "width": config.nominal_width,
    }
    tolerances: dict[str, Any] = {
        "length": {
            "neg_tol": config.length_neg_tol,
            "pos_tol": config.length_pos_tol,
        },
        "width": {
            "neg_tol": config.width_neg_tol,
            "pos_tol": config.width_pos_tol,
        },
    }
    if config.nominal_height is not None:
        nominal["height"] = config.nominal_height
        tolerances["height"] = {
            "neg_tol": config.height_neg_tol,
            "pos_tol": config.height_pos_tol,
        }
    return config, nominal, tolerances


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report API health and whether a segmentation checkpoint is local."""
    model_source, model_ready = _current_model()
    return HealthResponse(
        api_ready=True,
        model_ready=model_ready,
        model_source=model_source,
        detail=(
            "Model weights are available locally."
            if model_ready
            else "Fallback weights download on the first inference request."
        ),
    )


@app.post("/api/measure", response_model=MeasurementResponse)
async def measure(
    image: Annotated[UploadFile, File(...)],
    calibration_mode: Annotated[str, Form()] = "aruco",
    model_mode: Annotated[str, Form()] = "universal",
    manual_ppm: Annotated[float, Form()] = 5.0,
    marker_size_mm: Annotated[float, Form()] = 50.0,
    unit: Annotated[str, Form()] = "mm",
    conf_threshold: Annotated[float, Form()] = 0.25,
    denoise_method: Annotated[str, Form()] = "bilateral",
    nominal_length: Annotated[float, Form()] = 100.0,
    nominal_width: Annotated[float, Form()] = 50.0,
    nominal_height: Annotated[float | None, Form()] = None,
    length_neg_tol: Annotated[float, Form()] = 2.0,
    length_pos_tol: Annotated[float, Form()] = 2.0,
    width_neg_tol: Annotated[float, Form()] = 2.0,
    width_pos_tol: Annotated[float, Form()] = 2.0,
    height_neg_tol: Annotated[float, Form()] = 2.0,
    height_pos_tol: Annotated[float, Form()] = 2.0,
) -> dict[str, Any]:
    """Measure an uploaded image using multipart form controls."""
    image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds 25 MB.")
    config, nominal, tolerances = _build_config(
        calibration_mode,
        model_mode,
        manual_ppm,
        marker_size_mm,
        unit,
        conf_threshold,
        denoise_method,
        nominal_length,
        nominal_width,
        nominal_height,
        length_neg_tol,
        length_pos_tol,
        width_neg_tol,
        width_pos_tol,
        height_neg_tol,
        height_pos_tol,
    )
    return _run_pipeline(image_bytes, config, nominal, tolerances)


@app.post("/api/measure-frame")
async def measure_frame(
    image: Annotated[UploadFile, File(...)],
    calibration_mode: Annotated[str, Form()] = "aruco",
    model_mode: Annotated[str, Form()] = "universal",
    manual_ppm: Annotated[float, Form()] = 5.0,
    marker_size_mm: Annotated[float, Form()] = 50.0,
    unit: Annotated[str, Form()] = "mm",
    conf_threshold: Annotated[float, Form()] = 0.25,
    denoise_method: Annotated[str, Form()] = "none",
    nominal_length: Annotated[float, Form()] = 100.0,
    nominal_width: Annotated[float, Form()] = 50.0,
    nominal_height: Annotated[float | None, Form()] = None,
    length_neg_tol: Annotated[float, Form()] = 2.0,
    length_pos_tol: Annotated[float, Form()] = 2.0,
    width_neg_tol: Annotated[float, Form()] = 2.0,
    width_pos_tol: Annotated[float, Form()] = 2.0,
    height_neg_tol: Annotated[float, Form()] = 2.0,
    height_pos_tol: Annotated[float, Form()] = 2.0,
) -> dict[str, Any]:
    """Process a single webcam frame and return JSON tracking + dimensions without base64."""
    frame_bytes = await image.read(10 * 1024 * 1024 + 1)
    if len(frame_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Frame upload exceeds 10 MB.")
    encoded = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="Unable to decode image frame.")
    # Resize to 640px width for speed
    h, w = frame.shape[:2]
    if w > 640:
        scale = 640 / w
        frame = cv2.resize(frame, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
    config, nominal, tolerances = _build_config(
        calibration_mode, model_mode, manual_ppm, marker_size_mm, unit,
        conf_threshold, denoise_method, nominal_length, nominal_width, nominal_height,
        length_neg_tol, length_pos_tol, width_neg_tol, width_pos_tol,
        height_neg_tol, height_pos_tol,
    )
    try:
        result = await run_in_threadpool(
            run_live_frame,
            frame,
            calibration_mode=config.calibration_mode,
            manual_ppm=config.manual_ppm,
            marker_size_mm=config.marker_size_mm,
            unit=config.unit,
            conf_threshold=config.conf_threshold,
            denoise_method=config.denoise_method,
            nominal=nominal,
            tolerances=tolerances,
            model_mode=config.model_mode,
        )
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return result


@app.websocket("/ws/live")
async def live(websocket: WebSocket) -> None:
    """Receive JPEG webcam frames and return tracked dimensions as JSON."""
    try:
        config, nominal, tolerances = _live_parameters(websocket.query_params)
    except ValueError as error:
        await websocket.close(code=1008, reason=str(error)[:120])
        return

    await websocket.accept()
    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            if not frame_bytes or len(frame_bytes) > 10 * 1024 * 1024:
                await websocket.send_json(
                    {"error": "Live frame must be non-empty and at most 10 MB."}
                )
                continue
            encoded = np.frombuffer(frame_bytes, dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "Unable to decode live frame."})
                continue
            h, w = frame.shape[:2]
            if w > 640:
                scale = 640 / w
                frame = cv2.resize(frame, (640, int(h * scale)), interpolation=cv2.INTER_AREA)
            try:
                result = await run_in_threadpool(
                    run_live_frame,
                    frame,
                    calibration_mode=config.calibration_mode,
                    manual_ppm=config.manual_ppm,
                    marker_size_mm=config.marker_size_mm,
                    unit=config.unit,
                    conf_threshold=config.conf_threshold,
                    denoise_method=config.denoise_method,
                    nominal=nominal,
                    tolerances=tolerances,
                    model_mode=config.model_mode,
                )
            except (ValueError, FileNotFoundError, RuntimeError) as error:
                await websocket.send_json({"error": str(error)})
                break
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return


@app.get("/api/sample", response_model=MeasurementResponse)
def sample(
    calibration_mode: str = Query(default="aruco"),
    model_mode: str = Query(default="universal"),
    manual_ppm: float = Query(default=5.0),
    marker_size_mm: float = Query(default=50.0),
    unit: str = Query(default="mm"),
    conf_threshold: float = Query(default=0.25),
    denoise_method: str = Query(default="bilateral"),
    nominal_length: float = Query(default=100.0),
    nominal_width: float = Query(default=50.0),
    nominal_height: float | None = Query(default=None),
    length_neg_tol: float = Query(default=2.0),
    length_pos_tol: float = Query(default=2.0),
    width_neg_tol: float = Query(default=2.0),
    width_pos_tol: float = Query(default=2.0),
    height_neg_tol: float = Query(default=2.0),
    height_pos_tol: float = Query(default=2.0),
) -> dict[str, Any]:
    """Generate and measure the built-in marker-and-rectangle demo."""
    config, nominal, tolerances = _build_config(
        calibration_mode,
        model_mode,
        manual_ppm,
        marker_size_mm,
        unit,
        conf_threshold,
        denoise_method,
        nominal_length,
        nominal_width,
        nominal_height,
        length_neg_tol,
        length_pos_tol,
        width_neg_tol,
        width_pos_tol,
        height_neg_tol,
        height_pos_tol,
    )
    try:
        return run_sample_measurement_pipeline(
            calibration_mode=config.calibration_mode,
            model_mode=config.model_mode,
            manual_ppm=config.manual_ppm,
            marker_size_mm=config.marker_size_mm,
            unit=config.unit,
            conf_threshold=config.conf_threshold,
            denoise_method=config.denoise_method,
            nominal=nominal,
            tolerances=tolerances,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/history", response_model=list[InspectionHistoryRecord])
def get_history(
    limit: Annotated[int, Query(ge=1, le=1000)] = 500,
) -> list[dict[str, Any]]:
    """Return recently persisted inspections."""
    return database.list_inspections(limit)


@app.post(
    "/api/history",
    response_model=list[InspectionHistoryRecord],
    status_code=201,
)
def save_history(
    request: InspectionHistorySaveRequest,
) -> list[dict[str, Any]]:
    """Persist one or more completed object inspection records."""
    return [
        database.save_inspection(record.model_dump())
        for record in request.records
    ]
