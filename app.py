"""Lightweight Streamlit fallback for the InspectAI measurement service."""

import base64
import hashlib
import json
import logging
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import streamlit as st

from config.calibration_config import DEFAULT_MARKER_SIZE_MM
from config.settings import OUTPUTS_DIR
from dashboard.components import (
    render_history_table,
    render_metrics_panel,
    render_sidebar_controls,
)
from src.pipeline import (
    run_live_frame,
    run_measurement_pipeline,
    run_sample_measurement_pipeline,
)
from dashboard.visualizations import draw_measurement_overlay

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="InspectAI Dimension Measurement",
    page_icon="📐",
    layout="wide",
)


def _active_units(values_mm: dict[str, Any], unit: str) -> dict[str, float]:
    """Convert sidebar nominal dimensions from millimeters to display units."""
    factor = 10.0 if unit == "cm" else 1.0
    return {dimension: float(value) / factor for dimension, value in values_mm.items()}


def _active_tolerances(
    tolerances_mm: dict[str, dict[str, float]],
    unit: str,
) -> dict[str, dict[str, float]]:
    """Convert sidebar tolerances from millimeters to display units."""
    factor = 10.0 if unit == "cm" else 1.0
    return {
        dimension: {
            "neg_tol": values["neg_tol"] / factor,
            "pos_tol": values["pos_tol"] / factor,
        }
        for dimension, values in tolerances_mm.items()
    }


def _signature(image_bytes: bytes, controls: dict[str, Any]) -> str:
    """Create a stable key so Streamlit reruns do not duplicate history."""
    digest = hashlib.sha256(image_bytes)
    digest.update(json.dumps(controls, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def _run_with_controls(
    image_bytes: bytes,
    controls: dict[str, Any],
) -> dict[str, Any]:
    """Call the shared backend workflow using sidebar settings."""
    return run_measurement_pipeline(
        image_bytes,
        calibration_mode=controls["calibration_mode"],
        manual_ppm=controls["manual_ppm"],
        marker_size_mm=controls["marker_size_mm"],
        unit=controls["unit"],
        conf_threshold=controls["confidence"],
        denoise_method="bilateral" if controls["denoise"] else "none",
        nominal=_active_units(controls["nominal"], controls["unit"]),
        tolerances=_active_tolerances(controls["tolerances"], controls["unit"]),
        model_mode=controls["model_mode"],
    )


def _record_history(result: dict[str, Any], source: str) -> list[dict[str, Any]]:
    """Flatten detected objects into Streamlit's session inspection log."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    return [
        {
            "timestamp": timestamp,
            "source": source,
            "class": item["class_name"],
            "length": item["dimensions"]["length"],
            "width": item["dimensions"]["width"],
            "height": item["dimensions"]["height"],
            "unit": item["dimensions"]["unit"],
            "pixels_per_mm": result["calibration"]["ppm"],
            "calibration_source": result["calibration"]["source"],
            "status": item["status"],
            "latency_ms": round(result["latency_ms"], 2),
        }
        for item in result["objects"]
    ]


def _render_live_webcam(controls: dict[str, Any]) -> None:
    """Run live camera streaming with measurement HUDs.

    Tries streamlit-webrtc first. Falls back to a Streamlit-native
    auto-capture loop using st.camera_input + st.rerun().
    """
    # ── Try streamlit-webrtc (preferred: true video streaming) ──────────────
    try:
        from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
        _WEBRTC_AVAILABLE = True
    except ImportError:
        _WEBRTC_AVAILABLE = False

    if _WEBRTC_AVAILABLE:
        nominal = _active_units(controls["nominal"], controls["unit"])
        tolerances = _active_tolerances(controls["tolerances"], controls["unit"])

        class LiveProcessor(VideoProcessorBase):
            """Process camera frames with the shared tracker and scale cache."""

            def __init__(self) -> None:
                self.last_error: str | None = None

            def recv(self, frame: Any) -> Any:
                bgr = frame.to_ndarray(format="bgr24")
                try:
                    result = run_live_frame(
                        bgr,
                        calibration_mode=controls["calibration_mode"],
                        manual_ppm=controls["manual_ppm"],
                        marker_size_mm=controls["marker_size_mm"],
                        unit=controls["unit"],
                        conf_threshold=controls["confidence"],
                        denoise_method="bilateral" if controls["denoise"] else "none",
                        nominal=nominal,
                        tolerances=tolerances,
                        model_mode=controls["model_mode"],
                    )
                except (FileNotFoundError, RuntimeError, ValueError) as error:
                    self.last_error = str(error)
                    logger.exception("Live Streamlit frame processing failed.")
                    return frame

                overlay_detections = [
                    {
                        **item,
                        "measurement": {
                            "length": item["length"],
                            "width": item["width"],
                            "height": item["height"],
                            "unit": item["unit"],
                        },
                    }
                    for item in result["objects"]
                ]
                marker_corners = result["marker_corners"]
                annotated_rgb = draw_measurement_overlay(
                    bgr,
                    overlay_detections,
                    marker_corners=(
                        np.asarray(marker_corners, dtype=np.float32)
                        if marker_corners is not None
                        else None
                    ),
                    calibration_locked=result["calibration_source"].startswith("aruco"),
                    pixels_per_mm=result["ppm"],
                    fps=result.get("fps"),
                )
                return type(frame).from_ndarray(
                    cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR),
                    format="bgr24",
                )

        context = webrtc_streamer(
            key="inspectai-live-camera",
            video_processor_factory=LiveProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
        if context.video_processor and context.video_processor.last_error:
            st.error(context.video_processor.last_error)
        return

    # ── Fallback: Streamlit-native auto-loop ─────────────────────────────────
    st.info(
        "streamlit-webrtc is not installed. Using Streamlit's built-in camera "
        "with an auto-capture loop. Install streamlit-webrtc for lower-latency "
        "streaming."
    )
    nominal = _active_units(controls["nominal"], controls["unit"])
    tolerances = _active_tolerances(controls["tolerances"], controls["unit"])

    auto_col, delay_col = st.columns([1, 1])
    with auto_col:
        auto_running = st.toggle(
            "▶ Auto-capture loop",
            value=st.session_state.get("live_auto_running", False),
            key="live_auto_running",
        )
    with delay_col:
        loop_delay = st.slider(
            "Loop delay (ms)", min_value=200, max_value=2000,
            value=500, step=100, key="live_loop_delay",
        )

    snapshot = st.camera_input(
        "Live camera",
        key=f"live_cam_{st.session_state.get('live_frame_count', 0)}",
        label_visibility="collapsed",
    )

    if snapshot is not None:
        image_bytes = snapshot.getvalue()
        try:
            encoded = np.frombuffer(image_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if bgr is not None:
                result = run_live_frame(
                    bgr,
                    calibration_mode=controls["calibration_mode"],
                    manual_ppm=controls["manual_ppm"],
                    marker_size_mm=controls["marker_size_mm"],
                    unit=controls["unit"],
                    conf_threshold=controls["confidence"],
                    denoise_method="bilateral" if controls["denoise"] else "none",
                    nominal=nominal,
                    tolerances=tolerances,
                    model_mode=controls["model_mode"],
                )
                overlay_detections = [
                    {
                        **item,
                        "measurement": {
                            "length": item["length"],
                            "width": item["width"],
                            "height": item["height"],
                            "unit": item["unit"],
                        },
                    }
                    for item in result["objects"]
                ]
                marker_corners = result["marker_corners"]
                annotated_rgb = draw_measurement_overlay(
                    bgr,
                    overlay_detections,
                    marker_corners=(
                        np.asarray(marker_corners, dtype=np.float32)
                        if marker_corners is not None
                        else None
                    ),
                    calibration_locked=result["calibration_source"].startswith("aruco"),
                    pixels_per_mm=result["ppm"],
                    fps=result.get("fps"),
                )
                cols = st.columns(2)
                with cols[0]:
                    st.caption("Live frame")
                    st.image(bgr[:, :, ::-1], use_container_width=True)
                with cols[1]:
                    st.caption(
                        f"Annotated · {len(result['objects'])} objects · "
                        f"{result['latency_ms']:.0f} ms"
                        + (f" · {result.get('fps', 0):.1f} fps" if result.get('fps') else "")
                    )
                    st.image(annotated_rgb, use_container_width=True)
                if result["objects"]:
                    st.session_state.setdefault("history", [])
                    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                    st.session_state["history"].extend([
                        {
                            "timestamp": timestamp,
                            "source": "Live auto-loop",
                            "class": item["class_name"],
                            "length": item["length"],
                            "width": item["width"],
                            "height": item["height"],
                            "unit": item["unit"],
                            "pixels_per_mm": result["ppm"],
                            "calibration_source": result["calibration_source"],
                            "status": item["status"],
                            "latency_ms": round(result["latency_ms"], 2),
                        }
                        for item in result["objects"]
                    ])
        except (RuntimeError, ValueError) as error:
            st.error(str(error))

    if auto_running:
        import time as _time
        _time.sleep(loop_delay / 1000.0)
        st.session_state["live_frame_count"] = (
            st.session_state.get("live_frame_count", 0) + 1
        )
        st.rerun()


def main() -> None:
    """Render the Streamlit fallback and invoke the shared pipeline."""
    st.title("Automated Object Dimension Measurement — InspectAI")
    st.caption("Lightweight Streamlit fallback using the shared measurement service.")
    controls = render_sidebar_controls()
    st.session_state.setdefault("history", [])

    sample_clicked = st.button(
        "Generate & Run Sample Test Object",
        type="primary",
        use_container_width=True,
    )
    uploaded_file = None
    camera_image = None
    live_real_time = False
    if not sample_clicked and controls["input_mode"] == "Upload Image":
        uploaded_file = st.file_uploader(
            "Choose a JPG, PNG, or WEBP image",
            type=("jpg", "jpeg", "png", "webp"),
        )
    elif not sample_clicked:
        live_real_time = st.toggle("Live Real-Time Mode", value=True)
        if live_real_time:
            st.caption(
                "The browser streams camera frames to the persistent tracker; "
                "keep the calibration marker in view until scale is locked."
            )
            _render_live_webcam(controls)
            render_history_table(st.session_state["history"])
            return
        camera_image = st.camera_input("Take a webcam snapshot")

    if sample_clicked:
        result = run_sample_measurement_pipeline(
            calibration_mode=controls["calibration_mode"],
            manual_ppm=controls["manual_ppm"],
            marker_size_mm=DEFAULT_MARKER_SIZE_MM,
            unit=controls["unit"],
            conf_threshold=controls["confidence"],
            denoise_method="bilateral" if controls["denoise"] else "none",
            nominal=_active_units(controls["nominal"], controls["unit"]),
            tolerances=_active_tolerances(controls["tolerances"], controls["unit"]),
            model_mode=controls["model_mode"],
        )
        source_label = "Synthetic demo image"
        image_bytes = None
    elif uploaded_file is not None or camera_image is not None:
        input_file = uploaded_file if uploaded_file is not None else camera_image
        image_bytes = input_file.getvalue()
        source_label = (
            uploaded_file.name if uploaded_file is not None else "Webcam snapshot"
        )
        run_settings = {
            "unit": controls["unit"],
            "calibration_mode": controls["calibration_mode"],
            "manual_ppm": controls["manual_ppm"],
            "marker_size_mm": controls["marker_size_mm"],
            "confidence": controls["confidence"],
            "denoise": controls["denoise"],
            "nominal": controls["nominal"],
            "tolerances": controls["tolerances"],
        }
        signature = _signature(image_bytes, run_settings)
        latest = st.session_state.get("latest_inspection")
        if latest is not None and latest["signature"] == signature:
            result = latest["result"]
        else:
            result = _run_with_controls(image_bytes, controls)
    else:
        st.info("Upload an image, take a webcam snapshot, or run the sample test.")
        render_history_table(st.session_state["history"])
        return

    if sample_clicked:
        current_signature = _signature(
            base64.b64decode(result["original_image_base64"]),
            {
                "sample": True,
                "unit": controls["unit"],
                "nominal": controls["nominal"],
                "tolerances": controls["tolerances"],
            },
        )
    else:
        current_signature = signature
    latest = st.session_state.get("latest_inspection")
    if sample_clicked or latest is None or latest["signature"] != current_signature:
        st.session_state["history"].extend(_record_history(result, source_label))
        st.session_state["latest_inspection"] = {
            "signature": current_signature,
            "result": result,
        }

    if not result["objects"]:
        st.warning("No measurable objects were detected in this image.")
    original, annotated = st.columns(2)
    with original:
        st.subheader("Original")
        st.image(
            base64.b64decode(result["original_image_base64"]),
            use_container_width=True,
        )
    with annotated:
        st.subheader("Measurement overlay")
        st.image(
            base64.b64decode(result["annotated_image_base64"]),
            use_container_width=True,
        )

    if result["objects"]:
        first = result["objects"][0]
        render_metrics_panel(
            first["dimensions"],
            first["tolerance"],
            result["calibration"],
            result["latency_ms"],
        )
    else:
        st.error("Inspection status: FAIL")

    if st.button("Save annotated output", key="save_annotated_output"):
        output_dir = OUTPUTS_DIR / "segmented_images"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / (
            f"inspection_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
        )
        output_path.write_bytes(
            base64.b64decode(result["annotated_image_base64"])
        )
        st.success(f"Saved annotated image to {output_path}")

    render_history_table(st.session_state["history"])


main()
