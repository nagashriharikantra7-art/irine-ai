"""Lightweight Streamlit UI for the Irine AI 2D measurement service."""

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
from dashboard.visualizations import draw_measurement_overlay
from src.pipeline import (
    run_live_frame,
    run_measurement_pipeline,
    run_sample_measurement_pipeline,
)

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Irine AI Dimension Measurement",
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
        model_choice=controls["model_choice"],
        calibration_mode=controls["calibration_mode"],
        manual_ppm=controls["manual_ppm"],
        calibration_multiplier=controls["calibration_multiplier"],
        object_height_mm=controls["object_height_mm"],
        camera_distance_mm=controls["camera_distance_mm"],
        marker_size_mm=controls["marker_size_mm"],
        unit=controls["unit"],
        conf_threshold=controls["confidence"],
        denoise_method="bilateral" if controls["denoise"] else "none",
        nominal=_active_units(controls["nominal"], controls["unit"]),
        tolerances=_active_tolerances(controls["tolerances"], controls["unit"]),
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
            "unit": item["dimensions"]["unit"],
            "calibration_source": result["calibration"]["source"],
            "status": item["status"],
            "latency_ms": round(result["latency_ms"], 2),
        }
        for item in result["objects"]
    ]


def _render_live_webcam(controls: dict[str, Any]) -> None:
    """Stream webcam frames through the persistent tracker using WebRTC."""
    try:
        from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    except ImportError:
        st.error(
            "Live streaming requires streamlit-webrtc. Install the project "
            "requirements, then restart Streamlit."
        )
        return

    nominal = _active_units(controls["nominal"], controls["unit"])
    tolerances = _active_tolerances(controls["tolerances"], controls["unit"])

    class LiveProcessor(VideoProcessorBase):
        """Process each webcam frame with the shared 2D tracker and scale lock."""

        def __init__(self) -> None:
            self.last_error: str | None = None

        def recv(self, frame: Any) -> Any:
            bgr = frame.to_ndarray(format="bgr24")
            try:
                result = run_live_frame(
                    bgr,
                    model_choice=controls["model_choice"],
                    calibration_mode=controls["calibration_mode"],
                    manual_ppm=controls["manual_ppm"],
                    calibration_multiplier=controls["calibration_multiplier"],
                    object_height_mm=controls["object_height_mm"],
                    camera_distance_mm=controls["camera_distance_mm"],
                    marker_size_mm=controls["marker_size_mm"],
                    unit=controls["unit"],
                    conf_threshold=controls["confidence"],
                    denoise_method="bilateral" if controls["denoise"] else "none",
                    nominal=nominal,
                    tolerances=tolerances,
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
                        "unit": item["unit"],
                    },
                }
                for item in result["objects"]
            ]
            marker_corners = result["marker_corners"]
            calibration_source = result["calibration_source"]
            if calibration_source.startswith("aruco"):
                calibration_label = "ArUco"
            elif calibration_source == "manual":
                calibration_label = "Manual"
            elif calibration_source == "focal_estimated":
                calibration_label = f"Estimated ({int(round(controls['camera_distance_mm']))} mm dist)"
            else:
                calibration_label = "Needed (ArUco / Manual)"
            ppm = result["ppm"]
            ppm_text = f" ({ppm:.1f} px/mm)" if ppm is not None else ""
            debug_status = (
                f"Irine AI · {result['model_filename']} · "
                f"Calib: {calibration_label}{ppm_text} · "
                f"{result['latency_ms']:.0f} ms"
            )
            annotated_rgb = draw_measurement_overlay(
                bgr,
                overlay_detections,
                marker_corners=(
                    np.asarray(marker_corners, dtype=np.float32)
                    if marker_corners is not None
                    else None
                ),
                calibration_locked=result["calibration_locked"],
                pixels_per_mm=ppm,
                debug_status=debug_status,
                uncalibrated=ppm is None,
            )
            return type(frame).from_ndarray(
                cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR),
                format="bgr24",
            )

    context = webrtc_streamer(
        key="irine-ai-live-camera",
        video_processor_factory=LiveProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if context.video_processor and context.video_processor.last_error:
        st.error(context.video_processor.last_error)


def main() -> None:
    """Render the Streamlit fallback and invoke the shared pipeline."""
    st.title("Irine AI — Precision Metrology")
    st.caption("Real-time computer vision metrology — measure physical objects with sub-millimeter precision.")
    controls = render_sidebar_controls()
    st.session_state.setdefault("history", [])

    sample_clicked = st.button(
        "Generate & Run Sample Test Object",
        type="primary",
        use_container_width=True,
    )
    uploaded_file = None
    camera_image = None
    if not sample_clicked and controls["input_mode"] == "Upload Image":
        uploaded_file = st.file_uploader(
            "Choose a JPG, PNG, or WEBP image",
            type=("jpg", "jpeg", "png", "webp"),
        )
    elif not sample_clicked:
        live_real_time = st.toggle("Live Real-Time Mode", value=True)
        if live_real_time:
            st.caption(
                "The browser streams frames to the persistent tracker. Keep "
                "the ArUco marker in view until the scale is locked."
            )
            _render_live_webcam(controls)
            render_history_table(st.session_state["history"])
            return
        camera_image = st.camera_input("Take a webcam snapshot")

    try:
        if sample_clicked:
            result = run_sample_measurement_pipeline(
                model_choice=controls["model_choice"],
                calibration_mode=controls["calibration_mode"],
                manual_ppm=controls["manual_ppm"],
                calibration_multiplier=controls["calibration_multiplier"],
                object_height_mm=controls["object_height_mm"],
                camera_distance_mm=controls["camera_distance_mm"],
                marker_size_mm=DEFAULT_MARKER_SIZE_MM,
                unit=controls["unit"],
                conf_threshold=controls["confidence"],
                denoise_method="bilateral" if controls["denoise"] else "none",
                nominal=_active_units(controls["nominal"], controls["unit"]),
                tolerances=_active_tolerances(controls["tolerances"], controls["unit"]),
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
                "model_choice": controls["model_choice"],
                "unit": controls["unit"],
                "calibration_mode": controls["calibration_mode"],
                "manual_ppm": controls["manual_ppm"],
                "calibration_multiplier": controls["calibration_multiplier"],
                "object_height_mm": controls["object_height_mm"],
                "camera_distance_mm": controls["camera_distance_mm"],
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
    except (RuntimeError, ValueError) as error:
        st.error(str(error))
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
        if result["raw_pixel_dimensions"] is not None:
            st.warning(
                "Object detected, but metric calibration is needed. Show an "
                "ArUco marker, use Auto Depth / Focal Scale, or set Manual Scale."
            )
        else:
            st.warning("No measurable objects were detected in this image.")
    st.caption(
        f"Runtime: {result['model_path']} · detection: {result['detection_source']}"
    )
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

    if st.button("Save annotated output", key="save_annotated_output"):
        output_dir = OUTPUTS_DIR / "segmented_images"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / (
            f"inspection_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
        )
        output_path.write_bytes(base64.b64decode(result["annotated_image_base64"]))
        st.success(f"Saved annotated image to {output_path}")

    render_history_table(st.session_state["history"])


main()
