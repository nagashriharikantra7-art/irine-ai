"""Reusable Streamlit controls and inspection summary components."""

import csv
import io
from typing import Any

import streamlit as st

from config.calibration_config import DEFAULT_MANUAL_PPM, DEFAULT_MARKER_SIZE_MM
from config.settings import (
    CUSTOM_MODEL_PATH,
    DEFAULT_CONFIDENCE,
    DEFAULT_NOMINAL_MM,
    DEFAULT_TOLERANCE_MM,
    FALLBACK_MODEL_NAME,
)


def render_sidebar_controls() -> dict[str, Any]:
    """Render inference and nominal-dimension controls and return their values."""
    with st.sidebar:
        st.header("Inspection settings")
        input_mode = st.selectbox(
            "Input mode",
            ("Upload Image", "Live Webcam"),
            key="input_mode",
        )
        unit = st.radio("Measurement unit", ("mm", "cm"), horizontal=True)
        calibration_label = st.radio(
            "Calibration mode",
            ("ArUco Marker", "Manual PPM"),
        )
        model_choice = st.selectbox(
            "Segmentation model",
            ("pretrained", "custom"),
            format_func=lambda choice: (
                f"Pretrained ({FALLBACK_MODEL_NAME}; COCO names)"
                if choice == "pretrained"
                else f"Custom ({CUSTOM_MODEL_PATH.name})"
            ),
        )

        calibration_mode = (
            "aruco" if calibration_label == "ArUco Marker" else "manual"
        )
        marker_size_mm = float(DEFAULT_MARKER_SIZE_MM)
        manual_ppm = float(DEFAULT_MANUAL_PPM)
        if calibration_mode == "aruco":
            marker_size_mm = st.number_input(
                "Marker size (mm)",
                min_value=1.0,
                value=DEFAULT_MARKER_SIZE_MM,
                step=1.0,
            )
        else:
            manual_ppm = st.slider(
                "Pixels per mm",
                min_value=0.1,
                max_value=20.0,
                value=float(DEFAULT_MANUAL_PPM),
                step=0.1,
            )
        calibration_multiplier = st.slider(
            "Calibration multiplier",
            min_value=0.5,
            max_value=1.5,
            value=1.0,
            step=0.005,
            format="%.3f",
            help="Trim measured dimensions against a ruler or caliper.",
        )
        object_height_mm = st.number_input(
            "Object height",
            min_value=0.0,
            value=0.0,
            step=1.0,
            help="Approximate height above the calibrated table plane.",
        )
        camera_distance_mm = st.number_input(
            "Camera distance",
            min_value=1.0,
            value=400.0,
            step=10.0,
        )
        model_filename = (
            FALLBACK_MODEL_NAME
            if model_choice == "pretrained"
            else CUSTOM_MODEL_PATH.name
        )
        st.caption(f"Selected weights: {model_filename}")

        confidence = st.slider(
            "YOLO confidence threshold",
            min_value=0.05,
            max_value=1.0,
            value=float(DEFAULT_CONFIDENCE),
            step=0.05,
        )
        denoise = st.checkbox("Denoise image", value=True)

        st.subheader("Nominal target dimensions (mm)")
        nominal = {
            "length": st.number_input(
                "Length",
                min_value=0.1,
                value=float(DEFAULT_NOMINAL_MM),
                step=1.0,
            ),
            "width": st.number_input(
                "Width",
                min_value=0.1,
                value=50.0,
                step=1.0,
            ),
        }
        tolerances: dict[str, dict[str, float]] = {}
        for dimension, title in (("length", "Length"), ("width", "Width")):
            negative, positive = st.columns(2)
            with negative:
                neg_tol = st.number_input(
                    f"{title} - tolerance",
                    min_value=0.0,
                    value=float(DEFAULT_TOLERANCE_MM),
                    step=0.1,
                    key=f"{dimension}_neg_tol",
                )
            with positive:
                pos_tol = st.number_input(
                    f"{title} + tolerance",
                    min_value=0.0,
                    value=float(DEFAULT_TOLERANCE_MM),
                    step=0.1,
                    key=f"{dimension}_pos_tol",
                )
            tolerances[dimension] = {"neg_tol": neg_tol, "pos_tol": pos_tol}

    return {
        "input_mode": input_mode,
        "unit": unit,
        "model_choice": model_choice,
        "calibration_mode": calibration_mode,
        "marker_size_mm": float(marker_size_mm),
        "manual_ppm": float(manual_ppm),
        "calibration_multiplier": float(calibration_multiplier),
        "object_height_mm": float(object_height_mm),
        "camera_distance_mm": float(camera_distance_mm),
        "confidence": float(confidence),
        "denoise": denoise,
        "nominal": nominal,
        "tolerances": tolerances,
    }


def render_metrics_panel(
    measurement: dict[str, Any],
    tolerance_result: dict[str, Any],
    calibration_info: dict[str, Any],
    latency_ms: float,
) -> None:
    """Render measurement cards and a prominent inspection verdict."""
    unit = str(measurement.get("unit", "mm"))
    calibration_source = str(calibration_info.get("source", "needed"))
    calibration_label = (
        "Samsung S23 assumed"
        if calibration_source == "s23_reference"
        else calibration_source.replace("_", " ").title()
    )
    values = (
        ("Length", _format_measurement(measurement.get("length"), unit)),
        ("Breadth", _format_measurement(measurement.get("width"), unit)),
        ("Calibration", calibration_label),
        ("Inference latency", f"{latency_ms:.1f} ms"),
    )
    columns = st.columns(len(values))
    for column, (label, value) in zip(columns, values, strict=True):
        column.metric(label, value)

    status = str(tolerance_result.get("overall_status", "FAIL")).upper()
    is_pass = status == "PASS"
    background = "#dcfce7" if is_pass else "#fee2e2"
    foreground = "#166534" if is_pass else "#991b1b"
    st.markdown(
        f"""
        <div style="background:{background};color:{foreground};padding:1rem;
                    border-radius:0.6rem;text-align:center;font-size:1.5rem;
                    font-weight:700;margin:0.75rem 0 1rem">
            INSPECTION STATUS: {status}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_history_table(history: list[dict[str, Any]]) -> None:
    """Render session inspection history with a downloadable CSV."""
    st.subheader("Session inspection history")
    if not history:
        st.info("Completed inspections will appear here.")
        return

    st.dataframe(history, use_container_width=True, hide_index=True)
    fieldnames = list(dict.fromkeys(key for entry in history for key in entry))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(history)
    st.download_button(
        "Download history as CSV",
        data=buffer.getvalue(),
        file_name="inspection_history.csv",
        mime="text/csv",
        key="download_inspection_history",
    )


def _format_measurement(value: object, unit: str) -> str:
    """Format an optional scalar value with its unit."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.2f} {unit}"
    except (TypeError, ValueError):
        return "N/A"