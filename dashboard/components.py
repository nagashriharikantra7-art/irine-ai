"""Reusable Streamlit controls and inspection summary components."""

import csv
import io
from typing import Any

import streamlit as st

from config.calibration_config import DEFAULT_MANUAL_PPM, DEFAULT_MARKER_SIZE_MM
from config.settings import DEFAULT_CONFIDENCE, DEFAULT_NOMINAL_MM, DEFAULT_TOLERANCE_MM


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

        model_label = st.selectbox(
            "Segmentation model",
            (
                "Universal Any-Object (YOLO + FastSAM)",
                "Custom Trained (best.pt)",
            ),
            key="model_mode",
        )
        model_mode = "universal" if model_label.startswith("Universal") else "custom"

        confidence = st.slider(
            "YOLO confidence threshold",
            min_value=0.0,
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

        check_height = st.checkbox("Check height", value=False)
        if check_height:
            nominal["height"] = st.number_input(
                "Height",
                min_value=0.1,
                value=50.0,
                step=1.0,
            )
            negative, positive = st.columns(2)
            with negative:
                height_neg_tol = st.number_input(
                    "Height - tolerance",
                    min_value=0.0,
                    value=float(DEFAULT_TOLERANCE_MM),
                    step=0.1,
                    key="height_neg_tol",
                )
            with positive:
                height_pos_tol = st.number_input(
                    "Height + tolerance",
                    min_value=0.0,
                    value=float(DEFAULT_TOLERANCE_MM),
                    step=0.1,
                    key="height_pos_tol",
                )
            tolerances["height"] = {
                "neg_tol": height_neg_tol,
                "pos_tol": height_pos_tol,
            }

    return {
        "input_mode": input_mode,
        "unit": unit,
        "calibration_mode": calibration_mode,
        "model_mode": model_mode,
        "marker_size_mm": float(marker_size_mm),
        "manual_ppm": float(manual_ppm),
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
    height = measurement.get("height")
    values = (
        ("Length", _format_measurement(measurement.get("length"), unit)),
        ("Width", _format_measurement(measurement.get("width"), unit)),
        (
            "Height",
            _format_measurement(height, unit) if height is not None else "N/A (2D RGB)",
        ),
        ("Pixels per metric", _format_measurement(calibration_info.get("ppm"), "px/mm")),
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