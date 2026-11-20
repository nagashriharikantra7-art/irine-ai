"""OpenCV drawing helpers for Streamlit measurement visualizations."""

import cv2
import numpy as np


_PALETTE = (
    (40, 180, 40),
    (220, 100, 30),
    (180, 50, 180),
    (20, 170, 220),
    (200, 180, 30),
)
_TRACK_PALETTE = (
    (0, 230, 255),    # cyan
    (255, 50, 220),   # hot magenta
    (50, 255, 100),   # neon green
    (255, 180, 0),    # amber
    (120, 80, 255),   # violet
    (255, 60, 60),    # red-orange
    (40, 200, 255),   # sky blue
    (200, 255, 40),   # chartreuse
    (255, 140, 200),  # pink
    (80, 255, 220),   # teal
)


def _format_dimension(value: object, unit: str) -> str:
    """Format an optional numeric measurement for an overlay label."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.1f} {unit}"
    except (TypeError, ValueError):
        return "N/A"


def draw_measurement_overlay(
    image: np.ndarray,
    detections: list[dict],
    marker_corners: np.ndarray | None = None,
    calibration_locked: bool = False,
    pixels_per_mm: float | None = None,
    fps: float | None = None,
) -> np.ndarray:
    """Draw masks, contours, oriented boxes, labels, and an optional marker.

    The input image is expected in OpenCV BGR order. The returned array is RGB
    and can be passed directly to ``st.image``.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("image must be a non-empty BGR image with three channels.")

    annotated = image.copy()
    height, width = image.shape[:2]
    for index, detection in enumerate(detections):
        track_id = detection.get("track_id")
        color = (
            _TRACK_PALETTE[int(track_id) % len(_TRACK_PALETTE)]
            if track_id is not None
            else _PALETTE[index % len(_PALETTE)]
        )
        raw_mask = detection.get("mask")
        if raw_mask is not None:
            mask = np.asarray(raw_mask)
            if mask.ndim != 2:
                raise ValueError("Each detection mask must be single-channel.")
            if mask.shape != (height, width):
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
            foreground = mask > 0
            tint = np.zeros_like(annotated)
            tint[foreground] = color
            blended = cv2.addWeighted(annotated, 1.0, tint, 0.38, 0.0)
            annotated[foreground] = blended[foreground]

        contour = detection.get("contour")
        if contour is None and raw_mask is not None:
            contours, _ = cv2.findContours(
                (np.asarray(raw_mask) > 0).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            contour = max(contours, key=cv2.contourArea) if contours else None
        if contour is not None and np.asarray(contour).size:
            cv2.drawContours(annotated, [np.asarray(contour).astype(np.int32)], -1, color, 2)

        box_points = detection.get("box_points")
        if box_points is None and contour is not None and np.asarray(contour).size:
            box_points = cv2.boxPoints(cv2.minAreaRect(contour))
        if box_points is not None:
            points = np.rint(np.asarray(box_points).reshape(-1, 2)).astype(np.int32)
            if len(points) == 4:
                cv2.polylines(annotated, [points], True, color, 2)
                min_x, min_y = points.min(axis=0)
                max_x, max_y = points.max(axis=0)
                cv2.rectangle(
                    annotated,
                    (int(min_x), int(min_y)),
                    (int(max_x), int(max_y)),
                    color,
                    1,
                    cv2.LINE_AA,
                )
                label_anchor = points[np.argmin(points[:, 1] + points[:, 0])]
            elif len(points):
                label_anchor = points[0]
            else:
                label_anchor = np.array([8, 24], dtype=np.int32)
            if track_id is not None:
                _draw_tracked_hud(annotated, detection, points, color)
                continue
        else:
            label_anchor = np.array([8, 24 + index * 100], dtype=np.int32)

        measurement = detection.get("measurement", detection)
        unit = str(measurement.get("unit", "mm"))
        status = detection.get("status")
        if status is None:
            status = detection.get("tolerance_result", {}).get("overall_status", "N/A")
        lines = [
            str(detection.get("class_name", "Object")),
            f"Length: {_format_dimension(measurement.get('length'), unit)}",
            f"Width: {_format_dimension(measurement.get('width'), unit)}",
        ]
        if measurement.get("height") is not None:
            lines.append(f"Height: {_format_dimension(measurement['height'], unit)}")
        lines.append(f"Status: {status}")
        _draw_label(annotated, lines, tuple(label_anchor), color)

    if marker_corners is not None:
        marker_points = np.asarray(marker_corners, dtype=np.float32).reshape(-1, 2)
        if len(marker_points) >= 4 and np.isfinite(marker_points).all():
            marker_points = np.rint(marker_points).astype(np.int32)
            cv2.polylines(annotated, [marker_points], True, (0, 220, 255), 3)
            for point in marker_points:
                center = (int(point[0]), int(point[1]))
                cv2.circle(annotated, center, 4, (0, 220, 255), -1)

    if calibration_locked:
        _draw_scale_indicator(annotated, pixels_per_mm)

    if fps is not None and fps > 0:
        fps_label = f"{fps:.1f} FPS"
        cv2.putText(
            annotated,
            fps_label,
            (width - 90, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (160, 240, 80),
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)


def _draw_tracked_hud(
    image: np.ndarray,
    detection: dict,
    box_points: np.ndarray,
    color: tuple[int, int, int],
) -> None:
    """Draw high-contrast centroid dot, leader line, rotated box, and dimension pill."""
    height, width = image.shape[:2]
    center_value = detection.get("center")
    if center_value is None:
        center = tuple(np.rint(box_points.mean(axis=0)).astype(int))
    else:
        center = tuple(np.rint(np.asarray(center_value).reshape(2)).astype(int))
    center = (
        int(np.clip(center[0], 0, width - 1)),
        int(np.clip(center[1], 0, height - 1)),
    )

    # Draw thicker rotated bounding box
    cv2.polylines(image, [box_points.astype(np.int32)], True, color, 2, cv2.LINE_AA)

    # Outer bounding rectangle (axis-aligned)
    x_min, y_min = box_points.min(axis=0)
    x_max, y_max = box_points.max(axis=0)
    cv2.rectangle(
        image,
        (int(x_min), int(y_min)),
        (int(x_max), int(y_max)),
        color,
        1,
        cv2.LINE_AA,
    )

    measurement = detection.get("measurement", detection)
    unit = str(measurement.get("unit", detection.get("unit", "mm")))
    length = measurement.get("length")
    measured_width = measurement.get("width")
    class_name = str(detection.get("class_name", "object"))
    if length is None or measured_width is None:
        dim_text = "N/A"
    else:
        dim_text = f"{float(length):.1f} x {float(measured_width):.1f} {unit}"
    height_value = measurement.get("height", detection.get("height"))
    if height_value is not None:
        dim_text += f"  H:{float(height_value):.1f}"
    status = str(
        detection.get(
            "status",
            detection.get("tolerance_result", {}).get("overall_status", "N/A"),
        )
    ).upper()
    track_id = detection.get("track_id", "")
    label = f"[{track_id}] {class_name}  {dim_text}  {status}"

    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 0.52
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
    pad_x, pad_y = 10, 7
    pill_w = min(width - 8, text_w + pad_x * 2)
    pill_h = text_h + baseline + pad_y * 2

    # Position pill above box, clamp to frame
    pill_x = int(np.clip(x_min, 4, max(4, width - pill_w - 4)))
    pill_y = int(y_min) - pill_h - 10
    if pill_y < 4:
        pill_y = int(np.clip(y_min + 8, 4, max(4, height - pill_h - 4)))

    # Leader line from centroid to TOP-LEFT corner of pill
    leader_target = (pill_x, pill_y)
    cv2.line(image, center, leader_target, (8, 10, 12), 4, cv2.LINE_AA)
    cv2.line(image, center, leader_target, color, 2, cv2.LINE_AA)

    # Centroid dot: dark outer ring + color fill
    cv2.circle(image, center, 9, (8, 10, 12), -1, cv2.LINE_AA)
    cv2.circle(image, center, 6, color, -1, cv2.LINE_AA)

    # Pill fill
    pill_fill = color if status != "FAIL" else (40, 35, 220)
    tl = (pill_x, pill_y)
    br = (pill_x + pill_w, pill_y + pill_h)
    cv2.rectangle(image, tl, br, pill_fill, cv2.FILLED, cv2.LINE_AA)
    cv2.rectangle(image, tl, br, (240, 248, 255), 1, cv2.LINE_AA)

    text_color = (12, 16, 20) if status != "FAIL" else (255, 255, 255)
    cv2.putText(
        image,
        label,
        (pill_x + pad_x, pill_y + pad_y + text_h),
        font,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_scale_indicator(
    image: np.ndarray,
    pixels_per_mm: float | None,
) -> None:
    """Draw a low-contrast calibration status bar at the image baseline."""
    height, width = image.shape[:2]
    baseline_y = max(10, height - 16)
    cv2.line(image, (12, baseline_y), (min(width - 12, 112), baseline_y), (0, 220, 255), 2)
    label = (
        f"SCALE LOCKED  {pixels_per_mm:.2f} px/mm"
        if pixels_per_mm is not None
        else "SCALE LOCKED"
    )
    cv2.putText(
        image,
        label,
        (12, max(12, baseline_y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (235, 245, 250),
        1,
        cv2.LINE_AA,
    )


def _draw_label(
    image: np.ndarray,
    lines: list[str],
    anchor: tuple[int, int],
    accent: tuple[int, int, int],
) -> None:
    """Draw a legible multi-line label, keeping it inside the image."""
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    line_height = 19
    padding = 6
    text_width = max(
        cv2.getTextSize(line, font, font_scale, 1)[0][0] for line in lines
    )
    box_width = min(width, text_width + padding * 2)
    box_height = min(height, line_height * len(lines) + padding * 2)
    x = int(np.clip(anchor[0], 0, max(0, width - box_width)))
    y = int(anchor[1] - box_height - 8)
    if y < 0:
        y = int(np.clip(anchor[1] + 8, 0, max(0, height - box_height)))

    cv2.rectangle(image, (x, y), (x + box_width, y + box_height), (20, 20, 20), -1)
    cv2.rectangle(image, (x, y), (x + box_width, y + box_height), accent, 1)
    baseline = y + padding + 13
    for line in lines:
        cv2.putText(
            image,
            line,
            (x + padding, baseline),
            font,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        baseline += line_height