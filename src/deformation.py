"""Tracked 2D contour integrity comparison (no hidden-damage claims)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _solidity(contour: np.ndarray) -> float:
    area = float(cv2.contourArea(contour))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    return area / hull_area if hull_area > 0 else 0.0


def _defects(contour: np.ndarray, pixels_per_mm: float) -> tuple[list[dict[str, float]], float]:
    points: list[dict[str, float]] = []
    deepest_mm = 0.0
    if len(contour) < 4:
        return points, deepest_mm
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return points, deepest_mm
    defects = cv2.convexityDefects(contour, hull)
    if defects is None:
        return points, deepest_mm
    for start, end, far, depth in np.asarray(defects).reshape(-1, 4):
        depth_mm = float(depth) / 256.0 / pixels_per_mm
        deepest_mm = max(deepest_mm, depth_mm)
        if depth_mm >= 1.0:
            x, y = contour[int(far), 0]
            points.append({"x": float(x), "y": float(y), "depth_mm": depth_mm})
    return points, deepest_mm


class DeformationAnalyzer:
    """Per-live-session baselines keyed by segmentation track ID."""

    def __init__(self) -> None:
        self._baselines: dict[int, dict[str, Any]] = {}

    def reset(self) -> None:
        self._baselines.clear()

    def analyze(
        self,
        track_id: int,
        contour: np.ndarray,
        length: float | None,
        breadth: float | None,
        unit: str,
        pixels_per_mm: float | None,
        *,
        lock_reference: bool = False,
    ) -> dict[str, Any]:
        if length is None or breadth is None or pixels_per_mm is None or pixels_per_mm <= 0:
            return {"status": "Unable to Determine", "deformation_type": "Calibration required", "confidence": 0.0, "reference_dims": None, "current_dims": None, "delta_pct": None, "defect_points": []}
        current_contour = np.asarray(contour, dtype=np.int32).reshape(-1, 1, 2)
        baseline = self._baselines.get(track_id)
        if baseline is None or lock_reference:
            self._baselines[track_id] = {
                "contour": current_contour.copy(),
                "length": float(length),
                "breadth": float(breadth),
                "unit": unit,
                "solidity": _solidity(current_contour),
            }
            return {"status": "Normal", "deformation_type": "None", "confidence": 0.0,
                    "reference_dims": {"length": float(length), "breadth": float(breadth), "unit": unit},
                    "current_dims": {"length": float(length), "breadth": float(breadth), "unit": unit},
                    "delta_pct": {"length": 0.0, "breadth": 0.0, "aspect_ratio": 0.0}, "defect_points": []}

        base_length, base_breadth = baseline["length"], baseline["breadth"]
        delta_length = (float(length) - base_length) / max(abs(base_length), 1e-6) * 100.0
        delta_breadth = (float(breadth) - base_breadth) / max(abs(base_breadth), 1e-6) * 100.0
        base_aspect = base_length / max(base_breadth, 1e-6)
        current_aspect = float(length) / max(float(breadth), 1e-6)
        delta_aspect = (current_aspect - base_aspect) / max(abs(base_aspect), 1e-6) * 100.0
        shape_distance = float(cv2.matchShapes(baseline["contour"], current_contour, cv2.CONTOURS_MATCH_I1, 0.0))
        current_solidity = _solidity(current_contour)
        solidity_drop = max(0.0, baseline["solidity"] - current_solidity)
        defect_points, deepest_defect_mm = _defects(current_contour, pixels_per_mm)

        if solidity_drop >= 0.08 or deepest_defect_mm >= 3.0:
            kind = "Edge Dent / Indentation"
            severity = max(solidity_drop / 0.15, deepest_defect_mm / 6.0)
        elif abs(delta_aspect) >= 8.0 or abs(delta_length) >= 8.0 or abs(delta_breadth) >= 8.0:
            kind = "Bending / Aspect Shift"
            severity = max(abs(delta_aspect), abs(delta_length), abs(delta_breadth)) / 20.0
        elif shape_distance >= 0.035:
            kind = "Contour Irregularity"
            severity = shape_distance / 0.08
        else:
            kind, severity = "None", 0.0
        status = "Normal" if severity == 0 else "Deformation Detected" if severity >= 1.0 else "Possible Deformation"
        return {
            "status": status,
            "deformation_type": kind,
            "confidence": round(float(min(0.99, max(0.0, severity))), 2),
            "reference_dims": {"length": base_length, "breadth": base_breadth, "unit": unit},
            "current_dims": {"length": float(length), "breadth": float(breadth), "unit": unit},
            "delta_pct": {"length": round(float(delta_length), 2), "breadth": round(float(delta_breadth), 2), "aspect_ratio": round(float(delta_aspect), 2), "solidity": round(float((current_solidity - baseline["solidity"]) * 100), 2), "shape_distance": round(shape_distance, 4)},
            "defect_points": defect_points,
        }
