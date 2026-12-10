"""Packaging estimates based on detected class, contour profile, and 2D dimensions."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


_TIERS = (
    ("XS Mailer", 150.0, 100.0),
    ("Small Box", 300.0, 200.0),
    ("Medium Box", 450.0, 300.0),
    ("Large Box", 600.0, 450.0),
    ("XL Flat Carton", 900.0, 600.0),
)


def recommend_packaging(
    class_name: str,
    contour: np.ndarray,
    length: float,
    breadth: float,
    unit: str,
    clearance_mm: float = 10.0,
) -> dict[str, Any]:
    if clearance_mm < 0 or not np.isfinite([length, breadth, clearance_mm]).all():
        raise ValueError("Dimensions and clearance must be finite and clearance non-negative.")
    divisor = 10.0 if unit == "cm" else 1.0
    length_mm, breadth_mm = float(length) * divisor, float(breadth) * divisor
    internal_l, internal_b = length_mm + 2 * clearance_mm, breadth_mm + 2 * clearance_mm
    profile = np.asarray(contour, dtype=np.int32).reshape(-1, 1, 2)
    hull = cv2.convexHull(profile)
    area = float(cv2.contourArea(profile))
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area else 0.0
    rect = cv2.minAreaRect(profile)
    px_l, px_b = max(rect[1]), max(1.0, min(rect[1]))
    ratio = px_l / px_b
    perimeter = float(cv2.arcLength(profile, True))
    circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
    vertices = len(cv2.approxPolyDP(profile, 0.02 * cv2.arcLength(profile, True), True))
    irregular = solidity < 0.88 or vertices > 8
    shape = "Irregular / Protruding" if irregular else "Cylindrical / Elongated" if ratio >= 2.2 or circularity >= 0.82 else "Rectangular / Boxy"
    name = class_name.lower()
    electronic = any(word in name for word in ("phone", "laptop", "keyboard", "mouse", "camera", "remote", "electronics"))
    fragile = any(word in name for word in ("glass", "bottle", "wine", "cup", "vase", "ceramic", "mug"))
    soft = any(word in name for word in ("shirt", "clothing", "towel", "fabric", "cushion"))
    sharp = any(word in name for word in ("knife", "scissors", "fork", "tool"))
    fragility = "High — Estimated — confirm before shipping" if fragile or electronic else "Moderate — Estimated — confirm before shipping" if irregular or sharp else "Low — Estimated — confirm before shipping"
    if electronic:
        materials = ["Anti-static sleeve", "Foam inserts", "Rigid corrugated box"]
    elif fragile:
        materials = ["Bubble wrap", "Foam padding", "Corrugated box", "Fragile label"]
    elif irregular or sharp:
        materials = ["Corner guards", "Custom foam inserts", "Rigid outer carton"]
    elif soft:
        materials = ["Moisture-resistant poly mailer"]
    else:
        materials = ["Protective wrap", "Corrugated box"]
    tier = next((label for label, max_l, max_b in _TIERS if (internal_l <= max_l and internal_b <= max_b) or (internal_l <= max_b and internal_b <= max_l)), _TIERS[-1][0])
    oriented_area = internal_l * internal_b
    fill_pct = min(100.0, (length_mm * breadth_mm / max(oriented_area, 1e-6)) * 100.0)
    risks = []
    if clearance_mm < 5:
        risks.append("Insufficient clearance for protective cushioning")
    if sharp:
        risks.append("Unprotected sharp corners or edges")
    if fill_pct < 35:
        risks.append("Excess empty space / movement risk; add void fill")
    return {
        "category": class_name,
        "shape_profile": shape,
        "fragility_estimate": fragility,
        "actual_dimensions": {"length": float(length), "breadth": float(breadth), "unit": unit},
        "clearance_padding_mm": float(clearance_mm),
        "recommended_internal_dimensions": {"length": internal_l / divisor, "breadth": internal_b / divisor, "unit": unit},
        "box_tier": tier,
        "footprint_fill_percent": round(fill_pct, 1),
        "protective_materials": materials,
        "risk_alerts": risks or ["No elevated 2D packaging risks identified; confirm package fit and handling requirements."],
        "solidity": round(solidity, 4),
        "circularity": round(circularity, 4),
    }
