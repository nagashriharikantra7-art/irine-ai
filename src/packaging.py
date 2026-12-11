"""Packaging estimates, material certainty checks, and interactive chat guidance."""

from __future__ import annotations

import re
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

_FRAGILE_VESSEL_TERMS = (
    "bottle",
    "wine glass",
    "cup",
    "vase",
    "bowl",
    "mug",
    "glass",
    "ceramic",
    "porcelain",
    "plate",
    "jar",
)

_ELECTRONICS_TERMS = (
    "cell phone",
    "phone",
    "laptop",
    "tv",
    "remote",
    "keyboard",
    "mouse",
    "camera",
    "monitor",
    "tablet",
    "electronics",
)

_SOFT_NON_FRAGILE_TERMS = (
    "book",
    "backpack",
    "handbag",
    "suitcase",
    "tie",
    "shirt",
    "clothing",
    "towel",
    "fabric",
    "cushion",
    "pillow",
    "shoe",
    "umbrella",
)

_SHARP_TERMS = ("knife", "scissors", "fork", "tool")

QUICK_REPLY_OPTIONS: tuple[dict[str, str], ...] = (
    {"id": "glass_ceramic", "label": "Glass / Ceramic (Fragile)"},
    {"id": "electronics", "label": "Electronics"},
    {"id": "plastic_metal", "label": "Plastic / Metal (Sturdy)"},
    {"id": "soft_fabric", "label": "Soft / Fabric"},
)


def _format_label(class_name: str) -> str:
    cleaned = " ".join(class_name.replace("_", " ").replace("-", " ").split())
    return cleaned or "object"


def _format_dim(value: float, unit: str) -> str:
    return f"{value:.2f}" if unit == "cm" else f"{value:.1f}"


def _match_box_tier(internal_l_mm: float, internal_b_mm: float) -> str:
    return next(
        (
            label
            for label, max_l, max_b in _TIERS
            if (internal_l_mm <= max_l and internal_b_mm <= max_b)
            or (internal_l_mm <= max_b and internal_b_mm <= max_l)
        ),
        _TIERS[-1][0],
    )


def classify_material_certainty(
    class_name: str,
    confirmed_material: str | None = None,
) -> dict[str, Any]:
    """Classify an object's material certainty and need for confirmation."""
    label = _format_label(class_name)
    name = label.lower()
    if confirmed_material in {"glass_ceramic", "electronics", "plastic_metal", "soft_fabric"}:
        return {
            "material_certainty": "Confirmed",
            "material_category": confirmed_material,
            "needs_material_confirmation": False,
            "clarifying_question": None,
        }

    is_electronic = any(term in name for term in _ELECTRONICS_TERMS)
    is_fragile_vessel = any(term in name for term in _FRAGILE_VESSEL_TERMS)
    is_soft_non_fragile = any(term in name for term in _SOFT_NON_FRAGILE_TERMS)

    if is_fragile_vessel:
        return {
            "material_certainty": "Likely Fragile (Confirm)",
            "material_category": "fragile_ambiguous",
            "needs_material_confirmation": True,
            "clarifying_question": (
                f"This {label} could be glass/ceramic or plastic/metal. "
                "What material is it made of so I can adjust the cushioning and box size?"
            ),
        }
    if is_electronic:
        return {
            "material_certainty": "Likely Fragile (Confirm)",
            "material_category": "electronics_candidate",
            "needs_material_confirmation": True,
            "clarifying_question": (
                f"This {label} appears to be electronics. "
                "Should I pack it as delicate electronics with anti-static + dense foam, "
                "or does it have a sturdy protective shell?"
            ),
        }
    if is_soft_non_fragile:
        return {
            "material_certainty": "Non-Fragile / Soft",
            "material_category": "non_fragile_soft",
            "needs_material_confirmation": False,
            "clarifying_question": None,
        }
    return {
        "material_certainty": "Unknown / Uncertain Material",
        "material_category": "unknown",
        "needs_material_confirmation": True,
        "clarifying_question": (
            f"I can measure this {label}'s 2D footprint, but its material cannot be "
            "confirmed from a 2D camera view. What material is it made of so I can "
            "adjust the cushioning and box size?"
        ),
    }


def _material_protection_profile(
    class_name: str,
    clearance_mm: float,
    irregular: bool,
    confirmed_material: str | None,
) -> dict[str, Any]:
    """Return fragility label, materials, instructions, and cushioning summary."""
    name = class_name.lower()
    sharp = any(word in name for word in _SHARP_TERMS)

    if confirmed_material == "glass_ceramic":
        return {
            "fragility_estimate": "High — Confirmed Glass / Ceramic (Fragile)",
            "materials": [
                "Double-layer bubble wrap",
                "Corner & edge foam inserts",
                "Void fill (kraft paper / air pillows)",
                "Rigid corrugated box",
                "FRAGILE — Handle With Care label",
            ],
            "instructions": [
                f"Wrap the {_format_label(class_name)} in double-layer bubble wrap to achieve at least {clearance_mm:.0f} mm cushioning per side.",
                "Place corner and edge foam inserts inside a rigid corrugated box.",
                "Fill any remaining void space with kraft paper or air pillows to prevent movement.",
                'Seal seams securely and apply a "FRAGILE — Handle With Care" label on opposite sides.',
            ],
            "cushioning_summary": f"+{clearance_mm:.0f} mm double-layer bubble wrap + corner/edge foam inserts on all sides",
            "sharp": sharp,
        }

    if confirmed_material == "electronics":
        return {
            "fragility_estimate": "High — Confirmed Electronics (Delicate)",
            "materials": [
                "Anti-static bag / ESD wrap",
                f"{clearance_mm:.0f} mm dense foam padding",
                "Rigid corrugated box",
            ],
            "instructions": [
                "Place the device inside an anti-static (ESD) bag or wrap and secure loose accessories separately.",
                f"Surround all sides with {clearance_mm:.0f} mm dense closed-cell foam padding.",
                "Pack snugly inside a rigid corrugated box with zero internal rattle.",
            ],
            "cushioning_summary": f"+{clearance_mm:.0f} mm dense foam padding + anti-static bag on all sides",
            "sharp": sharp,
        }

    if confirmed_material == "plastic_metal":
        return {
            "fragility_estimate": "Low — Confirmed Plastic / Metal (Sturdy)",
            "materials": [
                f"{clearance_mm:.0f} mm scuff-protection wrap",
                "Compact corrugated box or padded mailer",
            ],
            "instructions": [
                f"Wrap in a single {clearance_mm:.0f} mm scuff-protection foam sheet or kraft paper layer.",
                "Place inside the tightest compact corrugated box or padded mailer to minimize void space.",
                "Seal cleanly; heavy multi-layer cushioning is not needed for sturdy material.",
            ],
            "cushioning_summary": f"+{clearance_mm:.0f} mm scuff-protection wrap on all sides (compact fit)",
            "sharp": sharp,
        }

    if confirmed_material == "soft_fabric":
        return {
            "fragility_estimate": "Low — Confirmed Soft / Non-Fragile",
            "materials": [
                "Moisture-resistant poly mailer",
                "Optional inner dust bag or tissue wrap",
            ],
            "instructions": [
                "Fold or place the item inside a clean inner dust bag or tissue wrap.",
                "Seal inside a snug, moisture-resistant poly mailer.",
                "Press out excess air before sealing to keep the parcel compact.",
            ],
            "cushioning_summary": f"+{clearance_mm:.0f} mm snug poly mailer allowance",
            "sharp": sharp,
        }

    electronic = any(word in name for word in _ELECTRONICS_TERMS)
    fragile = any(word in name for word in _FRAGILE_VESSEL_TERMS)
    soft = any(word in name for word in _SOFT_NON_FRAGILE_TERMS)

    fragility = (
        "High — Estimated — confirm before shipping"
        if fragile or electronic
        else "Moderate — Estimated — confirm before shipping"
        if irregular or sharp
        else "Low — Estimated — confirm before shipping"
    )
    if electronic:
        materials = ["Anti-static sleeve", "Foam inserts", "Rigid corrugated box"]
        summary = f"+{clearance_mm:.0f} mm anti-static wrap + dense foam padding on all sides"
        instructions = [
            "Use an anti-static sleeve before wrapping.",
            f"Add {clearance_mm:.0f} mm foam inserts on all sides inside a rigid corrugated box.",
        ]
    elif fragile:
        materials = ["Bubble wrap", "Foam padding", "Corrugated box", "Fragile label"]
        summary = f"+{clearance_mm:.0f} mm bubble wrap / foam padding on all sides"
        instructions = [
            f"Wrap in bubble wrap / foam padding (+{clearance_mm:.0f} mm per side).",
            "Pack in a corrugated box with void fill and add a Fragile label if breakable.",
        ]
    elif irregular or sharp:
        materials = ["Corner guards", "Custom foam inserts", "Rigid outer carton"]
        summary = f"+{clearance_mm:.0f} mm corner guards + foam inserts on all sides"
        instructions = [
            "Shield protruding or sharp edges with corner guards.",
            f"Use custom foam inserts (+{clearance_mm:.0f} mm per side) inside a rigid outer carton.",
        ]
    elif soft:
        materials = ["Moisture-resistant poly mailer"]
        summary = f"+{clearance_mm:.0f} mm protective mailer allowance"
        instructions = [
            "Place inside a moisture-resistant poly mailer or compact carton.",
        ]
    else:
        materials = ["Protective wrap", "Corrugated box"]
        summary = f"+{clearance_mm:.0f} mm protective wrap on all sides"
        instructions = [
            f"Wrap with protective cushioning (+{clearance_mm:.0f} mm per side) inside a corrugated box.",
        ]

    return {
        "fragility_estimate": fragility,
        "materials": materials,
        "instructions": instructions,
        "cushioning_summary": summary,
        "sharp": sharp,
    }


def _compute_shape_metrics(contour: np.ndarray | None) -> tuple[str, bool, float, float]:
    """Compute contour-based shape metrics, or rectangular defaults if absent."""
    if contour is None or np.asarray(contour).size == 0:
        return "Rectangular / Boxy", False, 1.0, 0.7854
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
    vertices = len(cv2.approxPolyDP(profile, 0.02 * perimeter, True))
    irregular = solidity < 0.88 or vertices > 8
    shape = (
        "Irregular / Protruding"
        if irregular
        else "Cylindrical / Elongated"
        if ratio >= 2.2 or circularity >= 0.82
        else "Rectangular / Boxy"
    )
    return shape, irregular, solidity, circularity


def _build_packaging_recommendation(
    class_name: str,
    length: float,
    breadth: float,
    unit: str,
    clearance_mm: float,
    *,
    shape: str,
    irregular: bool,
    solidity: float,
    circularity: float,
    confirmed_material: str | None = None,
) -> dict[str, Any]:
    if clearance_mm < 0 or not np.isfinite([length, breadth, clearance_mm]).all():
        raise ValueError("Dimensions and clearance must be finite and clearance non-negative.")
    divisor = 10.0 if unit == "cm" else 1.0
    length_mm, breadth_mm = float(length) * divisor, float(breadth) * divisor
    internal_l = length_mm + 2.0 * float(clearance_mm)
    internal_b = breadth_mm + 2.0 * float(clearance_mm)
    tier = _match_box_tier(internal_l, internal_b)
    oriented_area = internal_l * internal_b
    fill_pct = min(100.0, (length_mm * breadth_mm / max(oriented_area, 1e-6)) * 100.0)

    certainty = classify_material_certainty(class_name, confirmed_material=confirmed_material)
    protection = _material_protection_profile(
        class_name,
        float(clearance_mm),
        irregular,
        confirmed_material,
    )

    risks: list[str] = []
    if clearance_mm < 5:
        risks.append("Insufficient clearance for protective cushioning")
    if protection["sharp"]:
        risks.append("Unprotected sharp corners or edges")
    if fill_pct < 35:
        risks.append("Excess empty space / movement risk; add void fill")

    return {
        "category": class_name,
        "shape_profile": shape,
        "fragility_estimate": protection["fragility_estimate"],
        "actual_dimensions": {"length": float(length), "breadth": float(breadth), "unit": unit},
        "clearance_padding_mm": float(clearance_mm),
        "recommended_internal_dimensions": {
            "length": round(internal_l / divisor, 2),
            "breadth": round(internal_b / divisor, 2),
            "unit": unit,
        },
        "box_tier": tier,
        "footprint_fill_percent": round(fill_pct, 1),
        "protective_materials": protection["materials"],
        "packing_instructions": protection["instructions"],
        "cushioning_summary": protection["cushioning_summary"],
        "risk_alerts": risks
        or ["No elevated 2D packaging risks identified; confirm package fit and handling requirements."],
        "solidity": round(solidity, 4),
        "circularity": round(circularity, 4),
        "material_certainty": certainty["material_certainty"],
        "material_category": certainty["material_category"],
        "needs_material_confirmation": certainty["needs_material_confirmation"],
        "clarifying_question": certainty["clarifying_question"],
        "confirmed_material": confirmed_material,
    }


def recommend_packaging(
    class_name: str,
    contour: np.ndarray,
    length: float,
    breadth: float,
    unit: str,
    clearance_mm: float = 10.0,
    *,
    material_override: str | None = None,
) -> dict[str, Any]:
    """Compute packaging box sizing, fill percentage, and material uncertainty flags."""
    shape, irregular, solidity, circularity = _compute_shape_metrics(contour)
    return _build_packaging_recommendation(
        class_name,
        length,
        breadth,
        unit,
        clearance_mm,
        shape=shape,
        irregular=irregular,
        solidity=solidity,
        circularity=circularity,
        confirmed_material=material_override,
    )


def _strip_negated_phrases(text: str) -> str:
    """Remove negated material mentions like 'not glass' before keyword matching."""
    cleaned = re.sub(r"\bnot\s+(?:a\s+)?(glass|ceramic|fragile|electronics?|plastic|metal|soft|fabric)\b", " ", text)
    return cleaned


def _detect_material_intent(message: str) -> str | None:
    """Detect material category from a natural-language user reply."""
    text = message.lower().strip()
    if not text:
        return None
    if any(phrase in text for phrase in ("non-fragile", "not fragile", "non fragile")):
        if any(word in text for word in ("fabric", "cloth", "soft", "plush", "book")):
            return "soft_fabric"
        return "plastic_metal"

    positive = _strip_negated_phrases(text)
    if any(
        word in positive
        for word in (
            "glass",
            "ceramic",
            "porcelain",
            "crystal",
            "clay",
            "terracotta",
            "china",
            "very fragile",
            "fragile",
            "breakable",
            "delicate",
            "shatter",
        )
    ):
        return "glass_ceramic"
    if any(
        word in positive
        for word in (
            "electronic",
            "electronics",
            "laptop",
            "phone",
            "pcb",
            "circuit",
            "camera",
            "battery",
            "device",
            "gadget",
            "esd",
            "anti-static",
            "antistatic",
            "screen",
        )
    ):
        return "electronics"
    if any(
        word in positive
        for word in (
            "plastic",
            "metal",
            "steel",
            "aluminum",
            "aluminium",
            "wood",
            "wooden",
            "sturdy",
            "durable",
            "hard",
            "rugged",
            "solid",
            "stainless",
            "tin",
            "acrylic",
            "polycarbonate",
        )
    ):
        return "plastic_metal"
    if any(
        word in positive
        for word in (
            "soft",
            "fabric",
            "cloth",
            "clothing",
            "textile",
            "plush",
            "leather",
            "cotton",
            "wool",
            "canvas",
            "nylon",
            "book",
        )
    ):
        return "soft_fabric"
    return None


def _extract_quantity(message: str) -> int:
    text = message.lower()
    word_map = {"two": 2, "pair": 2, "both": 2, "three": 3, "four": 4, "five": 5}
    for word, qty in word_map.items():
        if re.search(rf"\b{word}\b", text):
            return qty
    match = re.search(r"\b([2-9])\b", text)
    if match:
        return int(match.group(1))
    return 2


def _effective_clearance_for_material(
    class_name: str,
    base_clearance_mm: float,
    active_material: str | None,
) -> float:
    """Resolve side clearance in mm from base padding and active material."""
    if active_material == "glass_ceramic":
        return max(25.0, float(base_clearance_mm))
    if active_material == "electronics":
        return max(15.0, float(base_clearance_mm))
    if active_material == "plastic_metal":
        return 10.0
    if active_material == "soft_fabric":
        return min(float(base_clearance_mm), 5.0) if base_clearance_mm < 5.0 else 5.0

    certainty = classify_material_certainty(class_name, confirmed_material=None)
    if certainty["material_category"] == "fragile_ambiguous":
        return max(float(base_clearance_mm), 20.0)
    if certainty["material_category"] == "electronics_candidate":
        return max(float(base_clearance_mm), 15.0)
    return float(base_clearance_mm)


def _format_initial_reply(rec: dict[str, Any]) -> str:
    unit = rec["actual_dimensions"]["unit"]
    label = _format_label(rec["category"]).title()
    act_l = _format_dim(rec["actual_dimensions"]["length"], unit)
    act_b = _format_dim(rec["actual_dimensions"]["breadth"], unit)
    rec_l = _format_dim(rec["recommended_internal_dimensions"]["length"], unit)
    rec_b = _format_dim(rec["recommended_internal_dimensions"]["breadth"], unit)
    lines = [
        f"Detected Object & Actual Size: {label} — {act_l} × {act_b} {unit}",
        (
            f"Recommended Box Dimensions (with Cushioning): "
            f"{rec_l} × {rec_b} {unit} internal box ({rec['box_tier']} · "
            f"{rec['footprint_fill_percent']:.1f}% 2D fill)"
        ),
        (
            f"Cushioning & Packing Method: {rec['cushioning_summary']}. "
            f"Suggested supplies: {', '.join(rec['protective_materials'])}."
        ),
    ]
    if rec["needs_material_confirmation"] and rec["clarifying_question"]:
        lines.append(rec["clarifying_question"])
    return "\n".join(lines)


def _format_material_confirmation_reply(rec: dict[str, Any], material: str) -> str:
    unit = rec["actual_dimensions"]["unit"]
    label = _format_label(rec["category"]).title()
    act_l = _format_dim(rec["actual_dimensions"]["length"], unit)
    act_b = _format_dim(rec["actual_dimensions"]["breadth"], unit)
    rec_l = _format_dim(rec["recommended_internal_dimensions"]["length"], unit)
    rec_b = _format_dim(rec["recommended_internal_dimensions"]["breadth"], unit)
    material_titles = {
        "glass_ceramic": "Glass / Ceramic (Fragile)",
        "electronics": "Electronics",
        "plastic_metal": "Plastic / Metal (Sturdy)",
        "soft_fabric": "Soft / Fabric",
    }
    steps = "\n".join(
        f"{index}. {step}" for index, step in enumerate(rec["packing_instructions"], start=1)
    )
    return (
        f"Updated for {material_titles.get(material, material)} ({label}, actual {act_l} × {act_b} {unit}):\n"
        f"• Cushioning Clearance: {rec['clearance_padding_mm']:.0f} mm per side ({rec['cushioning_summary']})\n"
        f"• Updated Recommended Box Dimensions: {rec_l} × {rec_b} {unit} internal box ({rec['box_tier']} · {rec['footprint_fill_percent']:.1f}% 2D fill)\n"
        f"• Packing Instructions:\n{steps}"
    )


def _answer_followup_question(
    message: str,
    rec: dict[str, Any],
    active_material: str | None,
) -> str:
    text = message.lower()
    unit = rec["actual_dimensions"]["unit"]
    divisor = 10.0 if unit == "cm" else 1.0
    label = _format_label(rec["category"])
    act_l = rec["actual_dimensions"]["length"]
    act_b = rec["actual_dimensions"]["breadth"]
    rec_l = rec["recommended_internal_dimensions"]["length"]
    rec_b = rec["recommended_internal_dimensions"]["breadth"]
    clearance_mm = rec["clearance_padding_mm"]

    if any(word in text for word in ("mailer", "poly", "envelope")):
        is_delicate = (
            active_material in {"glass_ceramic", "electronics"}
            or (active_material is None and rec["material_certainty"] == "Likely Fragile (Confirm)")
        )
        if is_delicate:
            return (
                f"A poly mailer is not recommended for this {label} ({_format_dim(act_l, unit)} × {_format_dim(act_b, unit)} {unit}) "
                f"because flexible mailers provide zero crush or impact protection. "
                f"Use a rigid {rec['box_tier']} ({_format_dim(rec_l, unit)} × {_format_dim(rec_b, unit)} {unit} internal) "
                f"with {clearance_mm:.0f} mm cushioning per side."
            )
        if active_material == "soft_fabric" or rec["material_certainty"] == "Non-Fragile / Soft":
            return (
                f"Yes — a moisture-resistant poly mailer works well for this {label}. "
                f"Look for an internal usable pouch of at least {_format_dim(rec_l, unit)} × {_format_dim(rec_b, unit)} {unit} "
                f"({rec['box_tier']} sizing)."
            )
        return (
            f"For a sturdy {label} ({_format_dim(act_l, unit)} × {_format_dim(act_b, unit)} {unit}), a padded poly mailer "
            f"of at least {_format_dim(rec_l, unit)} × {_format_dim(rec_b, unit)} {unit} is acceptable for scuff protection, "
            f"though a compact {rec['box_tier']} offers better crush resistance."
        )

    if any(word in text for word in ("two", "three", "four", "multiple", "together", "bundle", "pair", "both")) or re.search(r"\b[2-9]\b", text):
        qty = _extract_quantity(text)
        length_mm = act_l * divisor
        breadth_mm = act_b * divisor
        divider_mm = 15.0 if active_material in {"glass_ceramic", "electronics"} else 10.0
        # Arrange side-by-side along the narrower dimension to keep the bundle compact.
        bundle_l_mm = length_mm + 2.0 * clearance_mm
        bundle_b_mm = qty * breadth_mm + (qty - 1) * divider_mm + 2.0 * clearance_mm
        if bundle_b_mm > bundle_l_mm:
            bundle_l_mm, bundle_b_mm = bundle_b_mm, bundle_l_mm
        bundle_tier = _match_box_tier(bundle_l_mm, bundle_b_mm)
        bundle_fill = min(100.0, ((qty * length_mm * breadth_mm) / max(bundle_l_mm * bundle_b_mm, 1e-6)) * 100.0)
        return (
            f"If you ship {qty} × {label} side-by-side ({_format_dim(act_l, unit)} × {_format_dim(act_b, unit)} {unit} each) "
            f"with {clearance_mm:.0f} mm outer cushioning and a {divider_mm:.0f} mm protective divider between items:\n"
            f"• Combined Internal Box Dimensions: {_format_dim(bundle_l_mm / divisor, unit)} × {_format_dim(bundle_b_mm / divisor, unit)} {unit}\n"
            f"• Recommended Box Tier: {bundle_tier} ({bundle_fill:.1f}% 2D footprint fill)\n"
            f"• Tip: Wrap each {label} individually and place cardboard or foam dividers so they never knock together."
        )

    if any(word in text for word in ("bubble", "wrap", "foam", "cushion", "padding", "void", "how much")):
        perimeter_cm = 2.0 * (act_l * divisor + act_b * divisor) / 10.0
        layers = 2 if active_material == "glass_ceramic" else 1
        recommended_cm = perimeter_cm * layers + 10.0
        void_tip = (
            "Add kraft paper or air pillows to eliminate void space."
            if rec["footprint_fill_percent"] < 55
            else "Snug fit — minimal extra void fill needed around the perimeter."
        )
        return (
            f"For a {_format_dim(act_l, unit)} × {_format_dim(act_b, unit)} {unit} {label} "
            f"with {clearance_mm:.0f} mm clearance per side:\n"
            f"• Wrap Length Estimate: ~{recommended_cm:.0f} cm sheet ({layers} wrap {'layers' if layers > 1 else 'layer'} around the {perimeter_cm:.0f} cm perimeter plus overlap)\n"
            f"• Recommended Supplies: {', '.join(rec['protective_materials'])}\n"
            f"• Void Fill Note: {rec['footprint_fill_percent']:.1f}% box fill — {void_tip}"
        )

    return (
        f"Live {label} size is {_format_dim(act_l, unit)} × {_format_dim(act_b, unit)} {unit}. "
        f"With {clearance_mm:.0f} mm clearance per side, use a {rec['box_tier']} "
        f"({_format_dim(rec_l, unit)} × {_format_dim(rec_b, unit)} {unit} internal · {rec['footprint_fill_percent']:.1f}% fill). "
        f"You can ask about poly mailers, shipping multiple items together, or bubble wrap sizing."
    )


def process_packaging_chat(
    *,
    class_name: str,
    length: float,
    breadth: float,
    unit: str,
    base_clearance_mm: float = 10.0,
    message: str = "",
    material_choice: str | None = None,
    current_material: str | None = None,
    shape_profile: str | None = None,
    solidity: float | None = None,
    circularity: float | None = None,
) -> dict[str, Any]:
    """Generate initial recommendations, process material confirmations, and answer chat queries."""
    if length <= 0 or breadth <= 0 or not np.isfinite([length, breadth, base_clearance_mm]).all():
        raise ValueError("Object dimensions must be positive and finite.")
    if base_clearance_mm < 0:
        raise ValueError("base_clearance_mm must be non-negative.")

    detected_material = material_choice or _detect_material_intent(message)
    active_material = detected_material or current_material
    effective_clearance_mm = _effective_clearance_for_material(
        class_name,
        base_clearance_mm,
        active_material,
    )

    irregular = bool(solidity is not None and solidity < 0.88)
    recommendation = _build_packaging_recommendation(
        class_name,
        length,
        breadth,
        unit,
        effective_clearance_mm,
        shape=shape_profile or "Rectangular / Boxy",
        irregular=irregular,
        solidity=solidity if solidity is not None else 1.0,
        circularity=circularity if circularity is not None else 0.7854,
        confirmed_material=active_material,
    )

    trimmed = message.strip()
    is_followup_question = bool(
        trimmed
        and any(
            word in trimmed.lower()
            for word in ("mailer", "poly", "envelope", "two", "three", "multiple", "together", "bundle", "bubble", "how much", "void")
        )
    )

    if not trimmed and material_choice is None:
        reply = _format_initial_reply(recommendation)
    elif detected_material is not None and not is_followup_question:
        reply = _format_material_confirmation_reply(recommendation, detected_material)
    else:
        reply = _answer_followup_question(trimmed, recommendation, active_material)

    return {
        "reply": reply,
        "recommendation": recommendation,
        "quick_replies": [dict(item) for item in QUICK_REPLY_OPTIONS],
        "confirmed_material": active_material,
    }
