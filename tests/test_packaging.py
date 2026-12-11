import numpy as np
from fastapi.testclient import TestClient

from backend import main
from src.packaging import (
    classify_material_certainty,
    process_packaging_chat,
    recommend_packaging,
)


def _rect_contour(width: int = 100, height: int = 50) -> np.ndarray:
    return np.asarray(
        [[0, 0], [width, 0], [width, height], [0, height]],
        dtype=np.int32,
    ).reshape(-1, 1, 2)


def test_box_dimension_math_preserves_actual_size_and_matches_tiers() -> None:
    contour = _rect_contour()
    result = recommend_packaging("bottle", contour, 18.4, 7.2, "cm", clearance_mm=10.0)
    assert result["actual_dimensions"] == {"length": 18.4, "breadth": 7.2, "unit": "cm"}
    assert result["recommended_internal_dimensions"] == {
        "length": 20.4,
        "breadth": 9.2,
        "unit": "cm",
    }
    assert result["box_tier"] == "Small Box"
    expected_fill = round((184.0 * 72.0) / (204.0 * 92.0) * 100.0, 1)
    assert result["footprint_fill_percent"] == expected_fill

    xl_result = recommend_packaging("suitcase", contour, 700.0, 500.0, "mm", clearance_mm=10.0)
    assert xl_result["box_tier"] == "XL Flat Carton"


def test_material_certainty_states_and_doubt_question() -> None:
    bottle = classify_material_certainty("bottle")
    assert bottle["material_certainty"] == "Likely Fragile (Confirm)"
    assert bottle["needs_material_confirmation"] is True
    assert "glass/ceramic or plastic/metal" in bottle["clarifying_question"].lower()

    phone = classify_material_certainty("cell phone")
    assert phone["material_certainty"] == "Likely Fragile (Confirm)"
    assert phone["needs_material_confirmation"] is True

    book = classify_material_certainty("book")
    assert book["material_certainty"] == "Non-Fragile / Soft"
    assert book["needs_material_confirmation"] is False
    assert book["clarifying_question"] is None

    unknown = classify_material_certainty("mystery gadget part")
    assert unknown["material_certainty"] == "Unknown / Uncertain Material"
    assert unknown["needs_material_confirmation"] is True


def test_initial_chat_and_fragile_vs_sturdy_recalculation() -> None:
    initial = process_packaging_chat(
        class_name="bottle",
        length=18.4,
        breadth=7.2,
        unit="cm",
        base_clearance_mm=10.0,
    )
    init_rec = initial["recommendation"]
    assert init_rec["actual_dimensions"] == {"length": 18.4, "breadth": 7.2, "unit": "cm"}
    assert init_rec["clearance_padding_mm"] == 20.0
    assert init_rec["recommended_internal_dimensions"] == {
        "length": 22.4,
        "breadth": 11.2,
        "unit": "cm",
    }
    assert init_rec["needs_material_confirmation"] is True
    assert "glass/ceramic or plastic/metal" in initial["reply"].lower()
    assert len(initial["quick_replies"]) == 4

    glass = process_packaging_chat(
        class_name="bottle",
        length=18.4,
        breadth=7.2,
        unit="cm",
        base_clearance_mm=10.0,
        message="It's glass and very fragile",
    )
    glass_rec = glass["recommendation"]
    assert glass["confirmed_material"] == "glass_ceramic"
    assert glass_rec["clearance_padding_mm"] == 25.0
    assert glass_rec["recommended_internal_dimensions"] == {
        "length": 23.4,
        "breadth": 12.2,
        "unit": "cm",
    }
    assert "FRAGILE — Handle With Care" in glass["reply"]
    assert "Double-layer bubble wrap" in glass_rec["protective_materials"]

    electronics = process_packaging_chat(
        class_name="laptop",
        length=320.0,
        breadth=220.0,
        unit="mm",
        base_clearance_mm=10.0,
        material_choice="electronics",
    )
    assert electronics["confirmed_material"] == "electronics"
    assert electronics["recommendation"]["clearance_padding_mm"] == 15.0
    assert electronics["recommendation"]["recommended_internal_dimensions"] == {
        "length": 350.0,
        "breadth": 250.0,
        "unit": "mm",
    }
    assert "anti-static" in electronics["reply"].lower()

    sturdy = process_packaging_chat(
        class_name="bottle",
        length=18.4,
        breadth=7.2,
        unit="cm",
        base_clearance_mm=10.0,
        message="Hard plastic",
    )
    sturdy_rec = sturdy["recommendation"]
    assert sturdy["confirmed_material"] == "plastic_metal"
    assert sturdy_rec["clearance_padding_mm"] == 10.0
    assert sturdy_rec["recommended_internal_dimensions"] == {
        "length": 20.4,
        "breadth": 9.2,
        "unit": "cm",
    }
    assert "scuff-protection wrap" in sturdy["reply"].lower()


def test_followup_questions_grounded_in_measured_dimensions() -> None:
    mailer_glass = process_packaging_chat(
        class_name="bottle",
        length=180.0,
        breadth=70.0,
        unit="mm",
        base_clearance_mm=10.0,
        message="Can I use a poly mailer?",
        current_material="glass_ceramic",
    )
    assert "not recommended" in mailer_glass["reply"].lower()
    assert "180.0 × 70.0 mm" in mailer_glass["reply"]

    bundle = process_packaging_chat(
        class_name="bottle",
        length=180.0,
        breadth=70.0,
        unit="mm",
        base_clearance_mm=10.0,
        message="What if I ship two together?",
        current_material="plastic_metal",
    )
    assert "2 × bottle" in bundle["reply"].lower()
    assert "200.0 × 170.0 mm" in bundle["reply"]
    assert "Small Box" in bundle["reply"]

    wrap = process_packaging_chat(
        class_name="bottle",
        length=180.0,
        breadth=70.0,
        unit="mm",
        base_clearance_mm=10.0,
        message="How much bubble wrap?",
        current_material="glass_ceramic",
    )
    assert "2 wrap layers" in wrap["reply"].lower()


def test_packaging_chat_endpoint_returns_updated_recommendation() -> None:
    with TestClient(main.app) as client:
        response = client.post(
            "/api/packaging/chat",
            json={
                "class_name": "cup",
                "length": 90.0,
                "breadth": 80.0,
                "unit": "mm",
                "base_clearance_mm": 10.0,
                "material_choice": "glass_ceramic",
            },
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["confirmed_material"] == "glass_ceramic"
    assert payload["recommendation"]["clearance_padding_mm"] == 25.0
    assert payload["recommendation"]["recommended_internal_dimensions"] == {
        "length": 140.0,
        "breadth": 130.0,
        "unit": "mm",
    }
