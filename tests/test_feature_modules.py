import cv2
import numpy as np

from src.deformation import DeformationAnalyzer
from src.packaging import recommend_packaging


def _contour(points: list[list[int]]) -> np.ndarray:
    return np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)


def test_deformation_shape_comparison_is_rotation_invariant() -> None:
    original = _contour([[10, 10], [90, 10], [90, 60], [10, 60]])
    rotated = cv2.boxPoints(((50, 35), (80, 50), 35)).round().astype(np.int32).reshape(-1, 1, 2)
    analyzer = DeformationAnalyzer()
    analyzer.analyze(7, original, 80, 50, "mm", 1.0)
    result = analyzer.analyze(7, rotated, 80, 50, "mm", 1.0)
    assert result["status"] == "Normal"
    assert result["delta_pct"]["length"] == 0
    assert result["delta_pct"]["breadth"] == 0


def test_deformation_analyzer_flags_a_real_contour_dent() -> None:
    baseline = _contour([[10, 10], [90, 10], [90, 60], [10, 60]])
    dented = _contour([[10, 10], [30, 10], [30, 35], [50, 35], [50, 10], [90, 10], [90, 60], [10, 60]])
    analyzer = DeformationAnalyzer()
    analyzer.analyze(3, baseline, 80, 50, "mm", 1.0)
    result = analyzer.analyze(3, dented, 80, 50, "mm", 1.0)
    assert result["status"] in {"Possible Deformation", "Deformation Detected"}
    assert result["deformation_type"] == "Edge Dent / Indentation"
    assert result["defect_points"]


def test_deformation_supports_uncalibrated_and_manually_locked_baselines() -> None:
    analyzer = DeformationAnalyzer()
    rectangle = _contour([[10, 10], [90, 10], [90, 60], [10, 60]])
    unknown = analyzer.analyze(1, rectangle, None, None, "mm", None)
    assert unknown["status"] == "Unable to Determine"
    analyzer.analyze(1, rectangle, 80, 50, "mm", 1.0)
    locked = analyzer.analyze(1, rectangle + np.array([[[20, 10]]]), 84, 50, "mm", 1.0, lock_reference=True)
    assert locked["status"] == "Normal"
    assert locked["reference_dims"]["length"] == 84


def test_smart_packaging_clearance_and_material_rules() -> None:
    rectangle = _contour([[0, 0], [100, 0], [100, 40], [0, 40]])
    glass = recommend_packaging("glass bottle", rectangle, 100, 40, "mm", 10)
    assert glass["recommended_internal_dimensions"] == {
        "length": 120.0, "breadth": 60.0, "unit": "mm"
    }
    assert "Bubble wrap" in glass["protective_materials"]
    assert "Fragile label" in glass["protective_materials"]
    electronics = recommend_packaging("laptop", rectangle, 100, 40, "mm", 10)
    assert "Anti-static sleeve" in electronics["protective_materials"]
    assert electronics["box_tier"] == "XS Mailer"
    assert "Estimated — confirm before shipping" in electronics["fragility_estimate"]


def test_packaging_profiles_circle_and_reports_protection_risks() -> None:
    circle = cv2.ellipse2Poly((50, 50), (30, 30), 0, 0, 360, 10).reshape(-1, 1, 2)
    result = recommend_packaging("knife", circle, 60, 60, "mm", 0)
    assert result["shape_profile"] == "Cylindrical / Elongated"
    assert "Insufficient clearance" in result["risk_alerts"][0]
    assert any("sharp" in risk for risk in result["risk_alerts"])
