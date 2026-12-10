import pytest

from src.tolerance_check import evaluate_tolerance


def test_tolerance_boundaries_are_inclusive() -> None:
    result = evaluate_tolerance(
        {"length": 98.0, "width": 102.0},
        {"length": 100.0, "width": 100.0},
        {
            "length": {"neg_tol": 2.0, "pos_tol": 1.0},
            "width": {"neg_tol": 1.0, "pos_tol": 2.0},
        },
    )

    assert result["dimensions"]["length"]["status"] == "PASS"
    assert result["dimensions"]["width"]["status"] == "PASS"
    assert result["overall_status"] == "PASS"


@pytest.mark.parametrize("measured_value", [97.99, 101.01])
def test_values_outside_tolerance_fail(measured_value: float) -> None:
    result = evaluate_tolerance(
        {"length": measured_value},
        {"length": 100.0},
        {"length": {"neg_tol": 2.0, "pos_tol": 1.0}},
    )

    assert result["dimensions"]["length"]["status"] == "FAIL"
    assert result["overall_status"] == "FAIL"


def test_tolerance_accepts_estimator_metadata() -> None:
    result = evaluate_tolerance(
        {"length": 100.0, "width": 50.0, "unit": "mm"},
        {"length": 100.0, "width": 50.0},
        {"length": 2.0, "width": 2.0},
    )

    assert result["overall_status"] == "PASS"
    assert "height" not in result["dimensions"]


def test_tolerance_rejects_non_2d_dimensions() -> None:
    with pytest.raises(ValueError, match="Unsupported measured dimensions"):
        evaluate_tolerance(
            {"length": 100.0, "height": 10.0},
            {"length": 100.0, "height": 10.0},
            {"length": 2.0, "height": 2.0},
        )