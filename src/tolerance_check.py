"""Dimensional tolerance evaluation."""

from collections.abc import Mapping
from typing import TypedDict

import numpy as np


class DimensionTolerance(TypedDict):
    """Tolerance limits and verdict for one measured dimension."""

    lower_limit: float
    upper_limit: float
    deviation: float
    status: str


class ToleranceEvaluation(TypedDict):
    """Per-dimension tolerance results and the overall verdict."""

    dimensions: dict[str, DimensionTolerance]
    overall_status: str


def _tolerance_bounds(value: object, dimension: str) -> tuple[float, float]:
    """Read symmetric or asymmetric non-negative tolerance bounds."""
    if isinstance(value, Mapping):
        negative = value.get("neg_tol")
        positive = value.get("pos_tol")
        if negative is None or positive is None:
            raise ValueError(
                f"Tolerance mapping for {dimension} requires 'neg_tol' and 'pos_tol'."
            )
    else:
        negative = positive = value

    try:
        negative_value = float(negative)
        positive_value = float(positive)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Tolerances for {dimension} must be numeric.") from error
    if (
        not np.isfinite([negative_value, positive_value]).all()
        or negative_value < 0
        or positive_value < 0
    ):
        raise ValueError(f"Tolerances for {dimension} must be finite and non-negative.")
    return negative_value, positive_value


def evaluate_tolerance(
    measured: dict[str, float | None],
    nominal: dict[str, float],
    tolerances: dict[str, object],
) -> ToleranceEvaluation:
    """Evaluate length, width, and optional height against nominal limits.

    Each tolerance may be a symmetric number, or a mapping with ``neg_tol``
    and ``pos_tol`` values. An asymmetric ``{"neg_tol": ..., "pos_tol": ...}``
    mapping may also be used for every provided measurement.
    """
    allowed_dimensions = ("length", "width", "height")
    unknown_dimensions = set(measured) - {*allowed_dimensions, "unit"}
    if unknown_dimensions:
        raise ValueError(f"Unsupported measured dimensions: {sorted(unknown_dimensions)}")
    dimensions = [
        key for key in allowed_dimensions if key in measured and measured[key] is not None
    ]
    if not dimensions:
        raise ValueError("At least one dimension must be provided.")

    global_bounds = (
        "neg_tol" in tolerances or "pos_tol" in tolerances
    )
    results: dict[str, DimensionTolerance] = {}
    for dimension in dimensions:
        if dimension not in nominal:
            raise ValueError(f"Missing nominal value for {dimension}.")
        if global_bounds:
            tolerance_value: object = tolerances
        elif dimension in tolerances:
            tolerance_value = tolerances[dimension]
        else:
            raise ValueError(f"Missing tolerance for {dimension}.")

        measured_value = float(measured[dimension])
        nominal_value = float(nominal[dimension])
        if not np.isfinite([measured_value, nominal_value]).all():
            raise ValueError(f"Measured and nominal {dimension} values must be finite.")
        neg_tol, pos_tol = _tolerance_bounds(tolerance_value, dimension)
        lower_limit = nominal_value - neg_tol
        upper_limit = nominal_value + pos_tol
        deviation = measured_value - nominal_value
        status = "PASS" if lower_limit <= measured_value <= upper_limit else "FAIL"
        results[dimension] = {
            "lower_limit": lower_limit,
            "upper_limit": upper_limit,
            "deviation": deviation,
            "status": status,
        }

    overall_status = (
        "PASS"
        if all(result["status"] == "PASS" for result in results.values())
        else "FAIL"
    )
    return {"dimensions": results, "overall_status": overall_status}