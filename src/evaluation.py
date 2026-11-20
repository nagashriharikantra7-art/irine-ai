"""Measurement error metrics against ground-truth dimensions."""

from collections.abc import Mapping
from typing import TypedDict

import numpy as np


class MeasurementErrors(TypedDict):
    """Absolute and percentage errors with their mean absolute error."""

    absolute_errors: dict[str, float]
    percentage_errors: dict[str, float]
    mae: float


def compute_measurement_errors(
    predicted: dict[str, float | None],
    ground_truth: dict[str, float | None],
) -> MeasurementErrors:
    """Compute absolute, percentage, and mean absolute measurement errors.

    Dimensions present in both mappings are evaluated. Ground-truth values
    must be non-zero for percentage error to be defined.
    """
    if not isinstance(predicted, Mapping) or not isinstance(ground_truth, Mapping):
        raise TypeError("predicted and ground_truth must be mappings.")
    dimensions = [
        key
        for key in ("length", "width", "height")
        if key in predicted
        and key in ground_truth
        and predicted[key] is not None
        and ground_truth[key] is not None
    ]
    if not dimensions:
        raise ValueError("No dimensions are shared by predicted and ground_truth.")

    absolute_errors: dict[str, float] = {}
    percentage_errors: dict[str, float] = {}
    for dimension in dimensions:
        predicted_value = float(predicted[dimension])
        truth_value = float(ground_truth[dimension])
        if not np.isfinite([predicted_value, truth_value]).all():
            raise ValueError(f"Values for {dimension} must be finite.")
        if truth_value == 0:
            raise ValueError(f"Ground-truth value for {dimension} cannot be zero.")
        absolute_error = abs(predicted_value - truth_value)
        absolute_errors[dimension] = float(absolute_error)
        percentage_errors[dimension] = float(absolute_error / abs(truth_value) * 100.0)

    mae = float(np.mean(list(absolute_errors.values())))
    return {
        "absolute_errors": absolute_errors,
        "percentage_errors": percentage_errors,
        "mae": mae,
    }