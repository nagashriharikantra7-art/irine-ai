"""Default camera calibration and ArUco marker settings."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

FX = 1.0
FY = 1.0
CX = 0.0
CY = 0.0

DEFAULT_CAMERA_MATRIX = np.array(
    [[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
"""Placeholder pinhole intrinsics; replace with values calibrated for the camera."""

DEFAULT_DIST_COEFFS = np.zeros((1, 5), dtype=np.float64)
"""Default radial and tangential lens distortion coefficients."""

ARUCO_DICT_NAME = "DICT_4X4_50"
"""OpenCV ArUco dictionary used for calibration markers."""

DEFAULT_MARKER_SIZE_MM = 50.0
"""Default physical side length of an ArUco marker, in millimeters."""

DEFAULT_MANUAL_PPM = 5.0
"""Default manual scale in pixels per millimeter."""

_SUPPORTED_DIST_COEFF_COUNTS = {4, 5, 8, 12, 14}


def load_calibration(
    path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load camera intrinsics and distortion coefficients from YAML or JSON.

    A missing path or file returns copies of the defaults. Calibration files
    may provide a 3x3 ``camera_matrix`` and ``dist_coeffs`` array, or the
    individual ``fx``, ``fy``, ``cx``, and ``cy`` intrinsic values. Missing
    distortion coefficients default to zero.

    Raises:
        ValueError: If the file format or calibration values are invalid.
    """
    if path is None:
        return DEFAULT_CAMERA_MATRIX.copy(), DEFAULT_DIST_COEFFS.copy()

    calibration_path = Path(path)
    suffix = calibration_path.suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ValueError("Calibration file must have a .yaml, .yml, or .json extension.")
    if not calibration_path.is_file():
        return DEFAULT_CAMERA_MATRIX.copy(), DEFAULT_DIST_COEFFS.copy()

    content = calibration_path.read_text(encoding="utf-8")
    if suffix == ".json":
        data: Any = json.loads(content)
    else:
        data = yaml.safe_load(content)
    if not isinstance(data, dict):
        raise ValueError("Calibration file must contain a mapping of parameters.")

    intrinsic_keys = {"fx", "fy", "cx", "cy"}
    provided_intrinsics = intrinsic_keys.intersection(data)
    if "camera_matrix" in data:
        camera_matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
    elif provided_intrinsics:
        if provided_intrinsics != intrinsic_keys:
            missing = ", ".join(sorted(intrinsic_keys - provided_intrinsics))
            raise ValueError(f"Calibration file is missing intrinsic values: {missing}.")
        camera_matrix = np.array(
            [
                [data["fx"], 0.0, data["cx"]],
                [0.0, data["fy"], data["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    else:
        camera_matrix = DEFAULT_CAMERA_MATRIX.copy()

    if camera_matrix.shape != (3, 3) or not np.isfinite(camera_matrix).all():
        raise ValueError("camera_matrix must be a finite 3x3 matrix.")
    if camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0:
        raise ValueError("Camera focal lengths fx and fy must be positive.")

    raw_dist_coeffs = data.get("dist_coeffs", data.get("distortion_coefficients"))
    if raw_dist_coeffs is None:
        dist_coeffs = DEFAULT_DIST_COEFFS.copy()
    else:
        dist_coeffs = np.asarray(raw_dist_coeffs, dtype=np.float64).reshape(1, -1)
        if dist_coeffs.shape[1] not in _SUPPORTED_DIST_COEFF_COUNTS:
            raise ValueError(
                "dist_coeffs must contain 4, 5, 8, 12, or 14 coefficients."
            )
        if not np.isfinite(dist_coeffs).all():
            raise ValueError("dist_coeffs must contain only finite values.")

    return camera_matrix, dist_coeffs