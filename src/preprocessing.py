"""Image loading and preprocessing utilities for segmentation."""

from os import PathLike
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image

from config.calibration_config import DEFAULT_CAMERA_MATRIX, DEFAULT_DIST_COEFFS

ImageSource = (
    str | PathLike[str] | Image.Image | bytes | bytearray | memoryview | BinaryIO
)
_SUPPORTED_DIST_COEFF_COUNTS = {4, 5, 8, 12, 14}


def _validate_image(image: np.ndarray) -> None:
    """Raise when an image is empty or has an unsupported channel layout."""
    if image.size == 0 or image.ndim not in (2, 3):
        raise ValueError("Image must be non-empty and have two or three dimensions.")
    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ValueError("Image must have 1, 3, or 4 channels.")


def load_image(source: ImageSource) -> np.ndarray:
    """Load a path, PIL image, or encoded image buffer as a BGR image.

    Streamlit uploads are supported through their ``getvalue`` or ``read``
    methods. Invalid or undecodable input raises a descriptive exception.
    """
    if isinstance(source, Image.Image):
        rgb_image = np.asarray(source.convert("RGB"))
        return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    if isinstance(source, (str, PathLike)):
        image_path = Path(source)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode image file: {image_path}")
        return image

    if isinstance(source, (bytes, bytearray, memoryview)):
        encoded_image = bytes(source)
    else:
        getvalue = getattr(source, "getvalue", None)
        reader = getattr(source, "read", None)
        if callable(getvalue):
            encoded_image = getvalue()
        elif callable(reader):
            encoded_image = reader()
        else:
            raise TypeError(
                "source must be a path, PIL.Image, encoded bytes, or readable buffer."
            )
        if not isinstance(encoded_image, (bytes, bytearray, memoryview)):
            raise TypeError("Image buffer must return bytes.")
        encoded_image = bytes(encoded_image)

    if not encoded_image:
        raise ValueError("Image buffer is empty.")
    image = cv2.imdecode(np.frombuffer(encoded_image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image buffer.")
    return image


def undistort_image(
    image: np.ndarray,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
) -> np.ndarray:
    """Correct lens distortion when valid intrinsics and coefficients are given.

    If distortion coefficients are omitted or invalid, the original image is
    returned unchanged.
    """
    _validate_image(image)
    if dist_coeffs is None:
        return image

    try:
        coefficients = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return image
    if (
        coefficients.size not in _SUPPORTED_DIST_COEFF_COUNTS
        or not np.isfinite(coefficients).all()
    ):
        return image

    try:
        intrinsics = (
            DEFAULT_CAMERA_MATRIX
            if camera_matrix is None
            else np.asarray(camera_matrix, dtype=np.float64)
        )
    except (TypeError, ValueError):
        return image
    if (
        intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
        or intrinsics[0, 0] <= 0
        or intrinsics[1, 1] <= 0
    ):
        return image

    return cv2.undistort(image, intrinsics, coefficients)


def denoise_image(
    image: np.ndarray,
    method: str = "bilateral",
    kernel_size: int = 5,
) -> np.ndarray:
    """Reduce image noise using Gaussian or edge-preserving bilateral blur."""
    _validate_image(image)
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")

    if method == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    if method == "bilateral":
        return cv2.bilateralFilter(image, kernel_size, 75, 75)
    raise ValueError("method must be either 'gaussian' or 'bilateral'.")


def preprocess_pipeline(
    source: ImageSource,
    apply_undistort: bool = False,
    denoise_method: str = "bilateral",
) -> np.ndarray:
    """Load, optionally undistort, and denoise an image for downstream use."""
    image = load_image(source)
    if apply_undistort:
        image = undistort_image(image, DEFAULT_CAMERA_MATRIX, DEFAULT_DIST_COEFFS)
    return denoise_image(image, method=denoise_method)