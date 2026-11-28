"""Image decoding and lightweight 2D denoising before object segmentation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ImageSource: TypeAlias = str | Path | Image.Image | bytes | bytearray | memoryview


def load_image(source: ImageSource) -> np.ndarray:
    """Decode a path, PIL image, or upload buffer into a BGR uint8 array."""
    try:
        if isinstance(source, (str, Path)):
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unable to read image file: {source}")
            return image
        if isinstance(source, Image.Image):
            rgb_image = np.asarray(source.convert("RGB"))
        elif isinstance(source, (bytes, bytearray, memoryview)):
            with Image.open(BytesIO(bytes(source))) as pil_image:
                rgb_image = np.asarray(pil_image.convert("RGB"))
        else:
            raise TypeError("source must be a path, PIL.Image, or bytes-like buffer.")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The provided data is not a valid image.") from error

    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3 or rgb_image.size == 0:
        raise ValueError("The provided image must have non-empty RGB data.")
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)


def denoise_image(
    image: np.ndarray,
    method: str = "bilateral",
    kernel_size: int = 5,
) -> np.ndarray:
    """Apply Gaussian or edge-preserving bilateral denoising."""
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty grayscale or color image.")
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    if method == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    if method == "bilateral":
        return cv2.bilateralFilter(image, kernel_size, 75, 75)
    raise ValueError("method must be either 'gaussian' or 'bilateral'.")


def preprocess_pipeline(
    source: ImageSource,
    denoise_method: str = "bilateral",
) -> np.ndarray:
    """Decode and denoise an image for 2D segmentation and calibration."""
    return denoise_image(load_image(source), method=denoise_method)
