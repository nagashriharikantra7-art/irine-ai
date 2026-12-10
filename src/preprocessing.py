"""Image decoding and lightweight 2D denoising before object segmentation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Literal
from typing import TypeAlias

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ImageSource: TypeAlias = str | Path | Image.Image | bytes | bytearray | memoryview
BackgroundMode = Literal["off", "workspace_roi", "desk_subtraction"]
_BACKGROUND_LOCK = Lock()
_BARE_DESK_FRAME: np.ndarray | None = None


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


def capture_background(frame: np.ndarray) -> None:
    """Capture a bare-desk reference for later foreground isolation."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("Background reference must be a non-empty BGR image.")
    global _BARE_DESK_FRAME
    with _BACKGROUND_LOCK:
        _BARE_DESK_FRAME = frame.copy()


def get_background_reference() -> np.ndarray | None:
    """Return a copy of the locally captured bare-desk reference, if available."""
    with _BACKGROUND_LOCK:
        return None if _BARE_DESK_FRAME is None else _BARE_DESK_FRAME.copy()


def preprocess_frame(
    frame: np.ndarray,
    *,
    mode: BackgroundMode = "off",
    background_reference: np.ndarray | None = None,
    denoise_method: str = "bilateral",
    include_previews: bool = False,
) -> dict[str, np.ndarray | None]:
    """Prepare a same-resolution segmentation image and optional comparison previews."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must be a non-empty three-channel image.")
    if mode not in {"off", "workspace_roi", "desk_subtraction"}:
        raise ValueError("mode must be off, workspace_roi, or desk_subtraction.")
    denoised = frame.copy() if denoise_method == "none" else denoise_image(frame, denoise_method)
    filtered = denoised.copy()
    if mode == "workspace_roi":
        height, width = denoised.shape[:2]
        fade_x = max(1.0, width * 0.18)
        fade_y = max(1.0, height * 0.18)
        x = np.minimum(np.arange(width), np.arange(width)[::-1]).astype(np.float32)
        y = np.minimum(np.arange(height), np.arange(height)[::-1]).astype(np.float32)
        weight_x = 0.25 + 0.75 * np.clip(x / fade_x, 0.0, 1.0)
        weight_y = 0.25 + 0.75 * np.clip(y / fade_y, 0.0, 1.0)
        vignette = np.minimum(weight_y[:, None], weight_x[None, :])
        filtered = np.clip(denoised.astype(np.float32) * vignette[..., None], 0, 255).astype(np.uint8)
    elif mode == "desk_subtraction":
        if background_reference is None:
            background_reference = get_background_reference()
        if background_reference is None:
            raise ValueError("Capture a bare-desk frame before using desk subtraction.")
        reference = background_reference
        if reference.shape[:2] != denoised.shape[:2]:
            reference = cv2.resize(reference, (denoised.shape[1], denoised.shape[0]), interpolation=cv2.INTER_AREA)
        difference = cv2.absdiff(denoised, reference)
        difference = cv2.bilateralFilter(difference, 5, 50, 50)
        gray = cv2.cvtColor(difference, cv2.COLOR_BGR2GRAY)
        _, foreground = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
        filtered = cv2.bitwise_and(denoised, denoised, mask=foreground)
    result: dict[str, np.ndarray | None] = {"image": filtered}
    if include_previews:
        result["background_filtered"] = filtered.copy()
        result["noise_reduced"] = denoised.copy()
    return result
