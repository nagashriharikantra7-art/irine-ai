"""Primary object contour extraction from segmentation masks."""

import cv2
import numpy as np

from config.settings import MIN_CONTOUR_AREA


def extract_primary_contour(
    mask: np.ndarray,
    min_area: float = MIN_CONTOUR_AREA,
) -> np.ndarray | None:
    """Return the largest external contour whose area meets ``min_area``."""
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("mask must be a non-empty, single-channel array.")
    if not np.isfinite(min_area) or min_area < 0:
        raise ValueError("min_area must be a finite non-negative value.")

    binary_mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    erosion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.erode(binary_mask, erosion_kernel, iterations=1)
    found = cv2.findContours(
        binary_mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = found[-2]
    qualifying = [
        contour for contour in contours if cv2.contourArea(contour) >= min_area
    ]
    if not qualifying:
        return None
    contour = max(qualifying, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    return cv2.approxPolyDP(contour, 0.002 * perimeter, True)