from io import BytesIO

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")

from src.preprocessing import (
    capture_background,
    denoise_image,
    load_image,
    preprocess_frame,
    preprocess_pipeline,
)


def test_load_image_converts_pil_and_upload_bytes_to_bgr() -> None:
    rgb = np.zeros((8, 10, 3), dtype=np.uint8)
    rgb[:, :] = (10, 80, 220)
    image = Image.fromarray(rgb)
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    pil_result = load_image(image)
    bytes_result = load_image(buffer.getvalue())

    assert pil_result.shape == (8, 10, 3)
    assert pil_result[0, 0].tolist() == [220, 80, 10]
    np.testing.assert_array_equal(pil_result, bytes_result)


def test_preprocess_pipeline_denoises_and_rejects_bad_methods() -> None:
    source = np.full((24, 24, 3), 127, dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".png", source)
    assert encoded_ok

    result = preprocess_pipeline(encoded.tobytes(), denoise_method="gaussian")

    assert result.shape == source.shape
    with pytest.raises(ValueError, match="method"):
        denoise_image(source, method="median")


def test_preprocessing_modes_preserve_coordinates_and_resolution() -> None:
    source = np.full((100, 160, 3), 90, dtype=np.uint8)
    off = preprocess_frame(source, mode="off", denoise_method="none")
    roi = preprocess_frame(source, mode="workspace_roi", denoise_method="none")
    assert off["image"].shape == source.shape
    np.testing.assert_array_equal(off["image"], source)
    assert roi["image"].shape == source.shape
    assert roi["image"][50, 80, 0] == source[50, 80, 0]
    assert roi["image"][0, 0, 0] < source[0, 0, 0]
    assert roi["image"][50, 80, 0] > roi["image"][0, 0, 0]


def test_desk_subtraction_captures_reference_and_keeps_frame_geometry() -> None:
    reference = np.full((80, 120, 3), 70, dtype=np.uint8)
    current = reference.copy()
    current[25:55, 40:85] = (190, 190, 190)
    capture_background(reference)
    result = preprocess_frame(current, mode="desk_subtraction", denoise_method="none", include_previews=True)
    assert result["image"].shape == current.shape
    assert result["background_filtered"].shape == current.shape
    assert result["noise_reduced"].shape == current.shape
    assert result["image"][40, 60].sum() > 0
    assert result["image"][5, 5].sum() == 0
