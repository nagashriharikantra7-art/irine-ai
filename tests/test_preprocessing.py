from io import BytesIO

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")

from src.preprocessing import denoise_image, load_image, preprocess_pipeline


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
