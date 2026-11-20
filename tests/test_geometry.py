import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.geometry import fit_oriented_bounding_box


@pytest.mark.parametrize("angle", [0.0, 15.0, 37.0, 72.0, 118.0])
def test_oriented_box_dimensions_are_rotation_invariant(angle: float) -> None:
    points = cv2.boxPoints(((180.0, 160.0), (120.0, 60.0), angle))
    contour = np.rint(points).astype(np.int32).reshape(-1, 1, 2)

    box = fit_oriented_bounding_box(contour)

    assert box["length_px"] == pytest.approx(120.0, abs=1.5)
    assert box["width_px"] == pytest.approx(60.0, abs=1.5)
    assert box["box_points"].shape == (4, 2)
    assert len(box["center"]) == 2