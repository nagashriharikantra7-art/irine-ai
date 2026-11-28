import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from src.geometry import fit_oriented_bounding_box
from src.contour_extraction import extract_primary_contour


@pytest.mark.parametrize("angle", [0.0, 15.0, 37.0, 72.0, 118.0])
def test_oriented_box_dimensions_are_rotation_invariant(angle: float) -> None:
    points = cv2.boxPoints(((180.0, 160.0), (120.0, 60.0), angle))
    contour = np.rint(points).astype(np.int32).reshape(-1, 1, 2)

    box = fit_oriented_bounding_box(contour)

    assert box["length_px"] == pytest.approx(120.0, abs=1.5)
    assert box["width_px"] == pytest.approx(60.0, abs=1.5)
    assert box["box_points"].shape == (4, 2)
    assert len(box["center"]) == 2


def test_contour_extraction_erodes_mask_edges_by_one_pixel() -> None:
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[20:100, 30:130] = 255

    contour = extract_primary_contour(mask, min_area=0)

    assert contour is not None
    assert cv2.boundingRect(contour) == (31, 21, 98, 78)


def test_homography_measures_dimensions_in_rectified_millimeters() -> None:
    source_corners = np.array(
        [[20, 10], [220, 30], [190, 210], [40, 180]],
        dtype=np.float32,
    )
    destination_corners = np.array(
        [[0, 0], [100, 0], [100, 100], [0, 100]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(source_corners, destination_corners)
    object_mm = np.array(
        [[20, 30], [80, 30], [80, 60], [20, 60]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    pixels = cv2.perspectiveTransform(object_mm, np.linalg.inv(homography))
    contour = np.rint(pixels).astype(np.int32)

    geometry = fit_oriented_bounding_box(contour, homography=homography)

    assert geometry["length_mm"] == pytest.approx(60.0, abs=1.0)
    assert geometry["width_mm"] == pytest.approx(30.0, abs=1.0)
    assert geometry["box_points"].shape == (4, 2)