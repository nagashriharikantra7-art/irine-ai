import csv
import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("cv2")
pytest.importorskip("yaml")

from src.prepare_yolo_dataset import (
    convert_coco_to_yolo_seg,
    split_dataset_by_object,
)


def test_convert_coco_polygons_to_normalized_yolo_labels(tmp_path: Path) -> None:
    images_dir = tmp_path / "source-images"
    images_dir.mkdir()
    (images_dir / "part.png").write_bytes(b"fixture image")
    coco_path = tmp_path / "instances.json"
    coco_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 3, "file_name": "part.png", "width": 100, "height": 50}
                ],
                "categories": [{"id": 12, "name": "part"}],
                "annotations": [
                    {
                        "image_id": 3,
                        "category_id": 12,
                        "segmentation": [[10, 5, 90, 5, 90, 45, 10, 45]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    output = tmp_path / "converted"
    convert_coco_to_yolo_seg(coco_path, images_dir, output)

    label = (output / "labels" / "part.txt").read_text(encoding="utf-8").strip()
    assert label == (
        "0 0.100000 0.100000 0.900000 0.100000 "
        "0.900000 0.900000 0.100000 0.900000"
    )
    assert (output / "images" / "part.png").is_file()


def test_split_keeps_all_views_of_physical_object_together(tmp_path: Path) -> None:
    rows = []
    image_paths: dict[str, Path] = {}
    for index in range(10):
        image_path = tmp_path / f"object-{index}.png"
        image_path.write_bytes(b"fixture image")
        annotation_path = tmp_path / f"object-{index}.txt"
        annotation_path.write_text(
            "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n",
            encoding="utf-8",
        )
        rows.append(
            {
                "object_id": f"object-{index}",
                "object_class": "widget",
                "image_path": image_path.name,
                "annotation_path": annotation_path.name,
            }
        )
        image_paths[image_path.name] = image_path

    second_view = tmp_path / "object-0-view-2.png"
    second_view.write_bytes(b"fixture image")
    second_annotation = tmp_path / "object-0-view-2.txt"
    second_annotation.write_text(
        "0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n",
        encoding="utf-8",
    )
    rows.append(
        {
            "object_id": "object-0",
            "object_class": "widget",
            "image_path": second_view.name,
            "annotation_path": second_annotation.name,
        }
    )
    image_paths[second_view.name] = second_view

    metadata_path = tmp_path / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    yaml_path = tmp_path / "dataset" / "dataset.yaml"
    split_dataset_by_object(metadata_path, yaml_path)

    object_zero_splits = []
    for split_name in ("train", "validation", "test"):
        split_images = yaml_path.parent / split_name / "images"
        for image_name in ("object-0.png", "object-0-view-2.png"):
            digest = hashlib.sha256(
                str(image_paths[image_name].resolve()).encode("utf-8")
            ).hexdigest()[:12]
            output_image = split_images / f"{digest}.png"
            if output_image.is_file():
                object_zero_splits.append(split_name)
    assert len(object_zero_splits) == 2
    assert len(set(object_zero_splits)) == 1

    import yaml

    data_config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert data_config["train"] == "train/images"
    assert data_config["val"] == "validation/images"
    assert data_config["test"] == "test/images"
    assert data_config["names"] == {0: "widget"}
