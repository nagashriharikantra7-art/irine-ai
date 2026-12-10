"""Prepare COCO polygon and object-grouped data for YOLO segmentation.

MVTec D2S, COCO Instance Segmentation, and Roboflow/CVAT polygon exports can
be converted to Ultralytics segmentation labels with
``convert_coco_to_yolo_seg``. Keep all views of a physical object in a single
split with ``split_dataset_by_object`` to avoid object leakage.
"""

import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
import yaml


def _safe_relative_path(value: str, *, field_name: str) -> Path:
    """Validate a dataset-relative path and prevent escaping its root."""
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{field_name} must be a safe relative path: {value!r}.")
    return Path(*relative.parts)


def _category_mapping(categories: list[dict[str, Any]]) -> dict[int, int]:
    """Map original COCO category IDs to contiguous YOLO class IDs."""
    category_ids = sorted({int(category["id"]) for category in categories})
    if len(category_ids) != len(categories):
        raise ValueError("COCO category IDs must be unique.")
    return {category_id: index for index, category_id in enumerate(category_ids)}


def convert_coco_to_yolo_seg(
    coco_json_path: Path,
    images_dir: Path,
    output_dir: Path,
) -> None:
    """Convert COCO polygon instances into normalized YOLO segmentation files.

    The output contains ``images/`` and ``labels/`` directories. Image
    filenames and relative subdirectories are preserved; each label row
    contains ``class_id x1 y1 x2 y2 ...`` with coordinates normalized to
    image width and height. Disconnected polygon components are represented
    as separate YOLO instance rows. RLE annotations are rejected rather than
    silently omitted.
    """
    coco_json_path = Path(coco_json_path)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    with coco_json_path.open("r", encoding="utf-8") as annotation_file:
        coco: Any = json.load(annotation_file)
    if not isinstance(coco, dict):
        raise ValueError("COCO annotation file must contain a JSON object.")

    images = coco.get("images")
    categories = coco.get("categories")
    annotations = coco.get("annotations")
    if not isinstance(images, list) or not isinstance(categories, list):
        raise ValueError("COCO file must contain 'images' and 'categories' lists.")
    if not isinstance(annotations, list):
        raise ValueError("COCO file must contain an 'annotations' list.")
    class_ids = _category_mapping(categories)
    image_ids = {int(image["id"]) for image in images}

    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        if not isinstance(annotation, dict):
            raise ValueError("Each COCO annotation must be a JSON object.")
        image_id = int(annotation["image_id"])
        if image_id not in image_ids:
            raise ValueError(f"Annotation references unknown image id {image_id}.")
        annotations_by_image[image_id].append(annotation)

    output_images = output_dir / "images"
    output_labels = output_dir / "labels"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)
    seen_destinations: set[Path] = set()
    seen_label_destinations: set[Path] = set()

    for image_info in images:
        image_id = int(image_info["id"])
        relative_image = _safe_relative_path(
            str(image_info["file_name"]),
            field_name="COCO image file_name",
        )
        source_path = images_dir / relative_image
        if not source_path.is_file():
            raise FileNotFoundError(f"COCO image does not exist: {source_path}")

        width = int(image_info.get("width") or 0)
        height = int(image_info.get("height") or 0)
        if width <= 0 or height <= 0:
            image = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Unable to read image dimensions: {source_path}")
            height, width = image.shape[:2]

        destination_image = output_images / relative_image
        destination_label = (output_labels / relative_image).with_suffix(".txt")
        if destination_image in seen_destinations:
            raise ValueError(f"Multiple COCO images resolve to {destination_image}.")
        if destination_label in seen_label_destinations:
            raise ValueError(f"Multiple COCO images resolve to {destination_label}.")
        seen_destinations.add(destination_image)
        seen_label_destinations.add(destination_label)
        destination_image.parent.mkdir(parents=True, exist_ok=True)
        destination_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_image)

        label_rows: list[str] = []
        for annotation in annotations_by_image.get(image_id, []):
            category_id = int(annotation["category_id"])
            if category_id not in class_ids:
                raise ValueError(
                    f"Annotation references unknown category id {category_id}."
                )
            segmentation = annotation.get("segmentation")
            if isinstance(segmentation, dict):
                raise ValueError(
                    f"Image {image_id} has RLE segmentation; polygon annotations are required."
                )
            if not isinstance(segmentation, list):
                raise ValueError(f"Image {image_id} has an invalid polygon segmentation.")

            for polygon in segmentation:
                coordinates = np.asarray(polygon, dtype=np.float64)
                if (
                    coordinates.ndim != 1
                    or coordinates.size < 6
                    or coordinates.size % 2 != 0
                    or not np.isfinite(coordinates).all()
                ):
                    continue
                points = coordinates.reshape(-1, 2)
                normalized = points / np.array([width, height], dtype=np.float64)
                normalized = np.clip(normalized, 0.0, 1.0)
                flattened = " ".join(f"{coordinate:.6f}" for coordinate in normalized.ravel())
                label_rows.append(f"{class_ids[category_id]} {flattened}")

        destination_label.write_text(
            "\n".join(label_rows) + ("\n" if label_rows else ""),
            encoding="utf-8",
        )


def _read_split_rows(metadata_csv: Path) -> list[dict[str, str]]:
    """Read and validate metadata rows required for grouping and copying."""
    with Path(metadata_csv).open("r", newline="", encoding="utf-8-sig") as metadata_file:
        reader = csv.DictReader(metadata_file)
        required = {"object_id", "object_class", "image_path", "annotation_path"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            missing = required - set(reader.fieldnames or [])
            raise ValueError(
                f"Metadata CSV is missing columns: {', '.join(sorted(missing))}."
            )
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError("Metadata CSV contains no object rows.")
    return rows


def _component_groups(
    rows: list[dict[str, str]],
    metadata_dir: Path,
) -> list[list[int]]:
    """Group rows connected by a shared object ID or source image."""
    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    owner_by_object: dict[str, int] = {}
    owner_by_image: dict[Path, int] = {}
    for index, row in enumerate(rows):
        object_id = (row.get("object_id") or "").strip()
        image_value = (row.get("image_path") or "").strip()
        annotation_value = (row.get("annotation_path") or "").strip()
        if not object_id or not image_value or not annotation_value:
            raise ValueError(
                f"Metadata row {index + 2} requires object_id, image_path, "
                "and annotation_path."
            )

        image_path = Path(image_value)
        if not image_path.is_absolute():
            image_path = metadata_dir / image_path
        image_key = image_path.resolve()

        previous = owner_by_object.setdefault(object_id, index)
        union(index, previous)
        previous_image = owner_by_image.setdefault(image_key, index)
        union(index, previous_image)

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        grouped[find(index)].append(index)
    return list(grouped.values())


def _assign_groups(
    groups: list[list[int]],
    ratios: tuple[float, float, float],
) -> list[list[int]]:
    """Deterministically assign whole connected groups near target ratios."""
    rng = random.Random(42)
    shuffled_groups = groups.copy()
    rng.shuffle(shuffled_groups)
    shuffled_groups.sort(key=len, reverse=True)

    total_rows = sum(map(len, groups))
    targets = [ratio * total_rows for ratio in ratios]
    assigned: list[list[int]] = [[], [], []]
    counts = [0, 0, 0]
    for group in shuffled_groups:
        available = [index for index, ratio in enumerate(ratios) if ratio > 0]
        split_index = min(
            available,
            key=lambda index: (
                (counts[index] + len(group) - targets[index]) ** 2
                - (counts[index] - targets[index]) ** 2
            ),
        )
        assigned[split_index].extend(group)
        counts[split_index] += len(group)
    return assigned


def _valid_yolo_label(label_path: Path, class_id: int) -> list[str]:
    """Read polygon rows and reassign their class to the metadata class."""
    if not label_path.is_file():
        raise FileNotFoundError(f"YOLO segmentation annotation does not exist: {label_path}")
    output: list[str] = []
    for line_number, raw_line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = raw_line.split()
        if not values:
            continue
        if len(values) < 7 or (len(values) - 1) % 2 != 0:
            raise ValueError(
                f"{label_path}:{line_number} is not a YOLO polygon label."
            )
        try:
            source_class_id = float(values[0])
            coordinates = np.asarray([float(value) for value in values[1:]])
        except ValueError as error:
            raise ValueError(
                f"{label_path}:{line_number} contains non-numeric label values."
            ) from error
        if (
            not np.isfinite(source_class_id)
            or source_class_id < 0
            or not source_class_id.is_integer()
            or not np.isfinite(coordinates).all()
            or np.any(coordinates < 0)
            or np.any(coordinates > 1)
        ):
            raise ValueError(
                f"{label_path}:{line_number} has coordinates outside [0, 1]."
            )
        output.append(
            f"{class_id} " + " ".join(f"{coordinate:.6f}" for coordinate in coordinates)
        )
    return output


def split_dataset_by_object(
    metadata_csv: Path,
    output_data_yaml: Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
) -> None:
    """Create object-disjoint YOLO image/label splits and a dataset YAML.

    The metadata CSV must contain ``object_id``, ``object_class``,
    ``image_path``, and ``annotation_path`` columns. Annotation paths must
    point to YOLO segmentation polygon text files. Images and labels are
    copied under ``train/images`` and ``train/labels`` (and equivalent
    validation/test folders). Rows sharing either a physical object ID or a
    source image are kept in the same split.
    """
    ratios = (float(train_ratio), float(val_ratio), float(test_ratio))
    if (
        not np.isfinite(ratios).all()
        or any(ratio < 0 for ratio in ratios)
        or not np.isclose(sum(ratios), 1.0, atol=1e-8)
        or ratios[0] <= 0
    ):
        raise ValueError(
            "Split ratios must be finite, non-negative, sum to 1, and include training data."
        )

    metadata_csv = Path(metadata_csv)
    output_data_yaml = Path(output_data_yaml)
    rows = _read_split_rows(metadata_csv)
    groups = _component_groups(rows, metadata_csv.parent)
    split_indices = _assign_groups(groups, ratios)
    split_names = ("train", "validation", "test")
    dataset_root = output_data_yaml.parent.resolve()

    class_names = sorted(
        {
            (row.get("object_class") or "").strip()
            for row in rows
            if (row.get("object_class") or "").strip()
        }
    )
    if not class_names:
        raise ValueError("Metadata CSV must provide at least one object_class.")
    class_ids = {name: index for index, name in enumerate(class_names)}

    row_split = {
        row_index: split_names[split_index]
        for split_index, indices in enumerate(split_indices)
        for row_index in indices
    }
    output_images: dict[tuple[str, Path], Path] = {}
    output_label_rows: dict[tuple[str, Path], list[str]] = defaultdict(list)
    processed_annotations: set[tuple[tuple[str, Path], Path, int]] = set()
    for split_name in split_names:
        for kind in ("images", "labels"):
            (dataset_root / split_name / kind).mkdir(parents=True, exist_ok=True)

    for row_index, row in enumerate(rows):
        split_name = row_split[row_index]
        source_image = Path(row["image_path"])
        if not source_image.is_absolute():
            source_image = metadata_csv.parent / source_image
        source_image = source_image.resolve()
        if not source_image.is_file():
            raise FileNotFoundError(f"Dataset image does not exist: {source_image}")

        relative_key = Path(
            hashlib.sha256(str(source_image).encode("utf-8")).hexdigest()[:12]
            + source_image.suffix.lower()
        )
        image_key = (split_name, source_image)
        if image_key not in output_images:
            destination_image = (
                dataset_root / split_name / "images" / relative_key
            )
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, destination_image)
            output_images[image_key] = destination_image

        source_label = Path(row["annotation_path"])
        if not source_label.is_absolute():
            source_label = metadata_csv.parent / source_label
        source_label = source_label.resolve()
        object_class = (row.get("object_class") or "").strip()
        if not object_class:
            raise ValueError(f"Metadata row {row_index + 2} has an empty object_class.")
        annotation_key = (image_key, source_label, class_ids[object_class])
        if annotation_key in processed_annotations:
            continue
        processed_annotations.add(annotation_key)
        output_label_rows[image_key].extend(
            _valid_yolo_label(source_label, class_ids[object_class])
        )

    for image_key, destination_image in output_images.items():
        split_name, _ = image_key
        destination_label = (
            dataset_root
            / split_name
            / "labels"
            / f"{destination_image.stem}.txt"
        )
        destination_label.parent.mkdir(parents=True, exist_ok=True)
        lines = output_label_rows[image_key]
        destination_label.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )

    data_config = {
        "path": str(dataset_root),
        "train": "train/images",
        "val": "validation/images",
        "test": "test/images",
        "names": {index: name for name, index in class_ids.items()},
    }
    output_data_yaml.parent.mkdir(parents=True, exist_ok=True)
    with output_data_yaml.open("w", encoding="utf-8") as yaml_file:
        yaml.safe_dump(data_config, yaml_file, sort_keys=False, allow_unicode=True)


def generate_aruco_marker_png(
    output_path: Path,
    marker_id: int = 0,
    pixel_size: int = 400,
) -> None:
    """Save a printable DICT_4X4_50 marker PNG for object data collection."""
    if marker_id < 0 or marker_id >= 50:
        raise ValueError("marker_id must be between 0 and 49 for DICT_4X4_50.")
    if pixel_size <= 0:
        raise ValueError("pixel_size must be positive.")
    if not hasattr(cv2, "aruco"):
        raise RuntimeError(
            "OpenCV ArUco support is unavailable; install opencv-contrib-python."
        )

    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    if hasattr(aruco, "generateImageMarker"):
        marker = aruco.generateImageMarker(dictionary, marker_id, pixel_size)
    else:
        marker = np.zeros((pixel_size, pixel_size), dtype=np.uint8)
        aruco.drawMarker(dictionary, marker_id, pixel_size, marker, 1)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), marker):
        raise OSError(f"Unable to write ArUco marker PNG: {output_path}")
