# Automated Object Dimension Measurement Using Computer Vision and Geometry

Pipeline: Preprocessing -> YOLO Segmentation -> Contour & minAreaRect -> Calibration -> Tolerance Check -> Streamlit Dashboard

## macOS setup

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Prototype workflow

The dashboard accepts uploaded JPG/PNG/WEBP images or webcam input. The React
dashboard streams live webcam frames to a persistent tracker and renders the
dimension HUD directly on a canvas; Streamlit's **Live Real-Time Mode** uses
WebRTC for continuous video. Use **Generate & Run Sample Test Object** to
inspect a synthetic 50 mm ArUco marker and rotated rectangle without an
external image. Annotated still-image results can be saved to
`outputs/segmented_images/`; completed inspections are kept in the session
history and can be downloaded as CSV.

ArUco support is provided by `opencv-contrib-python`. For benchmark evaluation,
`src/dataset_utils.py` creates the ground-truth CSV template and evaluates
measurement results against labeled image rows.

## Dataset & Model Training Guide

### 1. Generate and print a calibration marker

Generate a `DICT_4X4_50` marker PNG, then print it at a measured 50 mm square
(disable “fit to page” scaling). Include it in the same plane as each object
during image capture.

```bash
python -c "from pathlib import Path; from src.prepare_yolo_dataset import generate_aruco_marker_png; generate_aruco_marker_png(Path('outputs/aruco_marker.png'), marker_id=0)"
```

### 2. Convert annotations and prepare splits

Export polygon annotations from MVTec D2S, COCO Instance Segmentation, or
Roboflow/CVAT as COCO JSON. Convert them to Ultralytics YOLO-Seg images and
labels:

```python
from pathlib import Path
from src.prepare_yolo_dataset import convert_coco_to_yolo_seg

convert_coco_to_yolo_seg(
    Path("data/source/instances.json"),
    Path("data/source/images"),
    Path("data/converted"),
)
```

To create train/validation/test splits, prepare a metadata CSV with
`object_id`, `object_class`, `image_path`, and `annotation_path` columns. Paths
may be absolute or relative to the CSV; annotations must be YOLO-Seg polygon
`.txt` files. Grouping by `object_id` (and keeping shared source images
together) prevents images of the same physical object from leaking across
splits.

```python
from pathlib import Path
from src.prepare_yolo_dataset import split_dataset_by_object

split_dataset_by_object(
    Path("data/metadata.csv"),
    Path("data/dataset.yaml"),
)
```

The generated dataset uses `train/images`, `train/labels`,
`validation/images`, `validation/labels`, and `test/images`, `test/labels`.
COCO conversion writes contiguous class IDs in category-ID order; metadata
splitting rewrites labels to the sorted `object_class` mapping it places in
`dataset.yaml`. MVTec D2S (21,000 images / 60 product classes) and COCO are
segmentation benchmarks; VGM's 221 RGB images with width/height and camera
distance labels are intended for physical measurement validation.

### 3. Train and evaluate YOLO segmentation

Install dependencies from `requirements.txt`, prepare `data/dataset.yaml`, and
run:

```bash
python src/train_segmentation.py \
  --data data/dataset.yaml \
  --model yolov8n-seg.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 16
```

The script fine-tunes the segmentation model, logs mask Precision, Recall,
mAP50, and mAP50-95 on configured validation and test splits, and copies
Ultralytics' best checkpoint to `models/segmentation/best.pt` for the InspectAI
dashboard.

### 4. Evaluate physical dimension error

Create a ground-truth CSV using `create_ground_truth_template`, fill in image
paths and actual dimensions in millimeters, and evaluate with the calibrated
pixels-per-millimeter scale:

```bash
python -c "from pathlib import Path; from src.dataset_utils import evaluate_dataset_csv; print(evaluate_dataset_csv(Path('data/ground_truth.csv'), pixels_per_mm=5.0))"
```

The report includes overall mean absolute error, mean percentage error, and
the percentage of measured dimensions within the project's default ±2 mm
tolerance. Use VGM or custom captured-object ground truth for physical
measurement validation; segmentation labels alone do not provide real-world
dimensions.

## Decoupled API and React dashboard

The reusable workflow in `src/pipeline.py` powers both the REST API and the
Streamlit fallback. Inspection history is stored locally in
`outputs/inspections.db`.

Install the Python dependencies once from the repository root, then start the
FastAPI backend:

```bash
source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8001
```

In another terminal, install and start the Vite frontend:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite proxies `/api`
requests and `/ws/live` frames to the backend on port 8001. If port 8000 is
available, change the backend command and both proxy targets in
`frontend/vite.config.ts` to 8000. The API allows both localhost frontend
origins. The first inference may download the fallback YOLO weights.
The original Streamlit interface remains available with
`streamlit run app.py`.

The segmentation selector defaults to **Universal Any-Object (YOLO + FastSAM)**:
it tries YOLO26n segmentation, falls back to YOLOv8n segmentation, then uses a
center-point FastSAM prompt for unknown or undetected objects. Choose **Custom
Trained (best.pt)** to use the project-specific checkpoint instead.

Live mode retains ArUco-derived pixels-per-millimeter scale between frames
while the marker is temporarily occluded. The React camera sends one resized
frame at a time to avoid building an inference backlog; the browser redraws the
latest tracked boxes and dimension pills at display refresh rate. Actual
inference latency depends on the selected model and available hardware.
