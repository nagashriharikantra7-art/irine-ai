import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import main


def test_live_websocket_returns_json_frame_measurements(monkeypatch) -> None:
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".jpg", frame)
    assert encoded_ok

    def fake_live_frame(received_frame: np.ndarray, **kwargs) -> dict:
        assert received_frame.shape == frame.shape
        assert kwargs["unit"] == "mm"
        assert kwargs["estimate_distance"] is True
        return {
            "objects": [
                {
                    "track_id": 3,
                    "class_name": "bottle",
                    "bbox": [4.0, 5.0, 20.0, 25.0],
                    "center": [12.0, 15.0],
                    "box_points": [[4.0, 5.0], [20.0, 5.0], [20.0, 25.0], [4.0, 25.0]],
                    "length": 20.0,
                    "width": 16.0,
                    "unit": "mm",
                    "status": "PASS",
                    "ppm": 4.0,
                }
            ],
            "ppm": 4.0,
            "calibration_source": "aruco_locked",
            "marker_corners": None,
            "latency_ms": 12.0,
            "frame_width": 48,
            "frame_height": 32,
        }

    monkeypatch.setattr(main, "run_live_frame", fake_live_frame)
    with TestClient(main.app) as client:
        with client.websocket_connect(
            "/ws/live?unit=mm&estimate_distance=true"
        ) as websocket:
            websocket.send_bytes(encoded.tobytes())
            response = websocket.receive_json()

    assert response["objects"][0]["track_id"] == 3
    assert response["objects"][0]["status"] == "PASS"
    assert response["frame_width"] == 48


def test_live_websocket_echoes_binary_packet_frame_id(monkeypatch) -> None:
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".jpg", frame)
    assert encoded_ok
    expected_frame_id = 9_876_543_210
    packet = (
        main.LIVE_FRAME_MAGIC
        + expected_frame_id.to_bytes(8, "big")
        + encoded.tobytes()
    )

    monkeypatch.setattr(
        main,
        "run_live_frame",
        lambda received_frame, **kwargs: {
            "objects": [],
            "calibration_source": "uncalibrated",
            "frame_width": received_frame.shape[1],
            "frame_height": received_frame.shape[0],
        },
    )
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/live?estimate_distance=false") as websocket:
            websocket.send_bytes(packet)
            response = websocket.receive_json()

    assert response["frame_id"] == expected_frame_id
    assert response["frame_width"] == 48
