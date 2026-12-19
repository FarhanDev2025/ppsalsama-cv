"""Automated tests for D065 (Menu 3 Live Camera UI & Menu 4 4-Component Model Testing)."""

import importlib.util
from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.engine import Engine
from cv_lab.lab_store import LabStore
from cv_lab.vision import Detection, FaceDetector
from tests.test_d064_participants_menu2 import ConfigurableDetector, TexturedFakeCapture
from tests.test_lab import until


def test_d065_models_overview_and_isolated_tests(tmp_path):
    store = LabStore(tmp_path / "d065_models.sqlite3")
    engine = Engine()
    engine.detector = ConfigurableDetector([])
    with TestClient(create_app(engine, lab_store=store)) as client:
        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}

        # Overview endpoint
        r_ov = client.get("/api/lab/models-overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert set(ov.keys()) == {"yolov8", "deep_sort", "arcface", "landmark"}
        assert ov["yolov8"]["confidence_threshold"] == 0.4
        assert ov["deep_sort"]["identity_linked"] is False
        assert ov["arcface"]["statuses"]["INTEGRATED"] is False

        # Security guard on POST test routes
        assert client.post("/api/lab/test/yolov8", json={}).status_code == 403
        assert client.post("/api/lab/test/deepsort", json={}).status_code == 403
        assert client.post("/api/lab/test/landmark", json={}).status_code == 403

        # YOLOv8 test (synthetic blank when stopped)
        ry = client.post("/api/lab/test/yolov8", headers=headers, json={})
        assert ry.status_code == 200
        dy = ry.json()
        assert dy["status"] == "PASS"
        assert dy["mode"] == "synthetic_blank_tensor"
        assert dy["face_count"] == 0
        assert dy["detection_latency_ms"] >= 0.0

        # Deep SORT test (confirmation + occlusion + expiry/re-entry)
        rds = client.post("/api/lab/test/deepsort", headers=headers, json={})
        assert rds.status_code == 200
        dds = rds.json()
        assert dds["status"] == "PASS"
        assert dds["mode"] == "spatial_temporal"
        assert dds["confirmation_step"] == 3
        assert dds["occlusion_4frames_preserved"] is True
        assert dds["reentry_after_expiry_track_id"] != dds["initial_track_id"]
        assert dds["identity_linked"] is False

        # Landmark isolated test (honest NOT READY if OpenVINO absent, PASS if installed with weights)
        rlm = client.post("/api/lab/test/landmark", headers=headers, json={})
        assert rlm.status_code == 200
        dlm = rlm.json()
        assert dlm["isolated_subprocess"] is True
        assert dlm["integrated_into_camera_pipeline"] is False
        if importlib.util.find_spec("openvino") is not None and dlm["available"]:
            assert dlm["status"] == "PASS"
            assert dlm["input_shape"] == [1, 3, 48, 48]
            assert dlm["output_shape"] == [1, 10, 1, 1]
            assert dlm["numeric_valid"] is True
        else:
            assert dlm["status"] in ("NOT READY", "PASS")


def test_d065_telemetry_series_ai_fps_and_menu3_menu4_ui(tmp_path):
    store = LabStore(tmp_path / "d065_ui.sqlite3")
    cap = TexturedFakeCapture(brightness=120, textured=True)
    det = ConfigurableDetector([Detection((20, 20, 110, 110), 0.91)])
    engine = Engine(lambda i: cap)
    engine.detector = det

    with TestClient(create_app(engine, lab_store=store)) as client:
        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}

        assert client.post("/api/mode", json={"mode": "lab_active"}, headers=headers).status_code == 200
        assert client.post("/api/camera/start", json={}, headers=headers).status_code == 200
        until(lambda: engine.ai_frames >= 5)

        r_live_yolo = client.post("/api/lab/test/yolov8", headers=headers, json={})
        assert r_live_yolo.status_code == 200
        assert r_live_yolo.json()["mode"] == "live_observation"
        assert r_live_yolo.json()["face_count"] == 1

        ts = client.get("/api/lab/telemetry-series?limit=60").json()
        assert ts["count"] >= 4
        assert any(pt["ai_fps"] is not None for pt in ts["points"])

        assert client.post("/api/camera/stop", headers=headers).status_code == 200

        html = client.get("/").text
        for elem_id in (
            "m3DevicePreset",
            "m3QuickLab",
            "m3QuickMon",
            "m3KpiPrevFps",
            "m3KpiAiFps",
            "m3KpiGpu",
            "m3ChartPrevFps",
            "m3ChartAiFps",
            "m3ChartDetLat",
            "m3ChartTrkLat",
            "m3ChartCpu",
            "m3ChartRam",
            "runYoloTest",
            "runDeepSortTest",
            "runArcTest",
            "runLandmarkTest",
        ):
            assert f'id="{elem_id}"' in html
        assert "N/A" in html
