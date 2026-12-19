"""Automated tests for D064 (Menu 2 participant registration & 5-pose quality inspection)."""

import json
import sqlite3
import time
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.engine import Engine
from cv_lab.lab_store import LabStore
from cv_lab.vision import Detection
from tests.test_lab import until


class TexturedFakeCapture:
    """Deterministic textured capture (non-zero Laplacian variance) for synthetic quality tests."""

    def __init__(self, brightness=115, textured=True):
        self.released = False
        self.brightness = brightness
        self.textured = textured

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, *args):
        return 30.0

    def read(self):
        time.sleep(0.005)
        frame = np.full((120, 160, 3), self.brightness, dtype=np.uint8)
        if self.textured:
            yy, xx = np.indices((120, 160))
            checker = ((xx // 4 + yy // 4) % 2) * 50
            frame[:, :, :] = np.clip(self.brightness - 25 + checker, 0, 255)[..., None]
        return True, frame

    def release(self):
        self.released = True


class ConfigurableDetector:
    info = {
        "name": "synthetic-yolo",
        "provider": "CPUExecutionProvider",
        "input_size": 640,
        "threads": 2,
        "confidence_threshold": 0.4,
        "nms_iou_threshold": 0.45,
    }

    def __init__(self, detections=None):
        self.detections = list(detections or [])

    def detect(self, frame):
        return list(self.detections)


def test_d064_participant_crud_validation_search_filter_and_dashboard_sync(tmp_path):
    db_file = tmp_path / "d064_crud.sqlite3"
    store = LabStore(db_file)

    with TestClient(create_app(Engine(), lab_store=store)) as client:
        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}

        # Guard: missing CSRF token rejected
        assert client.post(
            "/api/lab/participants",
            json={"participant_id": "Uji-001", "full_name": "Ahmad", "test_class": "X-A"},
        ).status_code == 403

        # Required field & ID format validation
        assert client.post(
            "/api/lab/participants",
            headers=headers,
            json={"participant_id": " ", "full_name": "Ahmad", "test_class": "X-A"},
        ).status_code == 422
        assert client.post(
            "/api/lab/participants",
            headers=headers,
            json={"participant_id": "Uji-001", "full_name": "A", "test_class": "X-A"},
        ).status_code == 422

        # Register 2 participants
        r1 = client.post(
            "/api/lab/participants",
            headers=headers,
            json={"participant_id": "Uji-001", "full_name": "Ahmad Fauzi", "test_class": "X-IPA-1", "is_active": True},
        )
        assert r1.status_code == 201
        p1 = r1.json()["participant"]
        assert p1["participant_id"] == "Uji-001"
        assert p1["created_at"]
        assert p1["poses_passed_count"] == 0

        # Duplicate ID rejected (case-insensitive)
        r_dup = client.post(
            "/api/lab/participants",
            headers=headers,
            json={"participant_id": "uji-001", "full_name": "Nama Lain", "test_class": "X-IPA-1"},
        )
        assert r_dup.status_code == 409

        r2 = client.post(
            "/api/lab/participants",
            headers=headers,
            json={"participant_id": "Uji-002", "full_name": "Budi Santoso", "test_class": "X-IPA-2", "is_active": True},
        )
        assert r2.status_code == 201

        # Dashboard summary reflects counts immediately
        ds = client.get("/api/lab/dashboard-summary").json()["local_store"]
        assert ds["participant_count"] == 2
        assert ds["active_participant_count"] == 2

        # Edit participant
        r_edit = client.put(
            "/api/lab/participants/Uji-002",
            headers=headers,
            json={"full_name": "Budi Rahman", "test_class": "XI-IPA-1", "is_active": True},
        )
        assert r_edit.status_code == 200
        assert r_edit.json()["participant"]["full_name"] == "Budi Rahman"
        assert r_edit.json()["participant"]["created_at"] == r2.json()["participant"]["created_at"]

        # Search by name & ID, filter by class & status
        assert len(client.get("/api/lab/participants?q=fauzi").json()["items"]) == 1
        assert len(client.get("/api/lab/participants?q=Uji-002").json()["items"]) == 1
        assert len(client.get("/api/lab/participants?test_class=XI-IPA-1").json()["items"]) == 1

        # Deactivate Uji-002
        r_deact = client.patch(
            "/api/lab/participants/Uji-002/status",
            headers=headers,
            json={"is_active": False},
        )
        assert r_deact.status_code == 200
        assert r_deact.json()["participant"]["is_active"] is False
        assert len(client.get("/api/lab/participants?status=active").json()["items"]) == 1
        assert len(client.get("/api/lab/participants?status=inactive").json()["items"]) == 1
        assert client.get("/api/lab/dashboard-summary").json()["local_store"]["active_participant_count"] == 1

        # Delete Uji-002 and check 404 on unknown ID
        assert client.delete("/api/lab/participants/Uji-002", headers=headers).status_code == 200
        assert client.delete("/api/lab/participants/Uji-002", headers=headers).status_code == 404
        assert client.get("/api/lab/dashboard-summary").json()["local_store"]["participant_count"] == 1

    # Simulate server restart (new LabStore + new create_app on same SQLite file)
    restarted_store = LabStore(db_file)
    with TestClient(create_app(Engine(), lab_store=restarted_store)) as client2:
        items = client2.get("/api/lab/participants").json()["items"]
        assert len(items) == 1
        assert items[0]["participant_id"] == "Uji-001"


def test_d064_five_pose_quality_checks_and_no_biometric_storage(tmp_path):
    db_file = tmp_path / "d064_pose.sqlite3"
    store = LabStore(db_file)
    cap = TexturedFakeCapture(brightness=120, textured=True)
    det = ConfigurableDetector([])
    engine = Engine(lambda i: cap)
    engine.detector = det

    with TestClient(create_app(engine, lab_store=store)) as client:
        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}

        assert client.post(
            "/api/lab/participants",
            headers=headers,
            json={"participant_id": "Uji-Pose-01", "full_name": "Subjek Uji", "test_class": "X-1"},
        ).status_code == 201

        # Must reject when camera is stopped
        assert client.post(
            "/api/lab/participants/Uji-Pose-01/quality-check",
            headers=headers,
            json={"pose": "front", "manual_pose_confirmed": True},
        ).status_code == 409

        # Start camera in lab_active
        assert client.post("/api/mode", json={"mode": "lab_active"}, headers=headers).status_code == 200
        assert client.post("/api/camera/start", json={}, headers=headers).status_code == 200
        until(lambda: engine.status()["observation"] is not None)

        # Case 1: 0 faces -> failed
        r0 = client.post(
            "/api/lab/participants/Uji-Pose-01/quality-check",
            headers=headers,
            json={"pose": "front", "manual_pose_confirmed": True},
        )
        assert r0.status_code == 200
        assert r0.json()["check"]["passed"] is False
        assert r0.json()["participant"]["pose_front_ok"] is False

        # Case 2: 2 faces -> failed (must be single face)
        det.detections = [Detection((10, 10, 60, 60), 0.9), Detection((70, 10, 120, 60), 0.85)]
        until(lambda: len((engine.status().get("observation") or {}).get("faces") or []) == 2)
        r2 = client.post(
            "/api/lab/participants/Uji-Pose-01/quality-check",
            headers=headers,
            json={"pose": "front", "manual_pose_confirmed": True},
        )
        assert r2.json()["check"]["passed"] is False
        assert r2.json()["check"]["checks"]["single_face_ok"] is False

        # Case 3: 1 valid textured face -> passes all 5 poses
        det.detections = [Detection((20, 20, 110, 110), 0.89)]
        until(lambda: len((engine.status().get("observation") or {}).get("faces") or []) == 1)

        # Without manual pose confirmation, fails manual gate
        r_nom = client.post(
            "/api/lab/participants/Uji-Pose-01/quality-check",
            headers=headers,
            json={"pose": "front", "manual_pose_confirmed": False},
        )
        assert r_nom.json()["check"]["passed"] is False

        for pose in ("front", "right", "left", "up", "down"):
            rp = client.post(
                "/api/lab/participants/Uji-Pose-01/quality-check",
                headers=headers,
                json={"pose": pose, "manual_pose_confirmed": True},
            )
            assert rp.status_code == 200
            chk = rp.json()["check"]
            assert chk["passed"] is True
            assert chk["verification_mode"] == "auto_quality_plus_manual_pose"
            assert chk["checks"]["sharpness_ok"] is True
            assert chk["checks"]["brightness_ok"] is True

        p_full = client.get("/api/lab/participants/Uji-Pose-01").json()["participant"]
        assert p_full["poses_passed_count"] == 5
        assert p_full["all_poses_passed"] is True
        assert client.get("/api/lab/dashboard-summary").json()["local_store"]["participants_all_5_poses_passed"] == 1

        # Reset one pose ("Ulangi pemeriksaan")
        r_reset = client.post(
            "/api/lab/participants/Uji-Pose-01/quality-check",
            headers=headers,
            json={"pose": "up", "reset": True},
        )
        assert r_reset.status_code == 200
        assert r_reset.json()["participant"]["pose_up_ok"] is False
        assert r_reset.json()["participant"]["poses_passed_count"] == 4

        assert client.post("/api/camera/stop", headers=headers).status_code == 200

    # Verify SQLite persistence and zero images/embeddings/track_id stored
    with pytest.raises(ValueError):
        store.save_pose_quality_result("Uji-Pose-01", "front", {"passed": True, "embedding": [0.1, 0.2]})
    with pytest.raises(ValueError):
        store.save_pose_quality_result("Uji-Pose-01", "front", {"passed": True, "track_id": "1"})

    conn = sqlite3.connect(str(db_file))
    row = conn.execute("SELECT last_quality_summary_json FROM lab_participants WHERE participant_id='Uji-Pose-01'").fetchone()
    conn.close()
    raw_txt = row[0].lower()
    for forbidden in ("image", "photo", "embedding", "track_id", "descriptor"):
        assert forbidden not in raw_txt
    assert json.loads(row[0])["front"]["detection_confidence"] == pytest.approx(0.89, abs=1e-4)


def test_d064_ui_menu2_and_d063_consistency_fixes(tmp_path):
    store = LabStore(tmp_path / "ui_d064.sqlite3")
    with TestClient(create_app(Engine(), lab_store=store)) as client:
        html = client.get("/").text
        assert html.count('id="sidebar"') == 1
        for elem_id in ("regForm", "regId", "regName", "regClass", "regPreviewCanvas", "poseCardsGrid", "partTableBody"):
            assert f'id="{elem_id}"' in html
        css = client.get("/static/app.css").text
        assert "overflow-x: clip" in css
        assert "min-width: 0" in css
        js = client.get("/static/app.js").text
        assert "Model Siap (Idle" in js
        assert "auto_quality_plus_manual_pose" in js or "verification_mode" in js


def test_d064_fix_001_modal_split_actions_unchecked_pose_and_no_dom_duplicates(tmp_path):
    store = LabStore(tmp_path / "ui_fix_001.sqlite3")
    with TestClient(create_app(Engine(), lab_store=store)) as client:
        html = client.get("/").text
        assert 'id="partDetailBox"' not in html
        for elem_id in (
            "partDetailModal",
            "modalMetaGrid",
            "modalPoseBody",
            "modalCloseBtn",
            "modalEditBtn",
            "modalCheckBtn",
            "regTargetBanner",
            "partSelectedStrip",
            "regQualityPanel",
        ):
            assert f'id="{elem_id}"' in html
        assert html.count('id="sidebar"') == 1
        assert html.count('class="sidebar-footer"') == 1
        assert html.count('class="nav-item') == 7

        css = client.get("/static/app.css").text
        assert "row-selected" in css
        assert "modal-backdrop" in css

        js = client.get("/static/app.js").text
        assert "__CV_LAB_APP_INIT__" in js
        assert "openDetailModal" in js
        assert "selectParticipantForQuality" in js
        assert "bDetail.textContent = 'Detail'" in js
        assert "bCheck.textContent = 'Cek Kualitas'" in js
        assert "chk.checked = false" in js
        assert "chk.checked = true" not in js
        for pose_key in ("front", "right", "left", "up", "down"):
            assert f"key: '{pose_key}'" in js

