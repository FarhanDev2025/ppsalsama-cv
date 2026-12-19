from __future__ import annotations

import time
import numpy as np
from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.engine import CameraConfig, Engine
from cv_lab.lab_store import LabStore
from cv_lab.vision import AnonymousTracker, Detection
from tests.test_face_recognition_enrollment import (
    _FakeCap,
    _FixedDetector,
    _FixedRecognizer,
    _unit_vec,
)


def test_d066_auto_verify_face_matched_duplicate_and_unknown_rejection(
    monkeypatch, tmp_path
) -> None:
    db_file = tmp_path / "d066_face_attendance.sqlite3"
    monkeypatch.setenv("CV_LAB_DB_PATH", str(db_file))
    store = LabStore(db_file)
    store.create_participant("UJI-001", "Peserta Uji 01", "A", True)
    store.create_participant("FACE-01", "Peserta Wajah Satu", "KLS-FACE", True)

    engine = Engine(capture_factory=lambda _i: _FakeCap())
    engine.detector = _FixedDetector()
    engine.tracker = AnonymousTracker(n_init=2, max_age=10)
    v_face = _unit_vec(901)
    v_other = (-np.asarray(v_face, dtype=np.float32)).tolist()
    rec = _FixedRecognizer(v_face)
    engine.face_recognizer = rec
    engine.identity_reverify_interval = 1

    app = create_app(engine=engine, lab_store=store)
    with TestClient(app) as client:
        tok = client.get("/api/session").json()["token"]
        hdr = {"X-Lab-Token": tok}

        # Enroll FACE-01 cleanly and create an active KBM session
        store.save_participant_embedding("FACE-01", v_face, sample_count=1)
        engine.set_gallery(store.get_all_participant_embeddings())

        sess = client.post(
            "/api/lab/kbm/sessions",
            json={
                "session_id": "KBM-FACE-01",
                "subject_name": "Simulasi Presensi Wajah",
                "teacher_name": "Guru Simulasi",
                "test_class": "KLS-FACE",
                "session_date": "2026-12-19",
                "start_time": "08:00",
                "end_time": "09:30",
                "schedule_type": "research",
            },
            headers=hdr,
        ).json()["session"]
        assert sess["status"] == "SCHEDULED"

        # Camera stopped -> HTTP 409
        assert client.post("/api/lab/kbm/sessions/KBM-FACE-01/auto-verify-face", headers=hdr).status_code == 409

        # Start camera in lab_active, but session still SCHEDULED -> HTTP 409
        engine.set_mode("lab_active")
        engine.start(CameraConfig(width=640, height=480, fps=30))
        try:
            assert client.post("/api/lab/kbm/sessions/KBM-FACE-01/auto-verify-face", headers=hdr).status_code == 409

            # Activate session & wait until track with identity_label == FACE-01 is populated
            client.patch("/api/lab/kbm/sessions/KBM-FACE-01/status", json={"status": "ACTIVE"}, headers=hdr)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                tracks = (client.get("/api/status").json().get("observation") or {}).get("tracks") or []
                if tracks and tracks[0].get("identity_label") == "FACE-01":
                    break
                time.sleep(0.05)

            # First auto-verify marks FACE-01 Hadir via VERIFIKASI_WAJAH
            r_ok = client.post("/api/lab/kbm/sessions/KBM-FACE-01/auto-verify-face", headers=hdr)
            assert r_ok.status_code == 200
            b_ok = r_ok.json()
            assert b_ok["status"] == "verified"
            assert b_ok["verified"][0]["participant_id"] == "FACE-01"
            p_row = next(p for p in b_ok["participants"] if p["participant_id"] == "FACE-01")
            assert p_row["verification_source"] == "VERIFIKASI_WAJAH"
            assert p_row["attendance_status"] == "Hadir"

            # Second auto-verify (periodic polling) returns HTTP 200 already_verified (no crash/409)
            r_dup = client.post("/api/lab/kbm/sessions/KBM-FACE-01/auto-verify-face", headers=hdr)
            assert r_dup.status_code == 200
            assert r_dup.json()["status"] == "already_verified"

            # Unregistered/non-matching vector produces Unknown and no_match
            rec._vec = np.asarray(v_other, dtype=np.float32)
            engine._track_identity_cache.clear()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                tracks = (client.get("/api/status").json().get("observation") or {}).get("tracks") or []
                if tracks and tracks[0].get("identity_label") == "Unknown":
                    break
                time.sleep(0.05)
            r_unk = client.post("/api/lab/kbm/sessions/KBM-FACE-01/auto-verify-face", headers=hdr)
            assert r_unk.status_code == 200
            assert r_unk.json()["status"] == "no_match"
        finally:
            engine.stop()

    assert client.get("/api/status").json()["state"] == "stopped"


def test_d067_dual_mode_schedule_evaluation_and_events(monkeypatch, tmp_path) -> None:
    db_file = tmp_path / "d067_dualmode.sqlite3"
    monkeypatch.setenv("CV_LAB_DB_PATH", str(db_file))
    store = LabStore(db_file)
    engine = Engine(capture_factory=lambda _i: _FakeCap())
    engine.detector = _FixedDetector()

    with TestClient(create_app(engine=engine, lab_store=store)) as client:
        tok = client.get("/api/session").json()["token"]
        hdr = {"X-Lab-Token": tok}

        st0 = client.get("/api/lab/dual-mode/status")
        assert st0.status_code == 200
        assert st0.json()["camera_state"] == "stopped"

        # Invalid time -> HTTP 400
        assert client.post("/api/lab/dual-mode/evaluate", json={"time_hhmm": "99:99"}, headers=hdr).status_code == 400

        # Sesi 1 (08:15) -> lab_active
        ev1 = client.post(
            "/api/lab/dual-mode/evaluate",
            json={"time_hhmm": "08:15", "apply_mode": True},
            headers=hdr,
        )
        assert ev1.status_code == 200
        b1 = ev1.json()
        assert b1["evaluation"]["recommended_mode"] == "lab_active"
        assert b1["current_mode"] == "lab_active"
        assert b1["camera_state"] == "stopped"

        # Istirahat (09:45) -> monitoring
        ev2 = client.post(
            "/api/lab/dual-mode/evaluate",
            json={"time_hhmm": "09:45", "apply_mode": True},
            headers=hdr,
        )
        assert ev2.status_code == 200
        b2 = ev2.json()
        assert b2["evaluation"]["recommended_mode"] == "monitoring"
        assert b2["current_mode"] == "monitoring"
        assert len(b2["events"]) == 2
        assert b2["events"][0]["from_mode"] == "lab_active"
        assert b2["events"][0]["to_mode"] == "monitoring"

        events_res = client.get("/api/lab/dual-mode/events")
        assert events_res.status_code == 200
        assert len(events_res.json()["events"]) == 2


def test_d068_test_history_and_dynamic_dashboard_readiness(monkeypatch, tmp_path) -> None:
    db_file = tmp_path / "d068_history.sqlite3"
    monkeypatch.setenv("CV_LAB_DB_PATH", str(db_file))
    store = LabStore(db_file)

    with TestClient(create_app(Engine(), lab_store=store)) as client:
        r_hist = client.get("/api/lab/test-history")
        assert r_hist.status_code == 200
        hist = r_hist.json()
        assert len(hist["cam_tests"]) == 12
        comp_ids = {row["id"] for row in hist["cpu_vs_gpu_comparisons"]}
        assert {"BENCH-2B1", "BENCH-4A", "BENCH-4C", "BENCH-5A", "BENCH-5B", "BENCH-5C"} <= comp_ids
        assert any("liveness" in lim.lower() or "anti-spoofing" in lim.lower() for lim in hist["known_limitations"])

        summary = client.get("/api/lab/dashboard-summary").json()
        assert summary["implemented_stage"] == "D068"
        menus = {m["id"]: m["status"] for m in summary["menus"]}
        for mid in ("menu-1", "menu-2", "menu-3", "menu-4", "menu-5", "menu-6", "menu-7"):
            assert menus[mid] == "IMPLEMENTED"
        assert summary["readiness"]["weighted_percent"] != 61.54

        html = client.get("/").text
        assert html.count("6 Grafik Performa Real-Time Ringan") == 1
        for dom_id in (
            "m5AutoFaceVerifyBtn",
            "m5AutoFacePollChk",
            "m6EvaluateBtn",
            "m6EventsBody",
            "m7CpuGpuBody",
            "m7LimitationsList",
        ):
            assert dom_id in html
