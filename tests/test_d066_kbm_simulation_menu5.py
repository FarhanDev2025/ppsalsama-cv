from __future__ import annotations

from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.lab_store import LabStore


def test_d066_kbm_demo_dataset_15_13_2_notification_hitl_audit_and_finalization_lock(
    monkeypatch, tmp_path
) -> None:
    db_file = tmp_path / "lab_menu5_test.sqlite3"
    monkeypatch.setenv("CV_LAB_DB_PATH", str(db_file))

    # Pre-seed UJI-001 with 5/5 passed poses in isolated temp DB to ensure demo dataset never touches it
    pre_store = LabStore(db_file)
    pre_store.create_participant("UJI-001", "Peserta Uji 01", "A", True)
    for pose in ("front", "right", "left", "up", "down"):
        pre_store.save_pose_quality_result(
            "UJI-001",
            pose,
            {
                "pose": pose,
                "status": "passed",
                "passed": True,
                "verification_mode": "auto_quality_plus_manual_pose",
                "face_count": 1,
                "detection_confidence": 0.87,
                "laplacian_variance": 30.0,
                "brightness_mean": 78.0,
                "checked_at": "2026-12-18T13:00:00+00:00",
            },
        )

    app = create_app()
    with TestClient(app) as client:
        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}

        # Confirmation required -> HTTP 400
        assert (
            client.post(
                "/api/lab/kbm/demo-dataset",
                json={"confirm": False, "create_scenario_session": True},
                headers=headers,
            ).status_code
            == 400
        )

        # Create 15 dummy SIM-001..SIM-015 + 15/13/2 scenario session
        res = client.post(
            "/api/lab/kbm/demo-dataset",
            json={"confirm": True, "create_scenario_session": True},
            headers=headers,
        )
        assert res.status_code == 201
        payload = res.json()
        assert payload["label"] == "SIMULASI"
        assert payload["created_participants"] == 15
        assert payload["total_demo_participants"] == 15

        # Repeated trigger creates zero duplicate participants
        res_dup = client.post(
            "/api/lab/kbm/demo-dataset",
            json={"confirm": True, "create_scenario_session": False},
            headers=headers,
        )
        assert res_dup.status_code == 201
        assert res_dup.json()["created_participants"] == 0
        assert res_dup.json()["reused_participants"] == 15

        # Verify UJI-001 preserved untouched with 5/5
        uji = client.get("/api/lab/participants/UJI-001").json()["participant"]
        assert uji["test_class"] == "A"
        assert uji["poses_passed_count"] == 5

        scenario = payload["scenario_session"]
        sess = scenario["session"]
        sid = sess["session_id"]
        assert sess["status"] == "ACTIVE"
        assert sess["record_label"] == "SIMULASI"
        stats = sess["stats"]
        assert stats["enrolled_count"] == 15
        assert stats["verified_count"] == 13
        assert stats["unverified_count"] == 2
        assert stats["hadir_count"] == 13
        assert stats["unreviewed_count"] == 2
        assert stats["alpa_count"] == 0  # Not auto-marked Alpa before guru review

        notif = sess["unverified_notification"]
        assert notif["has_unverified"] is True
        assert (
            notif["message"]
            == "Terdapat 2 peserta yang belum tercatat. Silakan lakukan pemeriksaan sebelum finalisasi presensi."
        )
        assert [p["participant_id"] for p in notif["participants"]] == ["SIM-014", "SIM-015"]

        # Duplicate verification on SIM-001 rejected -> HTTP 409
        dup_v = client.post(
            f"/api/lab/kbm/sessions/{sid}/verify",
            json={"identifier": "SIM-001", "source": "ID"},
            headers=headers,
        )
        assert dup_v.status_code == 409

        # Transition ACTIVE -> REVIEW
        rev = client.patch(
            f"/api/lab/kbm/sessions/{sid}/status",
            json={"status": "REVIEW", "reason": "Buka pemeriksaan guru"},
            headers=headers,
        )
        assert rev.status_code == 200
        assert rev.json()["session"]["status"] == "REVIEW"

        # Premature finalize with unreviewed participants rejected -> HTTP 409
        premature = client.post(
            f"/api/lab/kbm/sessions/{sid}/finalize",
            json={"reason": "Coba finalisasi awal"},
            headers=headers,
        )
        assert premature.status_code == 409

        # Missing reason on correction rejected -> HTTP 400
        bad_corr = client.post(
            f"/api/lab/kbm/sessions/{sid}/correct",
            json={"participant_id": "SIM-014", "new_status": "Hadir", "reason": ""},
            headers=headers,
        )
        assert bad_corr.status_code == 400

        # Guru HITL corrections: SIM-014 -> Hadir, SIM-015 -> Izin -> Alpa (tests append-only)
        assert (
            client.post(
                f"/api/lab/kbm/sessions/{sid}/correct",
                json={"participant_id": "SIM-014", "new_status": "Hadir", "reason": "Hadir terlambat"},
                headers=headers,
            ).status_code
            == 200
        )
        assert (
            client.post(
                f"/api/lab/kbm/sessions/{sid}/correct",
                json={"participant_id": "SIM-015", "new_status": "Izin", "reason": "Catatan awal izin"},
                headers=headers,
            ).status_code
            == 200
        )
        c3 = client.post(
            f"/api/lab/kbm/sessions/{sid}/correct",
            json={
                "participant_id": "SIM-015",
                "new_status": "Alpa",
                "reason": "Setelah verifikasi kelas tidak hadir",
            },
            headers=headers,
        )
        assert c3.status_code == 200
        detail_before_fin = c3.json()
        assert detail_before_fin["session"]["stats"]["hadir_count"] == 14
        assert detail_before_fin["session"]["stats"]["alpa_count"] == 1
        assert detail_before_fin["session"]["stats"]["unreviewed_count"] == 0
        assert detail_before_fin["session"]["stats"]["ready_to_finalize"] is True
        manual_logs = [
            lg for lg in detail_before_fin["audit_logs"] if lg["action_type"] == "MANUAL_CORRECTION"
        ]
        assert len(manual_logs) == 3

        # Finalize session -> FINALIZED & locked
        fin = client.post(
            f"/api/lab/kbm/sessions/{sid}/finalize",
            json={"reason": "Selesai diperiksa guru", "actor_label": "Ustadz Pengampu"},
            headers=headers,
        )
        assert fin.status_code == 200
        fin_sess = fin.json()["session"]
        assert fin_sess["status"] == "FINALIZED"
        assert fin_sess["is_locked"] is True
        assert fin_sess["finalized_at"] is not None

        # Any mutation after FINALIZED must fail cleanly with HTTP 409
        assert (
            client.post(
                f"/api/lab/kbm/sessions/{sid}/verify",
                json={"identifier": "SIM-015", "source": "ID"},
                headers=headers,
            ).status_code
            == 409
        )
        assert (
            client.post(
                f"/api/lab/kbm/sessions/{sid}/correct",
                json={"participant_id": "SIM-015", "new_status": "Hadir", "reason": "Ubah setelah kunci"},
                headers=headers,
            ).status_code
            == 409
        )
        assert (
            client.patch(
                f"/api/lab/kbm/sessions/{sid}/status",
                json={"status": "ACTIVE", "reason": "Buka lagi"},
                headers=headers,
            ).status_code
            == 409
        )
        assert client.get("/api/status").json()["state"] == "stopped"


def test_d066_kbm_schedules_validation_errors_and_qr_verification(monkeypatch, tmp_path) -> None:
    db_file = tmp_path / "lab_menu5_err_test.sqlite3"
    monkeypatch.setenv("CV_LAB_DB_PATH", str(db_file))

    app = create_app()
    with TestClient(app) as client:
        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}

        # Check schedules distinguish research (08:00-09:30, 09:30-10:00 break, 10:00-11:30) and demo
        sched = client.get("/api/lab/kbm/schedules").json()["schedules"]
        assert sched["research"][0]["start_time"] == "08:00"
        assert sched["research"][0]["end_time"] == "09:30"
        assert sched["research"][1]["is_break"] is True
        assert sched["research"][2]["start_time"] == "10:00"
        assert sched["research"][2]["end_time"] == "11:30"
        assert sched["demo"][0]["schedule_type"] == "demo"

        # Register active, inactive, and other-class participants
        client.post(
            "/api/lab/participants",
            json={"participant_id": "P-ACT-01", "full_name": "Peserta Aktif", "test_class": "K1", "is_active": True},
            headers=headers,
        )
        client.post(
            "/api/lab/participants",
            json={"participant_id": "P-INACT-02", "full_name": "Peserta Nonaktif", "test_class": "K1", "is_active": False},
            headers=headers,
        )
        client.post(
            "/api/lab/participants",
            json={"participant_id": "P-OTHER-03", "full_name": "Peserta Kelas Lain", "test_class": "K2", "is_active": True},
            headers=headers,
        )

        # Invalid session request -> 400
        assert (
            client.post(
                "/api/lab/kbm/sessions",
                json={
                    "session_id": "",
                    "subject_name": "Fiqih",
                    "teacher_name": "Ustadz A",
                    "test_class": "K1",
                    "session_date": "2026-12-19",
                    "start_time": "08:00",
                    "end_time": "09:30",
                },
                headers=headers,
            ).status_code
            == 400
        )

        # Valid SCHEDULED session with K1 active member + explicit inactive check via class list
        created = client.post(
            "/api/lab/kbm/sessions",
            json={
                "session_id": "KBM-QR-01",
                "subject_name": "Bahasa Arab",
                "teacher_name": "Ustadz B",
                "test_class": "K1",
                "session_date": "2026-12-19",
                "start_time": "10:00",
                "end_time": "11:30",
                "schedule_type": "research",
                "participant_ids": ["P-ACT-01", "P-INACT-02"],
            },
            headers=headers,
        )
        assert created.status_code == 201
        assert created.json()["session"]["status"] == "SCHEDULED"

        # Verify rejected while SCHEDULED -> 409
        assert (
            client.post(
                "/api/lab/kbm/sessions/KBM-QR-01/verify",
                json={"identifier": "P-ACT-01", "source": "ID"},
                headers=headers,
            ).status_code
            == 409
        )

        # Invalid transition SCHEDULED -> REVIEW -> 409
        assert (
            client.patch(
                "/api/lab/kbm/sessions/KBM-QR-01/status",
                json={"status": "REVIEW"},
                headers=headers,
            ).status_code
            == 409
        )

        # Activate session -> ACTIVE
        assert (
            client.patch(
                "/api/lab/kbm/sessions/KBM-QR-01/status",
                json={"status": "ACTIVE"},
                headers=headers,
            ).status_code
            == 200
        )

        # Missing participant -> 404; inactive -> 403; wrong class -> 409; missing X-Lab-Token -> 403
        assert (
            client.post(
                "/api/lab/kbm/sessions/KBM-QR-01/verify",
                json={"identifier": "NO-SUCH-ID", "source": "ID"},
                headers=headers,
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/lab/kbm/sessions/KBM-QR-01/verify",
                json={"identifier": "P-INACT-02", "source": "ID"},
                headers=headers,
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/lab/kbm/sessions/KBM-QR-01/verify",
                json={"identifier": "P-OTHER-03", "source": "ID"},
                headers=headers,
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/api/lab/kbm/sessions/KBM-QR-01/verify",
                json={"identifier": "P-ACT-01", "source": "ID"},
            ).status_code
            == 403
        )

        # QR JSON verification succeeds cleanly
        qr_ok = client.post(
            "/api/lab/kbm/sessions/KBM-QR-01/verify",
            json={"identifier": '{"participant_id": "P-ACT-01"}', "source": "QR"},
            headers=headers,
        )
        assert qr_ok.status_code == 200
        assert qr_ok.json()["verified_participant"]["verification_source"] == "VERIFIKASI_QR"

        # UI assets & manifest checks
        summary = client.get("/api/lab/dashboard-summary").json()
        menus = {m["id"]: m for m in summary["menus"]}
        assert menus["menu-5"]["status"] == "IMPLEMENTED"
        assert summary["implemented_stage"] >= "D066"
        html = client.get("/").text
        for dom_id in (
            "m5OpenCreateSessionBtn",
            "m5DemoDatasetBtn",
            "m5VerifyBtn",
            "m5DraftBody",
            "m5UnverifiedAlert",
            "m5CorrectSubmitBtn",
            "m5FinalizeBtn",
            "m5AuditBody",
            "kbmSessionModal",
            "kbmConfirmModal",
        ):
            assert dom_id in html
        assert client.get("/api/status").json()["state"] == "stopped"
