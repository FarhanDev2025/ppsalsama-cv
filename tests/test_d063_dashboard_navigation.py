"""Automated tests for D063 standalone CV laboratory 7-menu shell and SQLite summary."""

from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.engine import CameraConfig, Engine
from cv_lab.lab_store import LabStore
from tests.test_lab import FakeCapture, FakeDetector, until


def test_lab_store_isolated_and_non_biometric(tmp_path):
    db_file = tmp_path / "isolated_lab.sqlite3"
    store = LabStore(db_file)
    counts = store.get_counts()
    assert db_file.is_file()
    assert counts["participant_count"] == 0
    assert counts["kbm_session_count"] == 0
    assert counts["has_image_or_embedding_columns"] is False
    assert "SQLite" in counts["engine"]


def test_d063_seven_menu_assets_and_security_headers(tmp_path):
    store = LabStore(tmp_path / "lab.sqlite3")
    with TestClient(create_app(Engine(), lab_store=store)) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        for mid in ("menu-1", "menu-2", "menu-3", "menu-4", "menu-5", "menu-6", "menu-7"):
            assert f'data-menu="{mid}"' in r_html.text
            assert f'id="panel-{mid}"' in r_html.text
        assert "/static/app.css" in r_html.text
        assert "/static/app.js" in r_html.text
        assert r_html.headers.get("cache-control") == "no-store"
        assert r_html.headers.get("x-frame-options") == "DENY"

        r_css = client.get("/static/app.css")
        r_js = client.get("/static/app.js")
        assert r_css.status_code == 200 and ".sidebar" in r_css.text
        assert r_js.status_code == 200 and "dashboard-summary" in r_js.text


def test_d063_dashboard_summary_honest_cam_history(tmp_path):
    store = LabStore(tmp_path / "lab.sqlite3")
    with TestClient(create_app(Engine(), lab_store=store)) as client:
        r = client.get("/api/lab/dashboard-summary")
        assert r.status_code == 200
        data = r.json()
        assert data["stage"] == "D063"
        assert len(data["menus"]) == 7
        assert len(data["cam_history"]) == 12
        rd = data["readiness"]
        assert rd["cam_executed_count"] == 12
        assert rd["cam_full_pass_count"] == 7
        assert rd["cam_partial_count"] == 5
        assert rd["pass_count"] + rd["partial_count"] + rd["not_implemented_count"] == rd["total_items"]
        expected_pct = round(((rd["pass_count"] + 0.5 * rd["partial_count"]) / rd["total_items"]) * 100.0, 2)
        assert rd["weighted_percent"] == expected_pct
        assert "bukan 12/12 PASS" in rd["cam_summary_note"]
        assert data["local_store"]["has_image_or_embedding_columns"] is False
        assert "LOCAL_SIMULATION" in data["data_provenance_legend"]
        assert "ACTUAL_PHYSICAL" in data["data_provenance_legend"]


def test_d063_telemetry_series_empty_then_populated(tmp_path):
    store = LabStore(tmp_path / "lab.sqlite3")
    engine = Engine(lambda i: FakeCapture())
    engine.detector = FakeDetector()
    with TestClient(create_app(engine, lab_store=store)) as client:
        r_empty = client.get("/api/lab/telemetry-series")
        assert r_empty.status_code == 200
        assert r_empty.json()["empty"] is True
        assert r_empty.json()["count"] == 0

        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}
        assert client.post("/api/mode", json={"mode": "lab_active"}, headers=headers).status_code == 200
        assert client.post("/api/camera/start", json={}, headers=headers).status_code == 200
        until(lambda: len(engine.metrics) >= 4)

        r_pop = client.get("/api/lab/telemetry-series?limit=50")
        assert r_pop.status_code == 200
        body = r_pop.json()
        assert body["empty"] is False
        assert body["count"] >= 4
        assert body["source_type"] == "ACTUAL_RUNTIME"
        assert any(pt["preview_fps"] is not None for pt in body["points"])
        assert client.post("/api/camera/stop", headers=headers).status_code == 200
    assert engine.state == "stopped"
