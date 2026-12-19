"""Automated tests for Stage 5B.2 three-component panel and isolated ArcFace synthetic self-test."""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.engine import Engine
from cv_lab.validation import DEFAULT_MBF_PATH


def test_validation_summary_distinguishes_verified_live_and_integrated():
    app = create_app(Engine())
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "validationCards" in r_html.text
        assert "runArcTest" in r_html.text
        assert "MODEL VERIFIED" in r_html.text
        assert "LIVE TESTED" in r_html.text
        assert "INTEGRATED" in r_html.text

        r = client.get("/api/validation-summary")
        assert r.status_code == 200
        data = r.json()
        assert data["checkpoint"] == "D051"
        assert "single_runtime_hetero_hybrid" in data["recommended_compute_candidate"]["name"]
        constraints = " ".join(data["recommended_compute_candidate"]["known_hardware_and_dll_constraints"])
        assert "0xC0000005" in constraints
        assert "DLL" in constraints

        comps = data["components"]
        assert comps["yolov8"]["statuses"]["INTEGRATED"] is True
        assert comps["deep_sort"]["statuses"]["INTEGRATED"] is True
        assert comps["arcface"]["statuses"]["LIVE_TESTED"] is False
        assert comps["arcface"]["statuses"]["INTEGRATED"] is False
        assert comps["arcface"]["statuses"]["MODEL_VERIFIED"] is True


def test_isolated_arcface_endpoint_guards_and_synthetic_inference(monkeypatch, tmp_path):
    app = create_app(Engine())
    with TestClient(app) as client:
        tok = client.get("/api/session").json()["token"]

        # Reject missing CSRF token
        assert client.post("/api/arcface/isolated-test", json={"backend": "onnxruntime_cpu"}).status_code == 403
        # Reject unknown backend
        r_bad = client.post(
            "/api/arcface/isolated-test",
            headers={"X-Lab-Token": tok},
            json={"backend": "invalid_backend"},
        )
        assert r_bad.status_code == 422

        # Missing weights path must return HTTP 409 explicitly
        monkeypatch.setenv("CV_ARCFACE_MODEL_PATH", str(tmp_path / "missing_mbf.onnx"))
        r_missing = client.post(
            "/api/arcface/isolated-test",
            headers={"X-Lab-Token": tok},
            json={"backend": "onnxruntime_cpu"},
        )
        assert r_missing.status_code == 409
        monkeypatch.delenv("CV_ARCFACE_MODEL_PATH", raising=False)

        if DEFAULT_MBF_PATH.is_file():
            # CPU synthetic test
            r_cpu = client.post(
                "/api/arcface/isolated-test",
                headers={"X-Lab-Token": tok},
                json={"backend": "onnxruntime_cpu"},
            )
            assert r_cpu.status_code == 200
            d_cpu = r_cpu.json()
            assert d_cpu["status"] == "PASS"
            assert d_cpu["actual_backend"] == "onnxruntime_cpu"
            assert d_cpu["actual_precision"] == "FP32"
            assert d_cpu["sha256_matches_w600k_mbf"] is True
            assert d_cpu["output_shape"] == [1, 512]
            assert d_cpu["output_finite"] is True
            assert d_cpu["output_l2_norm"] > 1e-6
            assert d_cpu["isolated_subprocess"] is True
            assert d_cpu["integrated_into_camera_pipeline"] is False
            assert d_cpu["biometric_data_used"] is False
            assert d_cpu["identity_matching"] is False

            # GPU synthetic test (runs real OpenVINO GPU FP32 if installed, or explicit fallback if absent)
            r_gpu = client.post(
                "/api/arcface/isolated-test",
                headers={"X-Lab-Token": tok},
                json={"backend": "openvino_gpu_fp32"},
            )
            assert r_gpu.status_code == 200
            d_gpu = r_gpu.json()
            assert d_gpu["status"] == "PASS"
            assert d_gpu["actual_precision"] == "FP32"
            try:
                import openvino  # noqa: F401
                assert d_gpu["actual_backend"] == "openvino_gpu_fp32"
                assert "GPU" in d_gpu["execution_device"]
                assert d_gpu["fallback_active"] is False
            except Exception:
                assert d_gpu["actual_backend"] == "onnxruntime_cpu"
                assert d_gpu["fallback_active"] is True

        # Camera remains stopped and ArcFace remains NOT IMPLEMENTED in camera pipeline
        st = client.get("/api/status").json()
        assert st["state"] == "stopped"
        assert "NOT IMPLEMENTED" in st["models"]["arcface"]
