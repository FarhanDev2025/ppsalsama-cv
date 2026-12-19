from __future__ import annotations

import math
import time
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.engine import CameraConfig, Engine
from cv_lab.face_recognition import FaceRecognizer
from cv_lab.lab_store import LabStore, ParticipantNotFoundError
from cv_lab.vision import AnonymousTracker, Detection


def _unit_vec(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 1.0, size=512).astype(np.float32)
    v = v / np.linalg.norm(v)
    return v.tolist()


def test_lab_store_participant_embedding_save_and_query(tmp_path) -> None:
    db_file = tmp_path / "emb_store.sqlite3"
    store = LabStore(db_file)
    store.create_participant("UJI-001", "Peserta Uji 01", "A", True)

    assert store.has_participant_embedding("UJI-001") is False
    info_before = store.get_participant_embedding_info("UJI-001")
    assert info_before["enrolled"] is False
    assert info_before["sample_count"] == 0

    # Pass an unnormalized vector (scaled by 5.0) and verify L2 normalization on save
    raw_vec = [x * 5.0 for x in _unit_vec(42)]
    saved = store.save_participant_embedding("UJI-001", raw_vec, sample_count=1)
    assert saved["enrolled"] is True
    assert saved["sample_count"] == 1
    assert saved["norm"] == pytest.approx(1.0, abs=1e-4)

    assert store.has_participant_embedding("UJI-001") is True
    gallery = store.get_all_participant_embeddings()
    assert list(gallery.keys()) == ["UJI-001"]
    assert len(gallery["UJI-001"]) == 512
    assert math.sqrt(sum(v * v for v in gallery["UJI-001"])) == pytest.approx(1.0, abs=1e-4)

    # Privacy & D063/D064 constraints stay intact
    assert store.get_counts()["has_image_or_embedding_columns"] is False
    with pytest.raises(ValueError):
        store.save_pose_quality_result("UJI-001", "front", {"passed": True, "embedding": [0.1]})
    with pytest.raises(ParticipantNotFoundError):
        store.save_participant_embedding("MISSING-01", raw_vec)


def test_face_recognizer_cosine_match_and_cpu_inference() -> None:
    v1 = np.asarray(_unit_vec(101), dtype=np.float32)
    v2 = np.asarray(_unit_vec(202), dtype=np.float32)
    gallery = {"UJI-001": v1, "UJI-002": v2}

    lbl, sim = FaceRecognizer.match(v1, gallery, threshold=0.45)
    assert lbl == "UJI-001"
    assert sim == pytest.approx(1.0, abs=1e-3)

    # Opposite vector scores below threshold -> Unknown
    lbl_low, sim_low = FaceRecognizer.match(-v1, gallery, threshold=0.45)
    assert lbl_low == "Unknown"
    assert sim_low < 0.45

    assert FaceRecognizer.match(None, gallery, threshold=0.45) == ("Unknown", 0.0)
    assert FaceRecognizer.match(v1, {}, threshold=0.45) == ("Unknown", 0.0)

    # If model weights exist outside Git, verify CPU 2t FP32 inference without touching GPU
    rec = FaceRecognizer()
    try:
        if rec.available:
            assert "cpu" in rec.backend
            assert "gpu" not in rec.backend
            dummy = np.full((480, 640, 3), 120, dtype=np.uint8)
            emb = rec.extract_embedding(dummy, (180, 120, 360, 340))
            assert emb is not None
            assert emb.shape == (512,)
            assert float(np.linalg.norm(emb)) == pytest.approx(1.0, abs=1e-4)
    finally:
        rec.close()


class _FakeCap:
    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, *args):
        return 30.0

    def read(self):
        time.sleep(0.01)
        return True, np.full((480, 640, 3), 128, dtype=np.uint8)

    def release(self):
        self.released = True


class _FixedDetector:
    info = {"name": "fixed-det", "actual_backend": "onnxruntime_cpu", "execution_device": "CPU"}

    def detect(self, frame):
        return [Detection((150.0, 100.0, 310.0, 300.0), 0.92)]


class _FixedRecognizer:
    available = True
    backend = "openvino_cpu_2t_fp32"
    landmark_available = True
    last_alignment_used = "landmark_5pt_affine"
    load_error = None

    def __init__(self, fixed_vec: list[float]):
        self._vec = np.asarray(fixed_vec, dtype=np.float32)
        from pathlib import Path

        self.arcface_path = Path("w600k_mbf.onnx")
        self.calls = 0

    def extract_embedding(self, frame, bbox_xyxy):
        self.calls += 1
        return self._vec

    @staticmethod
    def match(embedding, gallery, threshold=0.45):
        return FaceRecognizer.match(embedding, gallery, threshold=threshold)

    def info(self):
        return {
            "available": True,
            "backend": self.backend,
            "threads": 2,
            "landmark_available": True,
            "model_name": "w600k_mbf.onnx",
            "last_alignment_used": self.last_alignment_used,
            "load_error": None,
        }

    def close(self):
        pass


def test_enroll_face_endpoint_and_engine_track_matching_cached(monkeypatch, tmp_path) -> None:
    db_file = tmp_path / "enroll_e2e.sqlite3"
    monkeypatch.setenv("CV_LAB_DB_PATH", str(db_file))
    store = LabStore(db_file)
    store.create_participant("UJI-001", "Peserta Uji 01", "A", True)

    engine = Engine(capture_factory=lambda _i: _FakeCap())
    engine.detector = _FixedDetector()
    engine.tracker = AnonymousTracker(n_init=2, max_age=10)
    fixed_vec = _unit_vec(777)
    rec = _FixedRecognizer(fixed_vec)
    engine.face_recognizer = rec
    engine.identity_reverify_interval = 8

    app = create_app(engine=engine, lab_store=store)
    with TestClient(app) as client:
        tok = client.get("/api/session").json()["token"]
        headers = {"X-Lab-Token": tok}

        # Cannot enroll while camera stopped
        assert client.post("/api/lab/participants/UJI-001/enroll-face", headers=headers).status_code == 409
        assert client.get("/api/lab/participants/UJI-001/embedding-status").json()["enrolled"] is False

        engine.set_mode("lab_active")
        engine.start(CameraConfig(width=640, height=480, fps=30))
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = client.get("/api/status").json()
                obs = st.get("observation") or {}
                if obs.get("tracks"):
                    break
                time.sleep(0.05)
            assert (client.get("/api/status").json().get("observation") or {}).get("tracks")

            r1 = client.post("/api/lab/participants/UJI-001/enroll-face", headers=headers)
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["enrolled"] is True
            assert d1["sample_count"] == 1
            assert d1["norm"] == pytest.approx(1.0, abs=1e-4)

            # Second enrollment sample merges cleanly
            r2 = client.post("/api/lab/participants/UJI-001/enroll-face", headers=headers)
            assert r2.status_code == 200
            assert r2.json()["sample_count"] == 2

            st_emb = client.get("/api/lab/participants/UJI-001/embedding-status").json()
            assert st_emb["enrolled"] is True
            assert st_emb["sample_count"] == 2

            # Wait briefly for AI thread to annotate track identity using reloaded gallery
            deadline = time.monotonic() + 5.0
            matched_track = None
            while time.monotonic() < deadline:
                st = client.get("/api/status").json()
                tracks = (st.get("observation") or {}).get("tracks") or []
                if tracks and tracks[0].get("identity_label") == "UJI-001":
                    matched_track = tracks[0]
                    break
                time.sleep(0.05)
            assert matched_track is not None
            assert matched_track["identity_label"] == "UJI-001"
            assert matched_track["similarity"] == pytest.approx(1.0, abs=1e-3)
        finally:
            engine.stop()

    assert client.get("/api/status").json()["state"] == "stopped"
