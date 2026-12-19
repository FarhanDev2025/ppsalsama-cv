"""Stage 3A automated regression tests for anonymous Deep SORT tracking.

Covers manifest/contract validation, track confirmation, continuity, brief
occlusion, expiry, duplicate-track avoidance, session reset/isolation,
Monitoring 0% tracking, exception safety, and resource release.
All tracking sequences here are synthetic; field webcam tracking is NOT TESTED.
"""
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cv_lab.api import create_app
from cv_lab.engine import CameraConfig, Engine
from cv_lab.vision import AnonymousTracker, Detection

ROOT = Path(__file__).resolve().parents[1]
DET_MANIFEST = ROOT / "models" / "detector.json"
DET_WEIGHTS = ROOT / "models" / "yolov8n-face-lindevs.onnx"


def until(predicate, timeout=4.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Condition timed out")


class FakeCapture:
    def __init__(self):
        self.released = False

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, *args):
        return 30.0

    def read(self):
        time.sleep(0.005)
        return True, np.full((240, 320, 3), 110, np.uint8)

    def release(self):
        self.released = True


def test_tracker_manifest_validation_rejects_bad_sha_and_classification(tmp_path):
    model = tmp_path / "mobilenet.onnx"
    model.write_bytes(b"synthetic non-onnx fixture")
    sha = hashlib.sha256(model.read_bytes()).hexdigest()

    base_meta = {
        "family": "MobileNetV2-ImageNet-features",
        "file": "mobilenet.onnx",
        "source_url": "https://example.test/mobilenet",
        "license": "Apache-2.0",
        "license_reviewed": True,
        "sha256": sha,
        "input_contract": "RGB_NCHW_224_IMAGENET",
        "output_contract": "feature_descriptor_vector",
        "non_biometric_only": True,
    }
    manifest = tmp_path / "tracker.json"

    # 1. Checksum mismatch rejected
    bad_sha = dict(base_meta, sha256="0" * 64)
    manifest.write_text(json.dumps(bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        AnonymousTracker(manifest)

    # 2. Missing feature_descriptor_vector contract rejected (prevents classification logits misuse)
    bad_out = dict(base_meta, output_contract="classification_logits")
    manifest.write_text(json.dumps(bad_out), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_descriptor_vector"):
        AnonymousTracker(manifest)

    # 3. Missing non_biometric_only=True rejected
    bad_bio = dict(base_meta, non_biometric_only=False)
    manifest.write_text(json.dumps(bad_bio), encoding="utf-8")
    with pytest.raises(ValueError, match="non_biometric_only"):
        AnonymousTracker(manifest)

    # 4. 1000-class ImageNet classification head explicitly rejected even if manifest claims feature_descriptor_vector
    manifest.write_text(json.dumps(base_meta), encoding="utf-8")

    class FakeIO:
        def __init__(self, name, typ, shape):
            self.name, self.type, self.shape = name, typ, shape

    class FakeClassificationSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [FakeIO("input", "tensor(float)", [1, 3, 224, 224])]

        def get_outputs(self):
            return [FakeIO("logits", "tensor(float)", [1, 1000])]

    with patch("onnxruntime.InferenceSession", FakeClassificationSession):
        with pytest.raises(ValueError, match="1000-class classification"):
            AnonymousTracker(manifest)


def test_spatial_temporal_confirmation_continuity_and_no_duplication():
    tracker = AnonymousTracker(manifest_path=None, max_age=5, n_init=3)
    try:
        assert tracker.info["mode"] == "spatial_temporal"
        assert tracker.info["face_descriptors_used"] is False
        assert tracker.info["identity_matching"] is False
        assert tracker.info["startup_smoke_test"].startswith("PASS")

        frame = np.zeros((480, 640, 3), np.uint8)
        confirmed_ids = []
        for step in range(10):
            det = Detection((100 + step * 4, 120, 180 + step * 4, 200), 0.9)
            tracks = tracker.update(frame, [det])
            if step < 2:
                assert tracks == []
            else:
                assert len(tracks) == 1  # no duplicate tracks
                confirmed_ids.append(tracks[0]["track_id"])
        assert len(set(confirmed_ids)) == 1
    finally:
        tracker.close()


def test_spatial_temporal_brief_occlusion_preserves_track_id():
    tracker = AnonymousTracker(manifest_path=None, max_age=6, n_init=3)
    try:
        frame = np.zeros((480, 640, 3), np.uint8)
        id_a_before = id_a_after = None
        id_b_all = set()
        for step in range(10):
            dets = []
            # Object A occluded on steps 4 and 5 (< max_age=6)
            if step not in (4, 5):
                dets.append(Detection((80 + step * 5, 100, 160 + step * 5, 180), 0.9))
            # Object B always visible far away
            dets.append(Detection((420 + step * 5, 220, 500 + step * 5, 300), 0.9))
            tracks = tracker.update(frame, dets)
            if step == 3:
                assert len(tracks) == 2
                tracks_sorted = sorted(tracks, key=lambda t: t["box"][0])
                id_a_before = tracks_sorted[0]["track_id"]
                id_b_all.add(tracks_sorted[1]["track_id"])
            elif step in (4, 5):
                assert len(tracks) == 1
                id_b_all.add(tracks[0]["track_id"])
            elif step == 6:
                assert len(tracks) == 2
                tracks_sorted = sorted(tracks, key=lambda t: t["box"][0])
                id_a_after = tracks_sorted[0]["track_id"]
                id_b_all.add(tracks_sorted[1]["track_id"])
        assert id_a_before is not None and id_a_before == id_a_after
        assert len(id_b_all) == 1
    finally:
        tracker.close()


def test_spatial_temporal_expiry_and_reset():
    tracker = AnonymousTracker(manifest_path=None, max_age=3, n_init=2)
    try:
        frame = np.zeros((480, 640, 3), np.uint8)
        for step in range(3):
            tracks = tracker.update(frame, [Detection((100, 100, 180, 180), 0.9)])
        assert len(tracks) == 1
        # Expire after max_age + 1 empty frames
        for _ in range(5):
            tracks = tracker.update(frame, [])
        assert tracks == []

        # Confirm again then explicit reset()
        for _ in range(3):
            tracks = tracker.update(frame, [Detection((100, 100, 180, 180), 0.9)])
        assert len(tracks) == 1
        tracker.reset()
        # Next single frame should be tentative (not confirmed)
        assert tracker.update(frame, [Detection((100, 100, 180, 180), 0.9)]) == []
    finally:
        tracker.close()


def test_monitoring_mode_never_calls_tracker():
    class CountingTracker:
        def __init__(self):
            self.calls = 0
            self.resets = 0
            self.info = {"mode": "spatial_temporal"}

        def update(self, frame, detections):
            self.calls += 1
            return []

        def reset(self):
            self.resets += 1

        def close(self):
            pass

    class DummyDetector:
        info = {"name": "dummy", "actual_backend": "onnxruntime_cpu"}

        def detect(self, frame):
            return [Detection((20, 20, 80, 80), 0.9)]

    tracker = CountingTracker()
    engine = Engine(lambda i: FakeCapture())
    engine.detector = DummyDetector()
    engine.tracker = tracker
    try:
        engine.start(CameraConfig())
        until(lambda: engine.total_frames >= 3)
        assert tracker.calls == 0
        assert all(m["tracking_ms"] == 0.0 for m in engine.metrics)
    finally:
        engine.stop()


def test_tracker_reset_on_mode_switch_stop_and_session_isolation():
    class StaticDetector:
        info = {"name": "static", "actual_backend": "onnxruntime_cpu"}

        def detect(self, frame):
            return [Detection((60, 60, 140, 140), 0.9)]

    tracker = AnonymousTracker(manifest_path=None, max_age=5, n_init=2)
    engine = Engine(lambda i: FakeCapture())
    engine.detector = StaticDetector()
    engine.tracker = tracker
    engine.set_mode("lab_active")
    try:
        engine.start(CameraConfig())
        until(lambda: engine.observation is not None and len(engine.observation["tracks"]) == 1)
        sess_1 = engine.observation["session"]
        # Switch to monitoring: tracker resets, observation cleared
        engine.set_mode("monitoring")
        until(lambda: engine.metrics[-1]["mode"] == "monitoring")
        assert engine.observation is None
        # Switch back to lab_active: must have brand new session ID (no stale session leakage)
        engine.set_mode("lab_active")
        until(lambda: engine.observation is not None and len(engine.observation["tracks"]) == 1)
        sess_2 = engine.observation["session"]
        assert sess_2 != sess_1
    finally:
        engine.stop()
    # After stop, tracker must be reset (empty)
    assert tracker.update(np.zeros((240, 320, 3), np.uint8), [Detection((60, 60, 140, 140), 0.9)]) == []
    tracker.close()


def test_tracker_exception_releases_camera_and_resets_tracker():
    class DummyDetector:
        info = {"name": "dummy", "actual_backend": "onnxruntime_cpu"}

        def detect(self, frame):
            return [Detection((20, 20, 80, 80), 0.9)]

    class BrokenTracker:
        def __init__(self):
            self.resets = 0
            self.info = {"mode": "spatial_temporal"}

        def update(self, frame, detections):
            raise RuntimeError("synthetic tracker failure")

        def reset(self):
            self.resets += 1

        def close(self):
            pass

    cap = FakeCapture()
    broken = BrokenTracker()
    engine = Engine(lambda i: cap)
    engine.detector = DummyDetector()
    engine.tracker = broken
    engine.set_mode("lab_active")
    engine.start(CameraConfig())
    until(lambda: engine.state == "error")
    until(lambda: cap.released)
    assert broken.resets >= 1
    assert "synthetic tracker failure" in engine.error
    assert engine.jpeg is None


@pytest.mark.skipif(not DET_WEIGHTS.exists(), reason="Real detection weights not installed")
def test_api_exposes_tracker_details_and_close_releases_resources(monkeypatch):
    monkeypatch.setenv("CV_DETECTOR_MANIFEST", str(DET_MANIFEST))
    monkeypatch.delenv("CV_TRACKER_MANIFEST", raising=False)
    engine = Engine(capture_factory=lambda i: FakeCapture())
    with TestClient(create_app(engine)) as client:
        st = client.get("/api/status").json()
        assert st["state"] == "stopped"
        assert st["models"]["deep_sort"].startswith("READY")
        td = st["tracker_details"]
        assert td["mode"] == "spatial_temporal"
        assert td["face_descriptors_used"] is False
        assert td["identity_matching"] is False
        assert td["startup_smoke_test"].startswith("PASS")
        tracker_ref = engine.tracker
    # After lifespan shutdown, engine.close() must have released tracker & detector
    assert engine.tracker is None
    assert engine.detector is None
    with pytest.raises(RuntimeError, match="closed"):
        tracker_ref.update(np.zeros((240, 320, 3), np.uint8), [])
