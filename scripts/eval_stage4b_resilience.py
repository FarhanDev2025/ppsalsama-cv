"""Stage 4B Resilience & Fault Recovery Evaluation (R1–R6).

Exercises the real cv_lab.engine.Engine, real FaceDetector (models/detector.json),
real AnonymousTracker(None) (spatial_temporal, no face descriptors), and real FastAPI app
across 6 resilience & fault-recovery criteria:
  R1: 10 repeated start/stop cycles (0 orphan threads, 10 unique sessions, 100% release)
  R2: 10 rapid monitoring <-> lab_active cycles (0 state bleed, 0% AI/tracking in monitoring)
  R3: Repeated CPU <-> OpenVINO GPU FP32 backend switches + HTTP 409 guard while running
  R4: Camera fault injection (open fail, mid-stream read drop, blocked driver stop_pending + recovery)
  R5: GPU detector runtime exception fallback + tracker runtime exception safe release
  R6: FastAPI lifespan clean shutdown (engine.close() releases camera, detector, tracker)

Does NOT open any physical webcam or modify model/thresholds/resolution/tracker params/dependencies.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.api import create_app
from cv_lab.engine import CameraConfig, Engine
from cv_lab.vision import AnonymousTracker, Detection


class _MockCapture:
    def __init__(self, open_ok=True, fail_after=None, block_event: threading.Event | None = None):
        self.open_ok = open_ok
        self.fail_after = fail_after
        self.block_event = block_event
        self.opened = open_ok
        self.released = False
        self.reads = 0
        self._frame = np.full((1080, 1920, 3), 32, dtype=np.uint8)

    def isOpened(self):
        return self.opened

    def set(self, _prop, _val):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 1920.0
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 1080.0
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        return 0.0

    def read(self):
        if not self.opened:
            return False, None
        if self.block_event is not None and self.reads >= 2:
            self.block_event.wait(timeout=10.0)
            return False, None
        if self.fail_after is not None and self.reads >= self.fail_after:
            return False, None
        self.reads += 1
        time.sleep(0.01)
        return True, self._frame.copy()

    def release(self):
        self.opened = False
        self.released = True


class _CountingDetector:
    def __init__(self, raise_on_call: int | None = None, backend: str = "onnxruntime_cpu"):
        self.calls = 0
        self.raise_on_call = raise_on_call
        self.closed = False
        self.actual_backend = backend
        self.info = {
            "name": "synthetic-resilience-det",
            "provider": "SyntheticDeterministic",
            "requested_backend": backend,
            "actual_backend": backend,
            "execution_device": "['GPU.0']" if backend == "openvino_gpu_fp32" else "CPU",
            "actual_precision": "FP32",
            "fallback_active": False,
            "fallback_reason": None,
            "compile_ms": 0.0,
            "input_size": 640,
            "threads": 2,
            "confidence_threshold": 0.4,
            "nms_iou_threshold": 0.45,
        }

    def detect(self, _frame):
        self.calls += 1
        if self.raise_on_call is not None and self.calls >= self.raise_on_call:
            raise RuntimeError("Simulated GPU inference failure")
        dx = (self.calls % 20) * 6
        return [Detection(box=(200.0 + dx, 250.0, 340.0 + dx, 390.0), confidence=0.9)]

    def close(self):
        self.closed = True


def _wait_for(pred, timeout: float = 5.0, step: float = 0.01) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if pred():
            return True
        time.sleep(step)
    return False


def run_r1_start_stop_10_cycles() -> dict:
    proc = psutil.Process(os.getpid())
    rss_start = round(proc.memory_info().rss / (1024 * 1024), 2)
    caps: list[_MockCapture] = []

    def factory(_idx):
        c = _MockCapture(open_ok=True)
        caps.append(c)
        return c

    engine = Engine(capture_factory=factory, preview_target_fps=60.0)
    engine.detector = _CountingDetector()
    engine.tracker = AnonymousTracker(None)
    engine.set_mode("lab_active")

    sessions = []
    all_stopped = True
    orphan_threads = 0
    for _ in range(10):
        engine.start(CameraConfig())
        _wait_for(lambda: engine.state == "running" and engine.total_frames >= 2, timeout=3.0)
        sessions.append(engine.session)
        engine.stop()
        if engine.state != "stopped" or engine.observation is not None:
            all_stopped = False
        if (engine.thread and engine.thread.is_alive()) or (engine.ai_thread and engine.ai_thread.is_alive()):
            orphan_threads += 1

    engine.close()
    gc.collect()
    rss_end = round(proc.memory_info().rss / (1024 * 1024), 2)
    all_released = len(caps) == 10 and all(c.released for c in caps)
    passed = all_stopped and orphan_threads == 0 and len(set(sessions)) == 10 and all_released
    return {
        "cycles": 10,
        "unique_sessions": len(set(sessions)),
        "all_stopped_cleanly": all_stopped,
        "orphan_threads": orphan_threads,
        "all_captures_released": all_released,
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "rss_delta_mb": round(rss_end - rss_start, 2),
        "pass": passed,
    }


def run_r2_mode_switch_10_cycles() -> dict:
    caps: list[_MockCapture] = []
    engine = Engine(capture_factory=lambda _i: (caps.append(_MockCapture()) or caps[-1]), preview_target_fps=60.0)
    det = _CountingDetector()
    engine.detector = det
    engine.tracker = AnonymousTracker(None)
    engine.set_mode("lab_active")
    engine.start(CameraConfig())

    sessions = []
    mon_violations = 0
    stale_leaks = 0
    try:
        for _ in range(10):
            _wait_for(lambda: engine.observation is not None and len(engine.observation.get("tracks", [])) >= 1, timeout=3.0)
            s_active = engine.observation["session"] if engine.observation else None
            if s_active:
                sessions.append(s_active)

            engine.set_mode("monitoring")
            calls_before = det.calls
            time.sleep(0.08)
            with engine.lock:
                mon_obs = engine.observation
                mon_rows = [m for m in list(engine.metrics)[-5:] if m["mode"] == "monitoring"]
            if (
                mon_obs is not None
                or det.calls != calls_before
                or not mon_rows
                or any(m["detection_ms"] != 0.0 or m["tracking_ms"] != 0.0 or m["face_count"] is not None for m in mon_rows)
            ):
                mon_violations += 1

            engine.set_mode("lab_active")
            # Wait for first observation of new lab_active session: must NOT immediately have old confirmed track
            first_obs = None
            _wait_for(lambda: engine.observation is not None, timeout=3.0)
            with engine.lock:
                first_obs = engine.observation
            if first_obs is None or first_obs["session"] == s_active:
                stale_leaks += 1
    finally:
        engine.close()

    passed = len(set(sessions)) == 10 and mon_violations == 0 and stale_leaks == 0 and all(c.released for c in caps)
    return {
        "cycles": 10,
        "unique_lab_active_sessions": len(set(sessions)),
        "monitoring_violations": mon_violations,
        "stale_session_leaks": stale_leaks,
        "all_captures_released": all(c.released for c in caps),
        "pass": passed,
    }


def run_r3_backend_switch_cycles() -> dict:
    proc = psutil.Process(os.getpid())
    manifest = str(ROOT / "models" / "detector.json")
    has_openvino = False
    try:
        import openvino  # noqa: F401
        has_openvino = True
    except Exception:
        has_openvino = False

    caps: list[_MockCapture] = []
    engine = Engine(capture_factory=lambda _i: (caps.append(_MockCapture()) or caps[-1]), preview_target_fps=30.0)
    engine.load_models(manifest, backend="onnxruntime_cpu")
    app = create_app(engine)

    rss_start = round(proc.memory_info().rss / (1024 * 1024), 2)
    switch_log = []
    with TestClient(app) as client:
        tok = client.get("/api/session").json()["token"]
        hdr = {"X-Lab-Token": tok}

        for cycle in range(3):
            r_gpu = client.post("/api/backend", headers=hdr, json={"backend": "openvino_gpu_fp32"})
            d_gpu = r_gpu.json()["detector_details"]
            switch_log.append(
                {
                    "cycle": cycle + 1,
                    "requested": "openvino_gpu_fp32",
                    "http": r_gpu.status_code,
                    "actual": d_gpu["actual_backend"],
                    "device": d_gpu["execution_device"],
                    "precision": d_gpu["actual_precision"],
                    "fallback": d_gpu["fallback_active"],
                    "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                }
            )
            r_cpu = client.post("/api/backend", headers=hdr, json={"backend": "onnxruntime_cpu"})
            d_cpu = r_cpu.json()["detector_details"]
            switch_log.append(
                {
                    "cycle": cycle + 1,
                    "requested": "onnxruntime_cpu",
                    "http": r_cpu.status_code,
                    "actual": d_cpu["actual_backend"],
                    "device": d_cpu["execution_device"],
                    "precision": d_cpu["actual_precision"],
                    "fallback": d_cpu["fallback_active"],
                    "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                }
            )

        # Verify HTTP 409 when switching backend while camera is running
        client.post("/api/camera/start", headers=hdr, json={"index": 0})
        _wait_for(lambda: engine.state == "running", timeout=3.0)
        r_409 = client.post("/api/backend", headers=hdr, json={"backend": "openvino_gpu_fp32"})
        client.post("/api/camera/stop", headers=hdr)

    gc.collect()
    rss_end = round(proc.memory_info().rss / (1024 * 1024), 2)

    if has_openvino:
        gpu_ok = all(
            s["http"] == 200 and s["actual"] == "openvino_gpu_fp32" and s["precision"] == "FP32" and not s["fallback"]
            for s in switch_log
            if s["requested"] == "openvino_gpu_fp32"
        )
    else:
        gpu_ok = all(
            s["http"] == 200 and s["actual"] == "onnxruntime_cpu" and s["fallback"] is True
            for s in switch_log
            if s["requested"] == "openvino_gpu_fp32"
        )
    cpu_ok = all(
        s["http"] == 200 and s["actual"] == "onnxruntime_cpu" and not s["fallback"]
        for s in switch_log
        if s["requested"] == "onnxruntime_cpu"
    )
    guard_409_ok = r_409.status_code == 409
    return {
        "has_openvino_in_env": has_openvino,
        "round_trip_cycles": 3,
        "total_switches": len(switch_log),
        "gpu_switches_ok": gpu_ok,
        "cpu_switches_ok": cpu_ok,
        "running_switch_rejected_409": guard_409_ok,
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "switches": switch_log,
        "pass": gpu_ok and cpu_ok and guard_409_ok,
    }


def run_r4_camera_fault_injection() -> dict:
    # 4a: Camera fails to open (isOpened=False) -> reconnecting + release -> auto-recovers on next attempt
    caps_a: list[_MockCapture] = []
    open_plan = [False, True]

    def fac_a(_i):
        c = _MockCapture(open_ok=open_plan.pop(0) if open_plan else True)
        caps_a.append(c)
        return c

    eng_a = Engine(capture_factory=fac_a, preview_target_fps=60.0)
    eng_a.start(CameraConfig())
    open_fail_handled = _wait_for(
        lambda: eng_a.state == "reconnecting" and eng_a.error is not None and len(caps_a) >= 1 and caps_a[0].released,
        timeout=3.0,
    )
    open_recovered = _wait_for(
        lambda: eng_a.state == "running" and eng_a.error is None and eng_a.total_frames >= 2,
        timeout=4.0,
    )
    eng_a.close()

    # 4b: Mid-stream read() drop after 5 frames -> reconnecting + release + clear obs -> auto-recovers with new session
    caps_b: list[_MockCapture] = []
    fail_plan = [5, None]

    def fac_b(_i):
        c = _MockCapture(open_ok=True, fail_after=fail_plan.pop(0) if fail_plan else None)
        caps_b.append(c)
        return c

    eng_b = Engine(capture_factory=fac_b, preview_target_fps=60.0)
    eng_b.detector = _CountingDetector()
    eng_b.tracker = AnonymousTracker(None)
    eng_b.set_mode("lab_active")
    eng_b.start(CameraConfig())
    _wait_for(lambda: eng_b.state == "running" and eng_b.session is not None, timeout=3.0)
    session_before_drop = eng_b.session
    mid_drop_handled = _wait_for(
        lambda: eng_b.state == "reconnecting" and eng_b.observation is None and len(caps_b) >= 1 and caps_b[0].released,
        timeout=3.0,
    )
    mid_drop_recovered = _wait_for(
        lambda: eng_b.state == "running"
        and eng_b.error is None
        and eng_b.session != session_before_drop
        and len(caps_b) >= 2
        and eng_b.total_frames >= 6,
        timeout=4.0,
    )
    eng_b.close()

    # 4c: Blocked driver (stop_pending) -> HTTP 409 on stop & second start -> unblock & recover
    unblock = threading.Event()
    caps_c: list[_MockCapture] = []
    block_plan = [unblock, None]

    def fac_c(_i):
        c = _MockCapture(open_ok=True, block_event=block_plan.pop(0) if block_plan else None)
        caps_c.append(c)
        return c

    eng_c = Engine(capture_factory=fac_c, preview_target_fps=60.0)
    app_c = create_app(eng_c)
    with TestClient(app_c) as client:
        tok = client.get("/api/session").json()["token"]
        hdr = {"X-Lab-Token": tok}
        client.post("/api/camera/start", headers=hdr, json={"index": 0})
        _wait_for(lambda: len(caps_c) == 1 and caps_c[0].reads >= 2, timeout=3.0)
        time.sleep(0.05)  # now blocked inside read()
        r_stop_409 = client.post("/api/camera/stop", headers=hdr)
        r_start_409 = client.post("/api/camera/start", headers=hdr, json={"index": 0})
        stop_pending_state = eng_c.state
        # Release blocked driver and recover
        unblock.set()
        _wait_for(lambda: eng_c.thread is None or not eng_c.thread.is_alive(), timeout=3.0)
        r_stop_ok = client.post("/api/camera/stop", headers=hdr)
        r_recover = client.post("/api/camera/start", headers=hdr, json={"index": 0})
        blocked_recovered = _wait_for(lambda: eng_c.state == "running" and eng_c.total_frames >= 2, timeout=3.0)
        client.post("/api/camera/stop", headers=hdr)

    stop_pending_ok = (
        r_stop_409.status_code == 409
        and r_start_409.status_code == 409
        and stop_pending_state == "stop_pending"
        and r_stop_ok.status_code == 200
        and r_recover.status_code == 200
        and blocked_recovered
    )
    return {
        "open_fail_handled": open_fail_handled,
        "open_fail_recovered": open_recovered,
        "mid_stream_drop_handled": mid_drop_handled,
        "mid_stream_drop_recovered": mid_drop_recovered,
        "stop_pending_409_and_recovered": stop_pending_ok,
        "pass": open_fail_handled and open_recovered and mid_drop_handled and mid_drop_recovered and stop_pending_ok,
    }


def run_r5_detector_and_tracker_faults() -> dict:
    # 5a: Simulated GPU detector runtime failure -> safe release + explicit CPU fallback
    caps_g: list[_MockCapture] = []
    eng_g = Engine(capture_factory=lambda _i: (caps_g.append(_MockCapture()) or caps_g[-1]), preview_target_fps=60.0)
    eng_g.detector_manifest = str(ROOT / "models" / "detector.json")
    eng_g.requested_backend = "openvino_gpu_fp32"
    eng_g.detector = _CountingDetector(raise_on_call=2, backend="openvino_gpu_fp32")
    eng_g.tracker = AnonymousTracker(None)
    eng_g.set_mode("lab_active")
    eng_g.start(CameraConfig())
    _wait_for(lambda: eng_g.state == "error" and eng_g.detector is not None and eng_g.detector.info.get("actual_backend") == "onnxruntime_cpu", timeout=8.0)
    gpu_fallback_ok = (
        eng_g.detector.info.get("actual_backend") == "onnxruntime_cpu"
        and eng_g.detector.info.get("fallback_active") is True
        and caps_g[0].released
    )
    eng_g.close()

    # 5b: Simulated tracker runtime exception -> safe camera release + error recorded + no deadlock
    class _FailingTracker:
        info = {"mode": "spatial_temporal"}
        def __init__(self):
            self.reset_count = 0
        def update(self, _frame, _dets):
            raise RuntimeError("Simulated tracker failure")
        def reset(self):
            self.reset_count += 1
        def close(self):
            self.reset()

    caps_t: list[_MockCapture] = []
    eng_t = Engine(capture_factory=lambda _i: (caps_t.append(_MockCapture()) or caps_t[-1]), preview_target_fps=60.0)
    eng_t.detector = _CountingDetector()
    ft = _FailingTracker()
    eng_t.tracker = ft
    eng_t.set_mode("lab_active")
    eng_t.start(CameraConfig())
    _wait_for(lambda: eng_t.state == "error" and caps_t[0].released, timeout=5.0)
    tracker_fault_ok = (
        eng_t.state == "error"
        and "Simulated tracker failure" in (eng_t.error or "")
        and caps_t[0].released
        and ft.reset_count >= 1
    )
    eng_t.close()

    return {
        "gpu_runtime_error_fallback_to_cpu": gpu_fallback_ok,
        "tracker_runtime_error_releases_and_resets": tracker_fault_ok,
        "pass": gpu_fallback_ok and tracker_fault_ok,
    }


def run_r6_lifespan_shutdown() -> dict:
    caps: list[_MockCapture] = []
    engine = Engine(capture_factory=lambda _i: (caps.append(_MockCapture()) or caps[-1]), preview_target_fps=60.0)
    det = _CountingDetector()
    engine.detector = det
    engine.tracker = AnonymousTracker(None)
    engine.set_mode("lab_active")
    app = create_app(engine)

    with TestClient(app) as client:
        tok = client.get("/api/session").json()["token"]
        client.post("/api/camera/start", headers={"X-Lab-Token": tok}, json={"index": 0})
        _wait_for(lambda: engine.state == "running" and engine.total_frames >= 2, timeout=3.0)
        # Exit TestClient WITHOUT manual stop -> lifespan shutdown MUST clean everything up

    passed = (
        engine.state == "stopped"
        and engine.detector is None
        and engine.tracker is None
        and det.closed
        and all(c.released for c in caps)
        and (engine.thread is None or not engine.thread.is_alive())
        and (engine.ai_thread is None or not engine.ai_thread.is_alive())
    )
    return {
        "state_after_shutdown": engine.state,
        "detector_closed_and_cleared": det.closed and engine.detector is None,
        "tracker_cleared": engine.tracker is None,
        "capture_released": all(c.released for c in caps),
        "threads_stopped": (engine.thread is None or not engine.thread.is_alive()) and (engine.ai_thread is None or not engine.ai_thread.is_alive()),
        "pass": passed,
    }


def main() -> int:
    out_dir = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage4b"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "R1_start_stop_10_cycles": run_r1_start_stop_10_cycles(),
        "R2_mode_switch_10_cycles": run_r2_mode_switch_10_cycles(),
        "R3_backend_switch_cycles": run_r3_backend_switch_cycles(),
        "R4_camera_fault_injection": run_r4_camera_fault_injection(),
        "R5_detector_and_tracker_faults": run_r5_detector_and_tracker_faults(),
        "R6_lifespan_shutdown": run_r6_lifespan_shutdown(),
    }
    summary = {
        "results": results,
        "gates": {k: v["pass"] for k, v in results.items()},
        "all_gates_pass": all(v["pass"] for v in results.values()),
    }
    (out_dir / "stage4b_resilience_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
