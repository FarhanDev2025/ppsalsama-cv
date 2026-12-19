"""Stage 3B End-to-End Synthetic Pipeline Integration Evaluation on Real Engine.

Runs the real cv_lab.engine.Engine (real preview thread + real async AI worker + real
AnonymousTracker in spatial_temporal Kalman/IoU mode + real FastAPI CSV v2 endpoint)
against deterministic synthetic frame generators and synthetic object detections.

Does NOT modify any model, threshold, input size, resolution, tracker parameters,
or dependencies. Does NOT open any physical webcam.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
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
from cv_lab.engine import CameraConfig, Engine, V1_METRIC_FIELDS, V2_EXTRA_FIELDS
from cv_lab.vision import AnonymousTracker, Detection


def _box_iou(a: tuple[int, int, int, int], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def _match_tracks(gt_boxes: dict[str, tuple[int, int, int, int]], tracks: list[dict], iou_thresh: float = 0.3):
    pairs = []
    for gt_id, gbox in gt_boxes.items():
        for t in tracks:
            iou = _box_iou(gbox, tuple(t["box"]))
            if iou >= iou_thresh:
                pairs.append((iou, gt_id, str(t["track_id"])))
    pairs.sort(reverse=True)
    matched: dict[str, str] = {}
    used: set[str] = set()
    for _, gt_id, tid in pairs:
        if gt_id not in matched and tid not in used:
            matched[gt_id] = tid
            used.add(tid)
    extras = max(0, len(tracks) - len(used))
    return matched, extras


class SyntheticFrameCapture:
    """Deterministic 1920x1080 non-biometric frame generator for Engine."""

    def __init__(
        self,
        sequences: list[dict[str, tuple[int, int, int, int]]],
        engine_ref: list[Engine],
        frame_sleep_s: float = 0.025,
        step_gate=None,
    ):
        self.sequences = sequences
        self.engine_ref = engine_ref
        self.frame_sleep_s = frame_sleep_s
        self.step_gate = step_gate
        self.idx = 0
        self.opened = True
        self.released = False
        self.width = 1920
        self.height = 1080
        self.fps = 30.0
        self._base = np.full((1080, 1920, 3), 24, dtype=np.uint8)

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.width = int(value)
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self.height = int(value)
        elif prop == cv2.CAP_PROP_FPS:
            self.fps = float(value)
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop == cv2.CAP_PROP_FPS:
            return float(self.fps)
        return 0.0

    def read(self):
        if not self.opened:
            return False, None
        eng = self.engine_ref[0] if self.engine_ref else None
        if self.step_gate is not None and eng is not None and eng.mode == "lab_active" and self.idx > 0:
            # Wait for async AI worker to finish the previous frame before emitting the next
            deadline = time.perf_counter() + 0.5
            while eng.mode == "lab_active" and not eng.stop_event.is_set():
                with eng.lock:
                    ai_done = eng._ai_pending is None
                if ai_done:
                    break
                if time.perf_counter() >= deadline:
                    break
                time.sleep(0.001)
            # Small pacing sleep so the harness observes every single published ai_frames step (1-by-1)
            time.sleep(self.frame_sleep_s)
        else:
            time.sleep(self.frame_sleep_s)

        seq_idx = min(self.idx, len(self.sequences) - 1)
        frame = self._base.copy()
        # Encode seq_idx in top-left 2 bytes (non-biometric metadata marker)
        frame[0, 0, 0] = seq_idx & 0xFF
        frame[0, 0, 1] = (seq_idx >> 8) & 0xFF
        for x1, y1, x2, y2 in self.sequences[seq_idx].values():
            cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 210, 200), 2)
        self.idx += 1
        return True, frame

    def release(self):
        self.opened = False
        self.released = True


class SyntheticSequenceDetector:
    """Deterministic synthetic detector returning ground-truth boxes encoded in frame[0,0]."""

    def __init__(self, sequences: list[dict[str, tuple[int, int, int, int]]]):
        self.sequences = sequences
        self.closed = False
        self.calls = 0
        self.processed_seq_indices: list[int] = []
        self.info = {
            "name": "synthetic-stage3b-pipeline",
            "provider": "SyntheticDeterministic",
            "requested_backend": "onnxruntime_cpu",
            "actual_backend": "onnxruntime_cpu",
            "execution_device": "CPU",
            "actual_precision": "FP32",
            "fallback_active": False,
            "fallback_reason": None,
            "compile_ms": 0.0,
            "input_size": 640,
            "threads": 2,
            "confidence_threshold": 0.4,
            "nms_iou_threshold": 0.45,
        }

    def detect(self, frame):
        self.calls += 1
        seq_idx = int(frame[0, 0, 0]) + (int(frame[0, 0, 1]) << 8)
        seq_idx = min(seq_idx, len(self.sequences) - 1)
        self.processed_seq_indices.append(seq_idx)
        return [Detection(box=tuple(map(float, box)), confidence=0.9) for box in self.sequences[seq_idx].values()]

    def close(self):
        self.closed = True


def _run_tracking_scenario(name: str, seq: list[dict[str, tuple[int, int, int, int]]], raw_rows: list[dict]) -> dict:
    import threading
    eng_ref: list[Engine] = []
    cap_holder: list[SyntheticFrameCapture] = []
    step_gate = threading.Event()

    def factory(_idx):
        cap = SyntheticFrameCapture(seq, eng_ref, frame_sleep_s=0.015, step_gate=True)
        cap_holder.append(cap)
        return cap

    engine = Engine(capture_factory=factory, preview_target_fps=120.0)
    eng_ref.append(engine)
    det = SyntheticSequenceDetector(seq)
    engine.detector = det
    engine.tracker = AnonymousTracker(None)
    engine.model_status["yolov8"] = "READY — synthetic pipeline test"
    engine.model_status["deep_sort"] = "READY — spatial-temporal Kalman/IoU; no face descriptors; field tracking NOT TESTED"

    observations: list[tuple[int, dict, float]] = []
    last_obs_ts = None
    engine.set_mode("lab_active")
    engine.start(CameraConfig())
    try:
        deadline = time.perf_counter() + 20.0
        while len(observations) < len(seq) and time.perf_counter() < deadline:
            with engine.lock:
                ai_cnt = engine.ai_frames
                obs = engine.observation
                latest = engine.metrics[-1] if engine.metrics else None
            if obs is not None and latest is not None and obs["timestamp"] != last_obs_ts:
                observations.append((ai_cnt, obs, float(latest["tracking_ms"])))
                last_obs_ts = obs["timestamp"]
            else:
                time.sleep(0.001)
    finally:
        engine.stop()

    cap_released = all(c.released for c in cap_holder)
    threads_stopped = (
        (engine.thread is None or not engine.thread.is_alive())
        and (engine.ai_thread is None or not engine.ai_thread.is_alive())
    )
    engine.close()

    # Evaluate trajectory metrics against GT aligned to observed frame indices
    gt_last_tid: dict[str, str] = {}
    id_switches = 0
    track_losses = 0
    duplicate_frames = 0
    expected_post_warmup = 0
    matched_post_warmup = 0
    max_active_tracks = 0
    tracking_ms_active: list[float] = []
    sessions_seen: set[str] = set()
    track_ids_by_step: list[tuple[int, list[str]]] = []

    # Align each published observation to its exact GT frame index via obs["faces"] boxes
    def _find_seq_idx(obs_faces: list[dict], start_hint: int) -> int:
        if not obs_faces:
            for k in range(start_hint, len(seq)):
                if not seq[k]:
                    return k
            return min(start_hint, len(seq) - 1)
        obs_boxes = sorted(tuple(int(round(v)) for v in f["box"]) for f in obs_faces)
        for k in range(start_hint, len(seq)):
            gt_boxes = sorted(seq[k].values())
            if gt_boxes == obs_boxes:
                return k
        return min(start_hint, len(seq) - 1)

    next_hint = 0
    for pub_idx, (ai_cnt, obs, trk_ms) in enumerate(observations):
        step_idx = _find_seq_idx(obs.get("faces", []), next_hint)
        next_hint = min(step_idx + 1, len(seq) - 1)
        gt_map = seq[step_idx]
        tracks = obs.get("tracks", [])
        sessions_seen.add(obs.get("session", ""))
        max_active_tracks = max(max_active_tracks, len(tracks))
        if gt_map:
            tracking_ms_active.append(trk_ms)

        matched, extras = _match_tracks(gt_map, tracks)
        if extras > 0:
            duplicate_frames += 1
        for gt_id, tid in matched.items():
            if gt_id in gt_last_tid and gt_last_tid[gt_id] != tid:
                id_switches += 1
            gt_last_tid[gt_id] = tid
        if pub_idx >= 2 and gt_map:
            expected_post_warmup += len(gt_map)
            matched_post_warmup += len(matched)
            if len(matched) < len(gt_map):
                track_losses += len(gt_map) - len(matched)

        tids = [str(t["track_id"]) for t in tracks]
        track_ids_by_step.append((step_idx, tids))
        raw_rows.append(
            {
                "scenario": name,
                "step_idx": step_idx,
                "ai_cnt": ai_cnt,
                "gt_count": len(gt_map),
                "face_count": len(obs.get("faces", [])),
                "active_tracks": len(tracks),
                "matched_count": len(matched),
                "extra_tracks": extras,
                "tracking_ms": round(trk_ms, 4),
                "session": obs.get("session", ""),
                "track_ids": "|".join(tids),
            }
        )

    arr = np.array(tracking_ms_active, dtype=np.float64) if tracking_ms_active else np.array([0.0])
    continuity = round(matched_post_warmup / expected_post_warmup, 4) if expected_post_warmup > 0 else None
    return {
        "scenario": name,
        "frames_target": len(seq),
        "frames_observed": len(observations),
        "unique_sessions": len(sessions_seen),
        "expected_gt_post_warmup": expected_post_warmup,
        "matched_post_warmup": matched_post_warmup,
        "continuity_ratio": continuity,
        "id_switches": id_switches,
        "track_loss_events": track_losses,
        "duplicate_track_frames": duplicate_frames,
        "max_active_tracks": max_active_tracks,
        "tracking_ms_active_mean": round(float(arr.mean()), 4),
        "tracking_ms_active_p95": round(float(np.percentile(arr, 95)), 4),
        "tracking_ms_active_max": round(float(arr.max()), 4),
        "cap_released": cap_released,
        "threads_stopped": threads_stopped,
        "_track_ids_by_step": track_ids_by_step,
        "_tracking_ms_active": tracking_ms_active,
    }


def _run_mode_switch_and_stop_start_checks(out_dir: Path) -> dict:
    # 1 moving object sequence long enough for lab_active -> monitoring -> lab_active -> stop -> start
    seq = [{"obj_iso": (200 + (i % 60) * 10, 320, 340 + (i % 60) * 10, 460)} for i in range(200)]
    eng_ref: list[Engine] = []
    caps: list[SyntheticFrameCapture] = []

    def factory(_idx):
        cap = SyntheticFrameCapture(seq, eng_ref, frame_sleep_s=0.015)
        caps.append(cap)
        return cap

    engine = Engine(capture_factory=factory, preview_target_fps=60.0)
    eng_ref.append(engine)
    det = SyntheticSequenceDetector(seq)
    engine.detector = det
    engine.tracker = AnonymousTracker(None)
    engine.model_status["yolov8"] = "READY — synthetic pipeline test"
    engine.model_status["deep_sort"] = "READY — spatial-temporal Kalman/IoU; no face descriptors; field tracking NOT TESTED"

    app = create_app(engine)
    client = TestClient(app)

    # Phase A: lab_active (wait for confirmed track)
    engine.set_mode("lab_active")
    engine.start(CameraConfig())
    s1_session = None
    s1_tracks = []
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        with engine.lock:
            obs = engine.observation
        if obs and obs.get("tracks"):
            s1_session = obs["session"]
            s1_tracks = [t["track_id"] for t in obs["tracks"]]
            break
        time.sleep(0.01)

    # Phase B: switch to monitoring
    engine.set_mode("monitoring")
    det_calls_before_mon = det.calls
    mon_deadline = time.perf_counter() + 0.35
    while time.perf_counter() < mon_deadline:
        time.sleep(0.02)
    with engine.lock:
        mon_obs = engine.observation
        mon_samples = [m for m in engine.metrics if m["mode"] == "monitoring"]
    det_calls_after_mon = det.calls
    mon_zero_det = all(m["detection_ms"] == 0.0 for m in mon_samples) and len(mon_samples) > 0
    mon_zero_trk = all(m["tracking_ms"] == 0.0 for m in mon_samples) and len(mon_samples) > 0
    mon_null_face = all(m["face_count"] is None for m in mon_samples)

    # Phase C: switch back to lab_active
    engine.set_mode("lab_active")
    # Capture first observation after mode switch (must not carry old confirmed track immediately on frame 1)
    s2_first_obs = None
    s2_session = None
    s2_tracks = []
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        with engine.lock:
            obs = engine.observation
        if obs is not None:
            if s2_first_obs is None:
                s2_first_obs = obs
            if obs.get("tracks"):
                s2_session = obs["session"]
                s2_tracks = [t["track_id"] for t in obs["tracks"]]
                break
        time.sleep(0.005)

    # Export real CSV v2 via FastAPI endpoint before stop
    csv_resp = client.get("/api/benchmark.csv?schema=v2")
    csv_text = csv_resp.text
    (out_dir / "stage3b_pipeline_telemetry_v2.csv").write_text(csv_text, encoding="utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    expected_cols = list(V1_METRIC_FIELDS + V2_EXTRA_FIELDS)
    csv_rows = list(reader)
    csv_cols_ok = reader.fieldnames == expected_cols
    csv_non_finite = 0
    for r in csv_rows:
        for k in ("read_ms", "detection_ms", "tracking_ms", "processing_ms", "loop_ms", "rss_mb", "process_cpu_percent"):
            if not math.isfinite(float(r[k])):
                csv_non_finite += 1

    # Phase D: stop() -> verify stopped & released -> start() again
    engine.stop()
    stopped_ok = (
        engine.state == "stopped"
        and engine.observation is None
        and caps[0].released
        and (engine.thread is None or not engine.thread.is_alive())
        and (engine.ai_thread is None or not engine.ai_thread.is_alive())
    )

    engine.start(CameraConfig())
    s3_session = None
    s3_tracks = []
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        with engine.lock:
            obs = engine.observation
        if obs and obs.get("tracks"):
            s3_session = obs["session"]
            s3_tracks = [t["track_id"] for t in obs["tracks"]]
            break
        time.sleep(0.005)

    engine.close()
    final_released = (
        engine.state == "stopped"
        and all(c.released for c in caps)
        and det.closed
        and engine.detector is None
        and engine.tracker is None
        and (engine.thread is None or not engine.thread.is_alive())
        and (engine.ai_thread is None or not engine.ai_thread.is_alive())
    )

    return {
        "mode_switch": {
            "session_1": s1_session,
            "session_1_tracks": s1_tracks,
            "monitoring_observation_is_none": mon_obs is None,
            "monitoring_sample_count": len(mon_samples),
            "monitoring_zero_detection_ms": mon_zero_det,
            "monitoring_zero_tracking_ms": mon_zero_trk,
            "monitoring_null_face_count": mon_null_face,
            "monitoring_detector_calls_delta": det_calls_after_mon - det_calls_before_mon,
            "session_2": s2_session,
            "session_2_tracks": s2_tracks,
            "session_changed_after_mode_switch": bool(s1_session and s2_session and s1_session != s2_session),
            "session_2_first_obs_has_zero_stale_tracks": (
                s2_first_obs is not None and s2_first_obs["session"] == s2_session and len(s2_first_obs.get("tracks", [])) == 0
            ),
        },
        "stop_start": {
            "stopped_and_released_between_runs": stopped_ok,
            "session_3": s3_session,
            "session_3_tracks": s3_tracks,
            "session_changed_after_stop_start": bool(s2_session and s3_session and s2_session != s3_session and s1_session != s3_session),
            "final_close_released_all": final_released,
        },
        "csv_v2": {
            "http_status": csv_resp.status_code,
            "columns_count": len(reader.fieldnames or []),
            "columns_match_contract": csv_cols_ok,
            "rows_exported": len(csv_rows),
            "non_finite_count": csv_non_finite,
            "has_both_modes": {"lab_active", "monitoring"}.issubset({r["mode"] for r in csv_rows}),
        },
    }


def main() -> int:
    out_dir = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage3b_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())
    rss_start = round(proc.memory_info().rss / (1024 * 1024), 2)

    raw_rows: list[dict] = []
    s1 = [{"obj_1": (120 + i * 10, 260, 260 + i * 10, 400)} for i in range(50)]
    s2 = [
        {
            "obj_1": (120 + i * 9, 180, 250 + i * 9, 310),
            "obj_2": (120 + i * 9, 580, 250 + i * 9, 710),
        }
        for i in range(50)
    ]
    s3 = [
        {
            "obj_1": (100 + i * 8, 120, 220 + i * 8, 240),
            "obj_2": (100 + i * 8, 420, 220 + i * 8, 540),
            "obj_3": (100 + i * 8, 720, 220 + i * 8, 840),
        }
        for i in range(50)
    ]
    s4 = [
        {} if 15 <= i < 20 else {"obj_occ": (200 + i * 8, 300, 340 + i * 8, 440)}
        for i in range(40)
    ]
    s5 = [
        {} if 15 <= i < 35 else {"obj_exp": (300 + i * 5, 300, 440 + i * 5, 440)}
        for i in range(50)
    ]

    scenarios = {}
    for name, seq in [
        ("P1_single_moving", s1),
        ("P2_two_moving", s2),
        ("P3_three_moving", s3),
        ("P4_occlusion_5f", s4),
        ("P5_expiry_20f", s5),
    ]:
        scenarios[name] = _run_tracking_scenario(name, seq, raw_rows)

    # Explicit expiry verification for P5
    p5_steps = scenarios["P5_expiry_20f"]["_track_ids_by_step"]
    ids_before = {t for idx, tids in p5_steps if 3 <= idx < 15 for t in tids}
    tracks_at_gap_end = [len(tids) for idx, tids in p5_steps if idx == 34]
    ids_after = {t for idx, tids in p5_steps if idx >= 38 for t in tids}
    scenarios["P5_expiry_20f"]["expired_cleanly_at_gap_end"] = len(tracks_at_gap_end) == 1 and tracks_at_gap_end[0] == 0
    scenarios["P5_expiry_20f"]["new_id_after_expiry"] = bool(ids_before) and bool(ids_after) and ids_before.isdisjoint(ids_after)

    lifecycle = _run_mode_switch_and_stop_start_checks(out_dir)

    pooled_active_ms = [v for sc in scenarios.values() for v in sc["_tracking_ms_active"]]
    arr_all = np.array(pooled_active_ms, dtype=np.float64)
    rss_end = round(proc.memory_info().rss / (1024 * 1024), 2)

    gates = {
        "G1_single_continuity_ge_0_98_0_dup": (
            scenarios["P1_single_moving"]["continuity_ratio"] >= 0.98
            and scenarios["P1_single_moving"]["id_switches"] == 0
            and scenarios["P1_single_moving"]["duplicate_track_frames"] == 0
        ),
        "G2_two_obj_continuity_ge_0_98_0_dup": (
            scenarios["P2_two_moving"]["continuity_ratio"] >= 0.98
            and scenarios["P2_two_moving"]["id_switches"] == 0
            and scenarios["P2_two_moving"]["duplicate_track_frames"] == 0
        ),
        "G3_three_obj_continuity_ge_0_98_0_dup": (
            scenarios["P3_three_moving"]["continuity_ratio"] >= 0.98
            and scenarios["P3_three_moving"]["id_switches"] == 0
            and scenarios["P3_three_moving"]["duplicate_track_frames"] == 0
        ),
        "G4_occlusion_5f_preserved_0_switch": (
            scenarios["P4_occlusion_5f"]["id_switches"] == 0
            and scenarios["P4_occlusion_5f"]["duplicate_track_frames"] == 0
        ),
        "G5_expiry_20f_clean_and_new_id": (
            scenarios["P5_expiry_20f"]["expired_cleanly_at_gap_end"]
            and scenarios["P5_expiry_20f"]["new_id_after_expiry"]
        ),
        "G6_monitoring_zero_ai_and_tracking": (
            lifecycle["mode_switch"]["monitoring_observation_is_none"]
            and lifecycle["mode_switch"]["monitoring_zero_detection_ms"]
            and lifecycle["mode_switch"]["monitoring_zero_tracking_ms"]
            and lifecycle["mode_switch"]["monitoring_null_face_count"]
            and lifecycle["mode_switch"]["monitoring_detector_calls_delta"] == 0
        ),
        "G7_session_reset_mode_switch_and_stop_start": (
            lifecycle["mode_switch"]["session_changed_after_mode_switch"]
            and lifecycle["stop_start"]["stopped_and_released_between_runs"]
            and lifecycle["stop_start"]["session_changed_after_stop_start"]
            and lifecycle["stop_start"]["final_close_released_all"]
        ),
        "G8_csv_v2_consistent": (
            lifecycle["csv_v2"]["http_status"] == 200
            and lifecycle["csv_v2"]["columns_match_contract"]
            and lifecycle["csv_v2"]["non_finite_count"] == 0
            and lifecycle["csv_v2"]["has_both_modes"]
        ),
        "G9_active_tracking_p95_le_10ms": float(np.percentile(arr_all, 95)) <= 10.0,
    }

    clean_scenarios = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
        for k, v in scenarios.items()
    }
    summary = {
        "pipeline_active_tracking_overhead": {
            "active_frame_count": len(pooled_active_ms),
            "tracking_ms_mean": round(float(arr_all.mean()), 4),
            "tracking_ms_median": round(float(np.median(arr_all)), 4),
            "tracking_ms_p95": round(float(np.percentile(arr_all, 95)), 4),
            "tracking_ms_max": round(float(arr_all.max()), 4),
        },
        "rss_mb": {"start": rss_start, "end": rss_end},
        "scenarios": clean_scenarios,
        "lifecycle": lifecycle,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }

    raw_csv = out_dir / "stage3b_pipeline_tracks_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    (out_dir / "stage3b_pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
