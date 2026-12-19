"""Stage 3B Synthetic Ground-Truth Tracker Evaluation & Active-Object Overhead Benchmark.

Evaluates AnonymousTracker (Deep SORT spatial-temporal Kalman/IoU, no face descriptors)
on deterministic synthetic multi-object sequences with exact ground-truth trajectories:
  S1_single_steady      : 1 active moving object (confirmation n_init=3, continuity, 0 duplicates)
  S2_multi_parallel_3   : 3 active parallel moving objects (continuity, 0 duplicates, 0 ID switches)
  S3_brief_occlusion    : 1 active object occluded for 5 frames (< max_age=15), must keep same ID
  S4_long_expiry        : 1 active object missing for 20 frames (> max_age=15), must expire & get new ID
  S5_crossing_stress    : 2 active objects crossing paths (documents spatial-temporal ID-switch behavior)
  S6_session_reset      : reset() between sessions ensures zero carryover and fresh ephemeral IDs

Also measures active-object tracking_ms (mean, median, P95, max) across 1, 2, and 3 active objects
(never empty frames only) plus RSS memory before/loaded/after close().

Does NOT modify model weights, thresholds, tracker parameters, or open any webcam.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.vision import AnonymousTracker, Detection


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def _match_tracks_to_gt(
    gt_boxes: dict[str, tuple[int, int, int, int]],
    tracks: list,
    iou_thresh: float = 0.3,
) -> tuple[dict[str, str], int]:
    """Greedy one-to-one matching from GT object IDs to tracker track_ids."""
    pairs = []
    for gt_id, gbox in gt_boxes.items():
        for t in tracks:
            iou = _box_iou(gbox, tuple(t["box"]))
            if iou >= iou_thresh:
                pairs.append((iou, gt_id, t["track_id"]))
    pairs.sort(reverse=True)
    matched_gt: dict[str, str] = {}
    used_tracks: set[str] = set()
    for _, gt_id, tid in pairs:
        if gt_id not in matched_gt and tid not in used_tracks:
            matched_gt[gt_id] = tid
            used_tracks.add(tid)
    extra_tracks = max(0, len(tracks) - len(used_tracks))
    return matched_gt, extra_tracks


def _make_det(bbox: tuple[int, int, int, int], conf: float = 0.9) -> Detection:
    return Detection(box=bbox, confidence=conf)


def _eval_sequence(
    tracker: AnonymousTracker,
    name: str,
    frames_gt: list[dict[str, tuple[int, int, int, int]]],
    warmup_frames: int = 2,
    raw_rows: list[dict] | None = None,
) -> dict:
    tracker.reset()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    latencies_ms: list[float] = []
    gt_last_tid: dict[str, str] = {}
    gt_first_confirmed_frame: dict[str, int] = {}
    id_switches = 0
    track_losses = 0
    duplicate_frames = 0
    matched_post_warmup = 0
    expected_post_warmup = 0
    max_active_tracks = 0

    for idx, gt_map in enumerate(frames_gt):
        dets = [_make_det(box) for box in gt_map.values()]
        t0 = time.perf_counter()
        tracks = tracker.update(frame, dets)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        max_active_tracks = max(max_active_tracks, len(tracks))

        matched, extras = _match_tracks_to_gt(gt_map, tracks)
        if extras > 0:
            duplicate_frames += 1

        for gt_id, tid in matched.items():
            if gt_id not in gt_first_confirmed_frame:
                gt_first_confirmed_frame[gt_id] = idx
            if gt_id in gt_last_tid and gt_last_tid[gt_id] != tid:
                id_switches += 1
            gt_last_tid[gt_id] = tid

        if idx >= warmup_frames and gt_map:
            expected_post_warmup += len(gt_map)
            matched_post_warmup += len(matched)
            missing = len(gt_map) - len(matched)
            if missing > 0:
                track_losses += missing

        if raw_rows is not None:
            raw_rows.append(
                {
                    "scenario": name,
                    "frame_idx": idx,
                    "gt_count": len(gt_map),
                    "active_tracks": len(tracks),
                    "matched_count": len(matched),
                    "extra_tracks": extras,
                    "tracking_ms": round(dt_ms, 4),
                    "track_ids": "|".join(t["track_id"] for t in tracks),
                }
            )

    continuity = (
        round(matched_post_warmup / expected_post_warmup, 4)
        if expected_post_warmup > 0
        else None
    )
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "scenario": name,
        "frames": len(frames_gt),
        "expected_gt_observations_post_warmup": expected_post_warmup,
        "matched_observations_post_warmup": matched_post_warmup,
        "continuity_ratio": continuity,
        "id_switches": id_switches,
        "track_loss_events": track_losses,
        "duplicate_track_frames": duplicate_frames,
        "max_active_tracks": max_active_tracks,
        "first_confirmed_frame": gt_first_confirmed_frame,
        "tracking_ms_mean": round(float(arr.mean()), 4),
        "tracking_ms_median": round(float(np.median(arr)), 4),
        "tracking_ms_p95": round(float(np.percentile(arr, 95)), 4),
        "tracking_ms_max": round(float(arr.max()), 4),
    }


def build_scenarios() -> dict[str, list[dict[str, tuple[int, int, int, int]]]]:
    # S1: Single steady object across 60 frames
    s1 = [
        {"obj_a": (120 + i * 10, 240, 260 + i * 10, 380)}
        for i in range(60)
    ]

    # S2: 3 active objects moving in parallel across 60 frames
    s2 = [
        {
            "obj_1": (100 + i * 8, 120, 220 + i * 8, 240),
            "obj_2": (100 + i * 8, 420, 220 + i * 8, 540),
            "obj_3": (100 + i * 8, 720, 220 + i * 8, 840),
        }
        for i in range(60)
    ]

    # S3: Brief occlusion (visible 15 frames, occluded 5 frames < max_age=15, visible 20 frames)
    s3 = []
    for i in range(40):
        if 15 <= i < 20:
            s3.append({})
        else:
            s3.append({"obj_occ": (200 + i * 8, 300, 340 + i * 8, 440)})

    # S4: Long occlusion > max_age=15 (visible 15 frames, missing 20 frames, re-enters 15 frames)
    s4 = []
    for i in range(50):
        if 15 <= i < 35:
            s4.append({})
        else:
            s4.append({"obj_exp": (300 + i * 5, 300, 440 + i * 5, 440)})

    # S5: Crossing trajectories stress test (2 objects cross at frame ~20)
    s5 = []
    for i in range(45):
        x1 = 200 + i * 14
        x2 = 760 - i * 14
        s5.append(
            {
                "cross_a": (x1, 350, x1 + 120, 470),
                "cross_b": (x2, 350, x2 + 120, 470),
            }
        )

    return {
        "S1_single_steady": s1,
        "S2_multi_parallel_3": s2,
        "S3_brief_occlusion_5f": s3,
        "S4_long_expiry_20f": s4,
        "S5_crossing_stress": s5,
    }


def main() -> int:
    out_dir = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage3b"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process(os.getpid())
    rss_before_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    tracker = AnonymousTracker(None)
    rss_loaded_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    raw_rows: list[dict] = []
    scenarios = build_scenarios()
    results: dict[str, dict] = {}
    for name, seq in scenarios.items():
        results[name] = _eval_sequence(tracker, name, seq, warmup_frames=2, raw_rows=raw_rows)

    # S6: Session reset isolation check
    tracker.reset()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    s6_before = []
    for i in range(5):
        s6_before = tracker.update(frame, [_make_det((400 + i * 4, 300, 520 + i * 4, 420))])
    tracker.reset()
    s6_after_first_frame = tracker.update(frame, [_make_det((420, 300, 540, 420))])
    s6_result = {
        "scenario": "S6_session_reset",
        "tracks_before_reset": len(s6_before),
        "tracks_immediately_after_reset_frame1": len(s6_after_first_frame),
        "reset_clean": len(s6_before) == 1 and len(s6_after_first_frame) == 0,
    }

    # Explicit expiry verification for S4: ID after 20-frame gap must differ from ID before gap
    s4_raw = [r for r in raw_rows if r["scenario"] == "S4_long_expiry_20f"]
    s4_ids_before = {r["track_ids"] for r in s4_raw if 3 <= r["frame_idx"] < 15 and r["track_ids"]}
    s4_ids_during_end = [r["active_tracks"] for r in s4_raw if r["frame_idx"] == 34]
    s4_ids_after = {r["track_ids"] for r in s4_raw if r["frame_idx"] >= 38 and r["track_ids"]}
    results["S4_long_expiry_20f"]["expired_cleanly_at_gap_end"] = (
        len(s4_ids_during_end) == 1 and s4_ids_during_end[0] == 0
    )
    results["S4_long_expiry_20f"]["new_id_after_expiry"] = (
        bool(s4_ids_before) and bool(s4_ids_after) and s4_ids_before.isdisjoint(s4_ids_after)
    )

    # Pooled active-object overhead across S1 + S2 + S3(active frames) + S5
    active_latencies = [
        r["tracking_ms"] for r in raw_rows if r["gt_count"] > 0
    ]
    arr_active = np.array(active_latencies, dtype=np.float64)

    tracker_info = dict(tracker.info)
    tracker.close()
    rss_closed_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    gates = {
        "G1_single_steady_continuity_ge_0_98_and_0_dup": (
            results["S1_single_steady"]["continuity_ratio"] >= 0.98
            and results["S1_single_steady"]["id_switches"] == 0
            and results["S1_single_steady"]["duplicate_track_frames"] == 0
        ),
        "G2_multi_parallel_3_continuity_ge_0_98_and_0_dup": (
            results["S2_multi_parallel_3"]["continuity_ratio"] >= 0.98
            and results["S2_multi_parallel_3"]["id_switches"] == 0
            and results["S2_multi_parallel_3"]["duplicate_track_frames"] == 0
        ),
        "G3_brief_occlusion_5f_preserved_0_id_switch": (
            results["S3_brief_occlusion_5f"]["id_switches"] == 0
            and results["S3_brief_occlusion_5f"]["duplicate_track_frames"] == 0
        ),
        "G4_long_expiry_20f_clean_and_new_id": (
            results["S4_long_expiry_20f"]["expired_cleanly_at_gap_end"]
            and results["S4_long_expiry_20f"]["new_id_after_expiry"]
        ),
        "G5_session_reset_clean": s6_result["reset_clean"],
        "G6_active_tracking_p95_le_10ms": float(np.percentile(arr_active, 95)) <= 10.0,
    }

    summary = {
        "tracker_details": tracker_info,
        "rss_mb": {
            "before_load": rss_before_mb,
            "after_load": rss_loaded_mb,
            "after_close": rss_closed_mb,
        },
        "active_object_overhead": {
            "active_frame_count": len(active_latencies),
            "tracking_ms_mean": round(float(arr_active.mean()), 4),
            "tracking_ms_median": round(float(np.median(arr_active)), 4),
            "tracking_ms_p95": round(float(np.percentile(arr_active, 95)), 4),
            "tracking_ms_max": round(float(arr_active.max()), 4),
        },
        "scenarios": results,
        "session_reset": s6_result,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }

    raw_csv = out_dir / "stage3b_synthetic_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    summary_json = out_dir / "stage3b_synthetic_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
