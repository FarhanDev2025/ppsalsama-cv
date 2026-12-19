"""Objective Analyzer for Stage 4C Controlled Active-Object Tracking (CSV v2 + Obs JSONL)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
import numpy as np


def _parse_ts(s: str) -> float:
    return datetime.fromisoformat(s).timestamp()


def _ival(v: str | None) -> int:
    return int(v) if v not in (None, "") else 0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def analyze_stage4c(csv_path: Path, obs_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        cols = list(r.fieldnames or [])
        rows = list(r)

    ts = [_parse_ts(x["timestamp"]) for x in rows]
    dur_total = ts[-1] - ts[0] if len(ts) >= 2 else 0.0
    dt_ms = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
    gaps_gt_300 = [round(d, 3) for d in dt_ms if d > 300.0]

    non_finite = 0
    max_sum_err = 0.0
    modes: dict[str, int] = {}
    fallbacks: dict[str, int] = {}
    face_counts: dict[str, int] = {}
    for x in rows:
        for k in ("read_ms", "detection_ms", "tracking_ms", "processing_ms", "loop_ms", "process_cpu_percent", "rss_mb"):
            if not math.isfinite(float(x[k])):
                non_finite += 1
        err = abs((float(x["read_ms"]) + float(x["processing_ms"])) - float(x["loop_ms"]))
        if err > max_sum_err:
            max_sum_err = err
        modes[x["mode"]] = modes.get(x["mode"], 0) + 1
        fb = x.get("fallback_active", "")
        fallbacks[fb] = fallbacks.get(fb, 0) + 1
        fc = x.get("face_count", "")
        face_counts[fc] = face_counts.get(fc, 0) + 1

    # Unique inferences on lab_active rows, split into all vs active-object (face_count >= 1)
    lab_rows = [x for x in rows if x["mode"] == "lab_active"]
    mon_rows = [x for x in rows if x["mode"] == "monitoring"]
    uniq_det_all, uniq_trk_all = [], []
    uniq_det_active, uniq_trk_active = [], []
    delta_ai_total = 0
    for i in range(1, len(rows)):
        if rows[i]["mode"] == "lab_active" and rows[i - 1]["mode"] == "lab_active":
            c_prev = _ival(rows[i - 1]["ai_inference_count"])
            c_curr = _ival(rows[i]["ai_inference_count"])
            if c_curr > c_prev:
                delta_ai_total += (c_curr - c_prev)
                d_ms = float(rows[i]["detection_ms"])
                t_ms = float(rows[i]["tracking_ms"])
                uniq_det_all.append(d_ms)
                uniq_trk_all.append(t_ms)
                if _ival(rows[i]["face_count"]) >= 1:
                    uniq_det_active.append(d_ms)
                    uniq_trk_active.append(t_ms)

    # Lab active duration (sum of consecutive lab_active intervals)
    lab_dur = sum(
        (ts[i] - ts[i - 1])
        for i in range(1, len(rows))
        if rows[i]["mode"] == "lab_active" and rows[i - 1]["mode"] == "lab_active"
    )
    ai_fps = delta_ai_total / lab_dur if lab_dur > 0 else 0.0
    preview_fps = (len(rows) - 1) / dur_total if dur_total > 0 else 0.0

    # Parse 4-Hz anonymous observation JSONL
    obs_records = [json.loads(line) for line in obs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    sessions_ordered = []
    mode_transitions = []
    track_timeline = []
    prev_mode = None
    prev_state_sig = None
    max_track_count = 0
    dup_obs_count = 0
    errors_non_null = [o["error"] for o in obs_records if o.get("error")]

    for o in obs_records:
        m = o.get("mode")
        if m != prev_mode:
            mode_transitions.append({"t_rel_s": o["t_rel_s"], "mode": m, "state": o["state"]})
            prev_mode = m
        s = o.get("session")
        if s and (not sessions_ordered or sessions_ordered[-1] != s):
            sessions_ordered.append(s)
        tc = o.get("track_count")
        fc = o.get("face_count")
        if isinstance(tc, int):
            if tc > max_track_count:
                max_track_count = tc
            if tc > 1 and (fc is None or fc <= 1):
                dup_obs_count += 1
        sig = (o.get("mode"), s, tuple(o.get("track_ids") or []))
        if sig != prev_state_sig:
            track_timeline.append(
                {
                    "t_rel_s": o["t_rel_s"],
                    "mode": o.get("mode"),
                    "session": (s[:8] if s else None),
                    "face_count": fc,
                    "track_ids": o.get("track_ids") or [],
                }
            )
            prev_state_sig = sig

    # Summarize unique track IDs per session
    tracks_per_session: dict[str, list[str]] = {}
    for o in obs_records:
        s = o.get("session")
        if not s:
            continue
        lst = tracks_per_session.setdefault(s[:8], [])
        for tid in o.get("track_ids") or []:
            if tid not in lst:
                lst.append(tid)

    # Monitoring zero-check
    mon_zero_ok = all(
        float(x["detection_ms"]) == 0.0 and float(x["tracking_ms"]) == 0.0 and x["face_count"] == ""
        for x in mon_rows
    ) if mon_rows else None

    return {
        "csv": {
            "file": csv_path.name,
            "sha256": _sha256(csv_path),
            "columns": len(cols),
            "total_rows": len(rows),
            "total_duration_s": round(dur_total, 3),
            "lab_active_duration_s": round(lab_dur, 3),
            "non_finite": non_finite,
            "max_sum_err": round(max_sum_err, 6),
            "modes": modes,
            "fallbacks": fallbacks,
            "face_counts": face_counts,
            "preview_fps": round(preview_fps, 4),
            "gaps_gt_300_count": len(gaps_gt_300),
            "gaps_gt_300_ms": gaps_gt_300,
            "delta_ai_counter": delta_ai_total,
            "ai_fps": round(ai_fps, 4),
            "det_all_mean_ms": round(float(np.mean(uniq_det_all)), 3) if uniq_det_all else 0.0,
            "det_all_p95_ms": round(float(np.percentile(uniq_det_all, 95)), 3) if uniq_det_all else 0.0,
            "trk_all_mean_ms": round(float(np.mean(uniq_trk_all)), 4) if uniq_trk_all else 0.0,
            "trk_all_p95_ms": round(float(np.percentile(uniq_trk_all, 95)), 4) if uniq_trk_all else 0.0,
            "active_face_samples": len(uniq_trk_active),
            "det_active_mean_ms": round(float(np.mean(uniq_det_active)), 3) if uniq_det_active else 0.0,
            "det_active_p95_ms": round(float(np.percentile(uniq_det_active, 95)), 3) if uniq_det_active else 0.0,
            "trk_active_mean_ms": round(float(np.mean(uniq_trk_active)), 4) if uniq_trk_active else 0.0,
            "trk_active_p95_ms": round(float(np.percentile(uniq_trk_active, 95)), 4) if uniq_trk_active else 0.0,
            "trk_active_max_ms": round(float(np.max(uniq_trk_active)), 4) if uniq_trk_active else 0.0,
            "cpu_mean_pct": round(float(np.mean([float(x["process_cpu_percent"]) for x in lab_rows])), 2) if lab_rows else 0.0,
            "ram_mean_mb": round(float(np.mean([float(x["rss_mb"]) for x in lab_rows])), 2) if lab_rows else 0.0,
            "monitoring_rows": len(mon_rows),
            "monitoring_zero_ai_and_tracking": mon_zero_ok,
        },
        "observations": {
            "file": obs_path.name,
            "sha256": _sha256(obs_path),
            "total_obs_rows": len(obs_records),
            "unique_sessions_count": len(set(sessions_ordered)),
            "sessions_short": [s[:8] for s in sessions_ordered],
            "tracks_per_session": tracks_per_session,
            "max_track_count": max_track_count,
            "duplicate_obs_when_single_face": dup_obs_count,
            "mode_transitions": mode_transitions,
            "errors_count": len(errors_non_null),
            "final_state": obs_records[-1].get("state") if obs_records else None,
            "track_timeline": track_timeline,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("obs_path")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    res = analyze_stage4c(Path(args.csv_path), Path(args.obs_path))
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
