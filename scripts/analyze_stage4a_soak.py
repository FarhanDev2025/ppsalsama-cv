"""Independent Analyzer for Stage 4A Soak Test Telemetry (15–30 minute CSV v2).

Computes all mandatory Stage 4A metrics on a uniform window after 10 s warmup:
- Preview backend FPS, interval P95/max, count & duration list of gaps > 300 ms
- AI throughput from delta(ai_inference_count) vs unique observed latency samples
- Detection & tracking latency mean and P95 (unique per inference)
- Process CPU mean/P95, RAM mean/P95, start-to-end RAM delta (first 60s vs last 60s),
  and linear RAM drift slope (MiB/min)
- Fallback active count, schema & finiteness checks, face_count distribution
"""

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


def analyze_soak_csv(path: Path, warmup_s: float = 10.0, window_s: float | None = 900.0) -> dict:
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        cols = list(r.fieldnames or [])
        rows = list(r)
    if len(rows) < 2:
        raise ValueError(f"CSV has fewer than 2 rows: {path}")

    ts = [_parse_ts(x["timestamp"]) for x in rows]
    strictly_inc = all(ts[i] > ts[i - 1] for i in range(1, len(rows)))
    dur_total = ts[-1] - ts[0]

    non_finite = 0
    max_sum_err = 0.0
    modes: dict[str, int] = {}
    backends: set[str] = set()
    fallbacks: dict[str, int] = {}
    face_counts: dict[str, int] = {}
    resolutions: set[str] = set()
    for x in rows:
        for k in ("read_ms", "detection_ms", "tracking_ms", "processing_ms", "loop_ms", "process_cpu_percent", "rss_mb"):
            v = float(x[k])
            if not math.isfinite(v):
                non_finite += 1
        err = abs((float(x["read_ms"]) + float(x["processing_ms"])) - float(x["loop_ms"]))
        if err > max_sum_err:
            max_sum_err = err
        modes[x["mode"]] = modes.get(x["mode"], 0) + 1
        backends.add(x.get("actual_backend", ""))
        fb = x.get("fallback_active", "")
        fallbacks[fb] = fallbacks.get(fb, 0) + 1
        fc = x.get("face_count", "")
        face_counts[fc] = face_counts.get(fc, 0) + 1
        resolutions.add(f"{x['frame_width']}x{x['frame_height']}")

    t0 = ts[0]
    w_start = t0 + warmup_s
    w_end = (w_start + window_s) if window_s is not None else ts[-1]
    w_rows = [x for x, t in zip(rows, ts) if w_start <= t <= w_end]
    w_ts = [_parse_ts(x["timestamp"]) for x in w_rows]
    w_dur = w_ts[-1] - w_ts[0] if len(w_ts) >= 2 else 0.0
    w_dt_ms = [(w_ts[i] - w_ts[i - 1]) * 1000.0 for i in range(1, len(w_ts))]
    gaps_gt_300 = [round(d, 3) for d in w_dt_ms if d > 300.0]

    c_start = _ival(w_rows[0]["ai_inference_count"])
    c_end = _ival(w_rows[-1]["ai_inference_count"])
    delta_ai = c_end - c_start
    ai_fps = delta_ai / w_dur if w_dur > 0 else 0.0
    preview_fps = (len(w_rows) - 1) / w_dur if w_dur > 0 else 0.0

    uniq_det, uniq_trk = [], []
    for i in range(1, len(w_rows)):
        if _ival(w_rows[i]["ai_inference_count"]) > _ival(w_rows[i - 1]["ai_inference_count"]):
            uniq_det.append(float(w_rows[i]["detection_ms"]))
            uniq_trk.append(float(w_rows[i]["tracking_ms"]))

    cpu_arr = np.array([float(x["process_cpu_percent"]) for x in w_rows], dtype=np.float64)
    ram_arr = np.array([float(x["rss_mb"]) for x in w_rows], dtype=np.float64)
    rel_min = np.array([(t - w_ts[0]) / 60.0 for t in w_ts], dtype=np.float64)

    # First 60s vs Last 60s RAM comparison + linear regression slope (MiB/min)
    first_60 = ram_arr[rel_min <= 1.0]
    last_60 = ram_arr[rel_min >= max(0.0, rel_min[-1] - 1.0)]
    ram_start_mean = float(first_60.mean()) if first_60.size else float(ram_arr[0])
    ram_end_mean = float(last_60.mean()) if last_60.size else float(ram_arr[-1])
    ram_delta_mb = ram_end_mean - ram_start_mean
    ram_slope_mb_per_min = float(np.polyfit(rel_min, ram_arr, 1)[0]) if rel_min[-1] > 0 else 0.0

    return {
        "file": path.name,
        "sha256": _sha256(path),
        "columns": len(cols),
        "total_rows": len(rows),
        "total_duration_s": round(dur_total, 4),
        "strictly_increasing": strictly_inc,
        "non_finite": non_finite,
        "max_sum_err": round(max_sum_err, 6),
        "resolutions": sorted(resolutions),
        "modes": modes,
        "backends": sorted(backends),
        "fallbacks": fallbacks,
        "face_counts": face_counts,
        "window_rows": len(w_rows),
        "window_duration_s": round(w_dur, 4),
        "preview_fps": round(preview_fps, 4),
        "dt_p95_ms": round(float(np.percentile(w_dt_ms, 95)), 3) if w_dt_ms else 0.0,
        "dt_max_ms": round(max(w_dt_ms), 3) if w_dt_ms else 0.0,
        "gaps_gt_300_count": len(gaps_gt_300),
        "gaps_gt_300_durations_ms": gaps_gt_300,
        "delta_ai_counter": delta_ai,
        "observed_uniq_samples": len(uniq_det),
        "ai_fps": round(ai_fps, 4),
        "det_uniq_mean_ms": round(float(np.mean(uniq_det)), 4) if uniq_det else 0.0,
        "det_uniq_p95_ms": round(float(np.percentile(uniq_det, 95)), 4) if uniq_det else 0.0,
        "trk_uniq_mean_ms": round(float(np.mean(uniq_trk)), 4) if uniq_trk else 0.0,
        "trk_uniq_p95_ms": round(float(np.percentile(uniq_trk, 95)), 4) if uniq_trk else 0.0,
        "cpu_mean_pct": round(float(cpu_arr.mean()), 4),
        "cpu_p95_pct": round(float(np.percentile(cpu_arr, 95)), 4),
        "ram_mean_mb": round(float(ram_arr.mean()), 4),
        "ram_p95_mb": round(float(np.percentile(ram_arr, 95)), 4),
        "ram_first_60s_mean_mb": round(ram_start_mean, 4),
        "ram_last_60s_mean_mb": round(ram_end_mean, 4),
        "ram_delta_start_to_end_mb": round(ram_delta_mb, 4),
        "ram_slope_mb_per_min": round(ram_slope_mb_per_min, 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Stage 4A soak CSV v2 files.")
    parser.add_argument("files", nargs="+", help="CSV v2 file paths to analyze")
    parser.add_argument("--warmup", type=float, default=10.0)
    parser.add_argument("--window", type=float, default=900.0)
    args = parser.parse_args()
    out = [analyze_soak_csv(Path(p), warmup_s=args.warmup, window_s=args.window) for p in args.files]
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
