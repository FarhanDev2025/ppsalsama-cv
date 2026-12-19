"""D061 Telemetry & Quality/Track Observation Recorder (Isolated from Monitoring History).

Waits passively until state == 'running' and mode == 'lab_active' (NEVER starts camera),
waits a configurable stabilization warmup (default 5.0 s), resets the CSV cutoff to the
post-warmup timestamp so neither prior 'monitoring' nor warmup rows mix in, and then
records the measured window (default 30.0 s) at 4 Hz status + 10 s CSV v2 stitching.

Saves:
  - d061_<scenario>_<ts>.csv        (26-column CSV v2 rows, strictly post-warmup lab_active)
  - d061_<scenario>_<ts>_obs.jsonl  (4 Hz quality + track observations)
  - d061_<scenario>_<ts>_meta.json  (session metadata & SHA-256 of artifacts)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.record_soak_telemetry import EXPECTED_V2_COLUMNS, _http_get, stitch_csv_v2_chunk  # noqa: E402


def _current_csv_tail_ts(base_url: str) -> str | None:
    code, body = _http_get(f"{base_url}/api/benchmark.csv?schema=v2")
    if code != 200 or not body.strip():
        return None
    rows = list(csv.DictReader(body.splitlines()))
    return rows[-1]["timestamp"] if rows else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def record_d061_scenario(
    scenario: str,
    warmup_s: float = 5.0,
    duration_s: float = 30.0,
    obs_interval_s: float = 0.25,
    csv_interval_s: float = 10.0,
    base_url: str = "http://127.0.0.1:8765",
    out_dir: Path | None = None,
) -> dict:
    out_dir = out_dir or (ROOT / "PROJECT_BRAIN" / "benchmarks" / "d061")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"d061_{scenario}_{stamp}.csv"
    obs_path = out_dir / f"d061_{scenario}_{stamp}_obs.jsonl"
    meta_path = out_dir / f"d061_{scenario}_{stamp}_meta.json"

    initial_cutoff_ts = _current_csv_tail_ts(base_url)
    print(
        f"RECORDER_READY scenario={scenario} warmup={warmup_s:.1f}s duration={duration_s:.1f}s "
        f"initial_cutoff_ts={initial_cutoff_ts or 'NONE'} "
        f"— menunggu state=running & mode=lab_active...",
        flush=True,
    )

    session_id = None
    backend = None
    camera_meta = None
    while True:
        code, body = _http_get(f"{base_url}/api/status")
        if code == 200:
            st = json.loads(body)
            if st.get("state") == "running" and st.get("mode") == "lab_active":
                session_id = (st.get("observation") or {}).get("session")
                backend = (st.get("detector_details") or {}).get("actual_backend")
                camera_meta = st.get("camera")
                print(
                    f"LAB_ACTIVE_DETECTED session={session_id} backend={backend} "
                    f"— stabilisasi {warmup_s:.1f}s dimulai...",
                    flush=True,
                )
                break
        time.sleep(0.5)

    # Stabilization period (verify camera stays running & lab_active)
    w0 = time.monotonic()
    aborted_early = False
    while (time.monotonic() - w0) < warmup_s:
        time.sleep(0.5)
        s_code, s_body = _http_get(f"{base_url}/api/status")
        if s_code == 200:
            st = json.loads(s_body)
            if st.get("state") != "running" or st.get("mode") != "lab_active":
                aborted_early = True
                print(f"ABORTED_IN_WARMUP state={st.get('state')} mode={st.get('mode')}", flush=True)
                break

    post_warmup_cutoff_ts = _current_csv_tail_ts(base_url)
    last_ts = post_warmup_cutoff_ts
    print(
        f"MEASUREMENT_STARTED cutoff_ts={post_warmup_cutoff_ts or 'NONE'} duration={duration_s:.1f}s",
        flush=True,
    )

    t0 = time.monotonic()
    last_csv_poll = 0.0
    total_csv_rows = 0
    total_obs_rows = 0
    wrap_warnings = 0

    with csv_path.open("w", newline="", encoding="utf-8") as csv_fh, obs_path.open("w", encoding="utf-8") as obs_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=EXPECTED_V2_COLUMNS)
        writer.writeheader()
        csv_fh.flush()

        def pull_csv():
            nonlocal last_ts, total_csv_rows, wrap_warnings
            c_code, c_body = _http_get(f"{base_url}/api/benchmark.csv?schema=v2")
            if c_code == 200:
                _, new_rows, wrapped = stitch_csv_v2_chunk(c_body, last_ts)
                lab_rows = [r for r in new_rows if r.get("mode") == "lab_active"]
                if lab_rows:
                    writer.writerows(lab_rows)
                    csv_fh.flush()
                    os.fsync(csv_fh.fileno())
                    total_csv_rows += len(lab_rows)
                if new_rows:
                    last_ts = new_rows[-1]["timestamp"]
                if wrapped:
                    wrap_warnings += 1

        if not aborted_early:
            while (time.monotonic() - t0) < duration_s:
                now_m = time.monotonic()
                s_code, s_body = _http_get(f"{base_url}/api/status")
                if s_code == 200:
                    st = json.loads(s_body)
                    if st.get("state") != "running" or st.get("mode") != "lab_active":
                        pull_csv()
                        print(f"STOPPED_OR_MODE_CHANGED state={st.get('state')} mode={st.get('mode')}", flush=True)
                        break
                    obs = st.get("observation") or {}
                    if obs.get("session") and not session_id:
                        session_id = obs.get("session")
                    if st.get("camera") and not camera_meta:
                        camera_meta = st.get("camera")
                    lat = st.get("latest") or {}
                    det = st.get("detector_details") or {}
                    qual = obs.get("quality") or {}
                    tracks = obs.get("tracks") or []
                    rec = {
                        "recorded_at": datetime.now(timezone.utc).isoformat(),
                        "t_rel_s": round(now_m - t0, 3),
                        "state": st.get("state"),
                        "mode": st.get("mode"),
                        "actual_backend": det.get("actual_backend"),
                        "session": obs.get("session"),
                        "face_count": obs.get("face_count"),
                        "track_count": len(tracks),
                        "track_ids": [t.get("track_id") for t in tracks],
                        "quality_thresholds": qual.get("thresholds"),
                        "quality_faces": qual.get("faces") or [],
                        "detection_ms": lat.get("detection_ms"),
                        "tracking_ms": lat.get("tracking_ms"),
                        "processing_ms": lat.get("processing_ms"),
                        "ai_processed_frames": st.get("ai_processed_frames"),
                        "processed_frames": st.get("processed_frames"),
                        "ai_throughput_fps": st.get("ai_throughput_fps"),
                        "session_throughput_fps": st.get("session_throughput_fps"),
                        "rss_mb": lat.get("rss_mb"),
                        "process_cpu_percent": lat.get("process_cpu_percent"),
                    }
                    obs_fh.write(json.dumps(rec) + "\n")
                    obs_fh.flush()
                    total_obs_rows += 1
                if (now_m - last_csv_poll) >= csv_interval_s:
                    pull_csv()
                    last_csv_poll = now_m
                time.sleep(obs_interval_s)

            pull_csv()

    summary = {
        "scenario": scenario,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "warmup_s": warmup_s,
        "duration_s": duration_s,
        "aborted_early": aborted_early,
        "session_id": session_id,
        "actual_backend": backend,
        "camera": camera_meta,
        "initial_cutoff_ts": initial_cutoff_ts,
        "post_warmup_cutoff_ts": post_warmup_cutoff_ts,
        "csv_path": str(csv_path),
        "csv_sha256": _sha256(csv_path),
        "obs_path": str(obs_path),
        "obs_sha256": _sha256(obs_path),
        "csv_rows": total_csv_rows,
        "obs_rows": total_obs_rows,
        "wrap_warnings": wrap_warnings,
    }
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("RECORDER_DONE " + json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    args = ap.parse_args()
    record_d061_scenario(args.scenario, warmup_s=args.warmup, duration_s=args.duration, base_url=args.url)
