"""Stage 4C Telemetry + Anonymous Track Observation Recorder (CPU / GPU).

Records ONLY numeric telemetry (CSV v2, 26 columns) and anonymous ephemeral track metadata
(session ID, face_count, track_count, ephemeral track_ids, mode, backend, fallback, error)
by polling local GET /api/status (4 Hz) and GET /api/benchmark.csv?schema=v2 (every 15 s).

NEVER stores images, video, frames, face descriptors, or personal identities.
NEVER activates the camera automatically.
Stops automatically when the user stops the camera (state returns to 'stopped') or when
max_duration is reached.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.record_soak_telemetry import EXPECTED_V2_COLUMNS, _http_get, stitch_csv_v2_chunk


def record_stage4c(
    scenario: str,
    max_duration_s: float = 240.0,
    obs_interval_s: float = 0.25,
    csv_interval_s: float = 15.0,
    base_url: str = "http://127.0.0.1:8765",
    out_dir: Path | None = None,
) -> dict:
    out_dir = out_dir or (ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage4c")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"stage4c_{scenario}_{stamp}.csv"
    obs_path = out_dir / f"stage4c_{scenario}_{stamp}_obs.jsonl"

    print(
        f"RECORDER_READY scenario={scenario} max_duration={max_duration_s:.0f}s "
        f"obs_hz={1.0/obs_interval_s:.1f} csv={csv_path.name} obs={obs_path.name} "
        f"— menunggu kamera dinyalakan secara manual...",
        flush=True,
    )

    while True:
        code, body = _http_get(f"{base_url}/api/status")
        if code == 200:
            st = json.loads(body)
            if st.get("state") == "running":
                print(
                    f"CAMERA_DETECTED_RUNNING mode={st.get('mode')} "
                    f"backend={(st.get('detector_details') or {}).get('actual_backend')} — mulai merekam T1-T6!",
                    flush=True,
                )
                break
        time.sleep(1.0)

    t0 = time.monotonic()
    last_csv_poll = 0.0
    last_ts: str | None = None
    total_csv_rows = 0
    total_obs_rows = 0
    wrap_warnings = 0

    with csv_path.open("w", newline="", encoding="utf-8") as csv_fh, obs_path.open(
        "w", encoding="utf-8"
    ) as obs_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=EXPECTED_V2_COLUMNS)
        writer.writeheader()
        csv_fh.flush()

        def pull_csv():
            nonlocal last_ts, total_csv_rows, wrap_warnings
            c_code, c_body = _http_get(f"{base_url}/api/benchmark.csv?schema=v2")
            if c_code == 200:
                _, new_rows, wrapped = stitch_csv_v2_chunk(c_body, last_ts)
                if new_rows:
                    writer.writerows(new_rows)
                    csv_fh.flush()
                    os.fsync(csv_fh.fileno())
                    last_ts = new_rows[-1]["timestamp"]
                    total_csv_rows += len(new_rows)
                if wrapped:
                    wrap_warnings += 1

        while True:
            now = time.monotonic()
            elapsed = now - t0
            s_code, s_body = _http_get(f"{base_url}/api/status")
            state = "unknown"
            if s_code == 200:
                st = json.loads(s_body)
                state = st.get("state", "unknown")
                obs = st.get("observation") or {}
                det = st.get("detector_details") or {}
                latest = st.get("latest") or {}
                tracks = obs.get("tracks") or []
                rec = {
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "t_rel_s": round(elapsed, 3),
                    "state": state,
                    "mode": st.get("mode"),
                    "actual_backend": det.get("actual_backend"),
                    "fallback_active": det.get("fallback_active"),
                    "error": st.get("error"),
                    "session": obs.get("session"),
                    "face_count": len(obs.get("faces") or []) if obs else None,
                    "track_count": len(tracks) if obs else None,
                    "track_ids": [str(t.get("track_id")) for t in tracks] if obs else [],
                    "detection_ms": latest.get("detection_ms"),
                    "tracking_ms": latest.get("tracking_ms"),
                    "ai_processed_frames": st.get("ai_processed_frames"),
                    "session_throughput_fps": st.get("session_throughput_fps"),
                    "ai_throughput_fps": st.get("ai_throughput_fps"),
                }
                obs_fh.write(json.dumps(rec) + "\n")
                obs_fh.flush()
                total_obs_rows += 1

            if now - last_csv_poll >= csv_interval_s or state == "stopped":
                pull_csv()
                last_csv_poll = now
                print(
                    f"[t={elapsed:5.1f}s] state={state} csv_rows={total_csv_rows} obs_rows={total_obs_rows} wraps={wrap_warnings}",
                    flush=True,
                )

            if state == "stopped":
                print("CAMERA_STOPPED_DETECTED — perekaman selesai bersih!", flush=True)
                break
            if elapsed >= max_duration_s:
                pull_csv()
                print("MAX_DURATION_REACHED — perekaman selesai!", flush=True)
                break
            time.sleep(obs_interval_s)

    return {
        "scenario": scenario,
        "csv_path": str(csv_path),
        "obs_path": str(obs_path),
        "total_csv_rows": total_csv_rows,
        "total_obs_rows": total_obs_rows,
        "wrap_warnings": wrap_warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4C telemetry + anonymous track observation recorder.")
    parser.add_argument("--scenario", required=True, help="e.g. cpu_4c or gpu_4c")
    parser.add_argument("--max-duration", type=float, default=240.0, help="Max recording duration in seconds (default 240s)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--out-dir", default=None, help="Optional output directory")
    args = parser.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else None
    res = record_stage4c(args.scenario, max_duration_s=args.max_duration, base_url=args.base_url, out_dir=out_dir)
    print(json.dumps(res, indent=2))
    return 0 if res["wrap_warnings"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
