"""Lossless Local Telemetry Recorder for Stage 4A Soak Tests (15–30 minutes).

Audited limitation: cv_lab.engine.Engine stores metrics in deque(maxlen=1800), which holds
~113 s at 15.9 FPS (~90 s at 20 FPS). For a 15-minute (900 s) soak test (~14,400 rows),
downloading /api/benchmark.csv once at the end would lose ~87% of telemetry.

This recorder polls GET http://127.0.0.1:8765/api/benchmark.csv?schema=v2 every 30 s
(3x faster than the 90–113 s ring-buffer wrap window), deduplicates strictly by ISO-8601
timestamp, verifies zero ring-buffer wrap gaps between polls, and appends every unique
26-column CSV v2 row to disk with flush(). Never touches camera controls, never stores
frames/photos/video/face descriptors/identity, and adds zero disk I/O to the server thread.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.engine import V1_METRIC_FIELDS, V2_EXTRA_FIELDS

EXPECTED_V2_COLUMNS = list(V1_METRIC_FIELDS + V2_EXTRA_FIELDS)


def stitch_csv_v2_chunk(
    csv_text: str,
    last_timestamp: str | None,
) -> tuple[list[str], list[dict[str, str]], bool]:
    """Parse a CSV v2 snapshot and return only rows strictly newer than last_timestamp.

    Returns (fieldnames, new_rows, possible_buffer_wrap).
    possible_buffer_wrap is True if last_timestamp was set, the snapshot is full (1800 rows),
    and last_timestamp is no longer present in the snapshot (indicating a wrap occurred).
    """
    reader = csv.DictReader(io.StringIO(csv_text))
    fieldnames = list(reader.fieldnames or [])
    if fieldnames != EXPECTED_V2_COLUMNS:
        raise ValueError(f"Unexpected CSV v2 columns: got {len(fieldnames)}, expected {len(EXPECTED_V2_COLUMNS)}")
    rows = list(reader)
    if not rows:
        return fieldnames, [], False

    if last_timestamp is None:
        return fieldnames, rows, False

    seen_anchor = any(r["timestamp"] == last_timestamp for r in rows)
    possible_wrap = (not seen_anchor) and (len(rows) >= 1800) and (rows[0]["timestamp"] > last_timestamp)
    new_rows = [r for r in rows if r["timestamp"] > last_timestamp]
    return fieldnames, new_rows, possible_wrap


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def record_soak(
    scenario: str,
    duration_seconds: float,
    poll_interval_seconds: float = 30.0,
    base_url: str = "http://127.0.0.1:8765",
    out_dir: Path | None = None,
    wait_running: bool = False,
) -> dict:
    if poll_interval_seconds <= 0 or poll_interval_seconds > 60:
        raise ValueError("poll_interval_seconds must be in (0, 60] to prevent ring-buffer wrap")
    out_dir = out_dir or (ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage4a")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"soak_{scenario}_{stamp}.csv"
    status_path = out_dir / f"soak_{scenario}_{stamp}_status.jsonl"

    if wait_running:
        print(
            f"RECORDER_READY scenario={scenario} target_duration={duration_seconds:.0f}s "
            f"poll={poll_interval_seconds:.0f}s csv={csv_path.name} — menunggu kamera dinyalakan secara manual...",
            flush=True,
        )
        while True:
            st_code, st_body = _http_get(f"{base_url}/api/status")
            if st_code == 200:
                st_obj = json.loads(st_body)
                if st_obj.get("state") == "running":
                    print(
                        f"CAMERA_DETECTED_RUNNING mode={st_obj.get('mode')} — memulai timer soak {duration_seconds:.0f}s!",
                        flush=True,
                    )
                    break
            time.sleep(2.0)

    last_ts: str | None = None
    total_rows = 0
    wrap_warnings = 0
    polls = 0
    t_start = time.monotonic()
    t_end = t_start + duration_seconds

    with csv_path.open("w", newline="", encoding="utf-8") as csv_fh, status_path.open(
        "w", encoding="utf-8"
    ) as st_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=EXPECTED_V2_COLUMNS)
        writer.writeheader()
        csv_fh.flush()

        while True:
            polls += 1
            now_iso = datetime.now(timezone.utc).isoformat()
            st_code, st_body = _http_get(f"{base_url}/api/status")
            status_obj = json.loads(st_body) if st_code == 200 else {"http_status": st_code}
            st_fh.write(json.dumps({"recorded_at": now_iso, "poll": polls, "status": status_obj}) + "\n")
            st_fh.flush()

            csv_code, csv_body = _http_get(f"{base_url}/api/benchmark.csv?schema=v2")
            added = 0
            wrapped = False
            if csv_code == 200:
                _, new_rows, wrapped = stitch_csv_v2_chunk(csv_body, last_ts)
                if new_rows:
                    writer.writerows(new_rows)
                    csv_fh.flush()
                    os.fsync(csv_fh.fileno())
                    last_ts = new_rows[-1]["timestamp"]
                    added = len(new_rows)
                    total_rows += added
                if wrapped:
                    wrap_warnings += 1

            elapsed = time.monotonic() - t_start
            state = status_obj.get("state", "unknown") if isinstance(status_obj, dict) else "unknown"
            mode = status_obj.get("mode", "unknown") if isinstance(status_obj, dict) else "unknown"
            print(
                f"[poll={polls} t={elapsed:6.1f}s/{duration_seconds:.0f}s] "
                f"state={state} mode={mode} +{added} rows (total={total_rows}, wraps={wrap_warnings})",
                flush=True,
            )

            remaining = t_end - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_interval_seconds, remaining))

    return {
        "scenario": scenario,
        "csv_path": str(csv_path),
        "status_path": str(status_path),
        "total_rows": total_rows,
        "polls": polls,
        "wrap_warnings": wrap_warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lossless Stage 4A soak telemetry recorder (CSV v2).")
    parser.add_argument("--scenario", required=True, help="Scenario label, e.g. monitoring_15m, cpu_15m, gpu_15m")
    parser.add_argument("--duration", type=float, default=920.0, help="Recording duration in seconds (default 920s = 15m20s)")
    parser.add_argument("--interval", type=float, default=30.0, help="Poll interval in seconds (default 30s; must be <= 60s)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8765", help="Local lab server URL")
    parser.add_argument("--wait-running", action="store_true", help="Wait until /api/status state=='running' before starting timer")
    args = parser.parse_args()
    summary = record_soak(args.scenario, args.duration, args.interval, args.base_url, wait_running=args.wait_running)
    print(json.dumps(summary, indent=2))
    return 0 if summary["wrap_warnings"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
