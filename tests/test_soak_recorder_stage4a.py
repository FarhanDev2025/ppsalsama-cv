"""Automated tests for Stage 4A lossless soak telemetry stitching (>1,800 rows) & analyzer."""

import csv
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.record_soak_telemetry import EXPECTED_V2_COLUMNS, stitch_csv_v2_chunk
from scripts.analyze_stage4a_soak import analyze_soak_csv


def _make_csv_v2_chunk(start_idx: int, count: int, t0: datetime, ram_base: float = 200.0) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=EXPECTED_V2_COLUMNS)
    writer.writeheader()
    for i in range(start_idx, start_idx + count):
        ts = (t0 + timedelta(milliseconds=62.5 * i)).isoformat()
        writer.writerow(
            {
                "timestamp": ts,
                "mode": "lab_active",
                "read_ms": "5.0",
                "detection_ms": "185.0",
                "tracking_ms": "0.12",
                "processing_ms": "7.0",
                "loop_ms": "12.0",
                "rss_mb": f"{ram_base + 0.001 * i:.3f}",
                "process_cpu_percent": "250.0",
                "frame_width": "1920",
                "frame_height": "1080",
                "face_count": "0",
                "detector_name": "yolov8n-face-lindevs",
                "detector_provider": "CPUExecutionProvider",
                "detector_input_size": "640",
                "detector_threads": "2",
                "detector_confidence_threshold": "0.4",
                "detector_nms_iou_threshold": "0.45",
                "requested_backend": "onnxruntime_cpu",
                "actual_backend": "onnxruntime_cpu",
                "execution_device": "CPU",
                "actual_precision": "FP32",
                "fallback_active": "False",
                "fallback_reason": "",
                "ai_inference_count": str(i // 3),
                "runtime_compile_ms": "120.0",
            }
        )
    return buf.getvalue()


def test_soak_recorder_stitches_over_1800_rows_losslessly_and_analyzes(tmp_path):
    t0 = datetime(2026, 12, 8, 14, 0, 0, tzinfo=timezone.utc)
    # Simulate 3 overlapping 1,800-row ring-buffer snapshots covering 3,000 total rows
    chunks = [
        _make_csv_v2_chunk(0, 1200, t0),
        _make_csv_v2_chunk(400, 1800, t0),   # rows 400..2199 (overlaps 400..1199)
        _make_csv_v2_chunk(1200, 1800, t0),  # rows 1200..2999 (overlaps 1200..2199)
    ]
    stitched = []
    last_ts = None
    for chunk in chunks:
        cols, new_rows, wrapped = stitch_csv_v2_chunk(chunk, last_ts)
        assert cols == EXPECTED_V2_COLUMNS
        assert wrapped is False
        stitched.extend(new_rows)
        last_ts = new_rows[-1]["timestamp"]

    assert len(stitched) == 3000
    # Verify strictly increasing timestamps and zero duplicates
    ts_list = [r["timestamp"] for r in stitched]
    assert len(set(ts_list)) == 3000
    assert ts_list == sorted(ts_list)
    # Verify no biometric or image fields exist in CSV v2 schema
    forbidden = {"image", "frame", "embedding", "descriptor", "person_id", "name", "identity"}
    assert forbidden.isdisjoint(set(EXPECTED_V2_COLUMNS))

    # Write stitched CSV and verify independent analyzer
    out_csv = tmp_path / "stitched_3000.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EXPECTED_V2_COLUMNS)
        w.writeheader()
        w.writerows(stitched)

    report = analyze_soak_csv(out_csv, warmup_s=10.0, window_s=180.0)
    assert report["total_rows"] == 3000
    assert report["strictly_increasing"] is True
    assert report["non_finite"] == 0
    assert report["max_sum_err"] == 0.0
    assert report["gaps_gt_300_count"] == 0
    assert 15.8 <= report["preview_fps"] <= 16.2
    assert report["ai_fps"] > 5.0


def test_soak_recorder_flags_possible_ring_buffer_wrap():
    t0 = datetime(2026, 12, 8, 14, 0, 0, tzinfo=timezone.utc)
    c1 = _make_csv_v2_chunk(0, 500, t0)
    _, r1, w1 = stitch_csv_v2_chunk(c1, None)
    assert w1 is False
    # Jump far ahead so anchor is evicted from 1800-row ring buffer
    c2 = _make_csv_v2_chunk(600, 1800, t0)
    _, _, w2 = stitch_csv_v2_chunk(c2, r1[-1]["timestamp"])
    assert w2 is True
