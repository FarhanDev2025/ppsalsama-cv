"""Automated Stage 3B end-to-end synthetic pipeline integration tests on real Engine."""

import csv
import io
import time
from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_stage3b_pipeline_synthetic import (
    _run_mode_switch_and_stop_start_checks,
    _run_tracking_scenario,
)


def test_stage3b_engine_pipeline_multi_object_occlusion_and_expiry():
    raw_rows = []
    # 2 active moving objects
    s_two = [
        {
            "a": (120 + i * 10, 180, 240 + i * 10, 300),
            "b": (120 + i * 10, 540, 240 + i * 10, 660),
        }
        for i in range(25)
    ]
    res_two = _run_tracking_scenario("test_two", s_two, raw_rows)
    assert res_two["continuity_ratio"] >= 0.98
    assert res_two["id_switches"] == 0
    assert res_two["duplicate_track_frames"] == 0
    assert res_two["tracking_ms_active_p95"] <= 10.0
    assert res_two["cap_released"] and res_two["threads_stopped"]

    # 5-frame brief occlusion (< max_age=15)
    s_occ = [
        {} if 10 <= i < 15 else {"o": (200 + i * 8, 300, 340 + i * 8, 440)}
        for i in range(25)
    ]
    res_occ = _run_tracking_scenario("test_occ", s_occ, raw_rows)
    assert res_occ["id_switches"] == 0
    assert res_occ["duplicate_track_frames"] == 0

    # 20-frame expiry (> max_age=15)
    s_exp = [
        {} if 8 <= i < 28 else {"e": (300 + i * 5, 300, 440 + i * 5, 440)}
        for i in range(36)
    ]
    res_exp = _run_tracking_scenario("test_exp", s_exp, raw_rows)
    steps = res_exp["_track_ids_by_step"]
    ids_before = {t for idx, tids in steps if 3 <= idx < 8 for t in tids}
    at_gap_end = [len(tids) for idx, tids in steps if idx == 27]
    ids_after = {t for idx, tids in steps if idx >= 31 for t in tids}
    assert at_gap_end == [0]
    assert ids_before and ids_after and ids_before.isdisjoint(ids_after)


def test_stage3b_engine_pipeline_mode_switch_stop_start_and_csv_v2(tmp_path):
    lc = _run_mode_switch_and_stop_start_checks(tmp_path)
    ms = lc["mode_switch"]
    ss = lc["stop_start"]
    c2 = lc["csv_v2"]

    assert ms["monitoring_observation_is_none"] is True
    assert ms["monitoring_zero_detection_ms"] is True
    assert ms["monitoring_zero_tracking_ms"] is True
    assert ms["monitoring_null_face_count"] is True
    assert ms["monitoring_detector_calls_delta"] == 0
    assert ms["session_changed_after_mode_switch"] is True

    assert ss["stopped_and_released_between_runs"] is True
    assert ss["session_changed_after_stop_start"] is True
    assert ss["final_close_released_all"] is True

    assert c2["http_status"] == 200
    assert c2["columns_match_contract"] is True
    assert c2["non_finite_count"] == 0
    assert c2["has_both_modes"] is True
