"""Automated Stage 4B Resilience & Fault Recovery Tests (R1–R6)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_stage4b_resilience import (
    run_r1_start_stop_10_cycles,
    run_r2_mode_switch_10_cycles,
    run_r3_backend_switch_cycles,
    run_r4_camera_fault_injection,
    run_r5_detector_and_tracker_faults,
    run_r6_lifespan_shutdown,
)


def test_stage4b_r1_start_stop_10_cycles():
    res = run_r1_start_stop_10_cycles()
    assert res["pass"] is True
    assert res["unique_sessions"] == 10
    assert res["orphan_threads"] == 0
    assert res["all_captures_released"] is True


def test_stage4b_r2_mode_switch_10_cycles():
    res = run_r2_mode_switch_10_cycles()
    assert res["pass"] is True
    assert res["unique_lab_active_sessions"] == 10
    assert res["monitoring_violations"] == 0
    assert res["stale_session_leaks"] == 0


def test_stage4b_r3_backend_switch_and_running_guard():
    res = run_r3_backend_switch_cycles()
    assert res["pass"] is True
    assert res["running_switch_rejected_409"] is True


def test_stage4b_r4_camera_fault_injection_and_recovery():
    res = run_r4_camera_fault_injection()
    assert res["pass"] is True
    assert res["open_fail_handled"] and res["open_fail_recovered"]
    assert res["mid_stream_drop_handled"] and res["mid_stream_drop_recovered"]
    assert res["stop_pending_409_and_recovered"]


def test_stage4b_r5_detector_and_tracker_faults():
    res = run_r5_detector_and_tracker_faults()
    assert res["pass"] is True
    assert res["gpu_runtime_error_fallback_to_cpu"] is True
    assert res["tracker_runtime_error_releases_and_resets"] is True


def test_stage4b_r6_lifespan_clean_shutdown():
    res = run_r6_lifespan_shutdown()
    assert res["pass"] is True
    assert res["detector_closed_and_cleared"] is True
    assert res["tracker_cleared"] is True
    assert res["capture_released"] is True
    assert res["threads_stopped"] is True
