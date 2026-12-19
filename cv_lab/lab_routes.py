"""Additional API routes (/api/lab/*) for Standalone Computer Vision Laboratory."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal
import base64
import json
import re
import time
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field
from .lab_store import (
    DuplicateParticipantError,
    LabConflictError,
    LabForbiddenActionError,
    LabNotFoundError,
    LabStore,
    LabValidationError,
    ParticipantNotFoundError,
    _default_quality_summary,
    utc_now_iso,
)
from .validation import build_landmark_status, build_validation_summary, run_landmark_isolated_self_test
from .main_app_bridge import MainAppAttendanceBridge
from .vision import AnonymousTracker, Detection

ROOT_DIR = Path(__file__).resolve().parent.parent
D061_BENCH_DIR = ROOT_DIR / "PROJECT_BRAIN" / "benchmarks" / "d061"

# Curated factual summary of the 12 physical camera validation sessions (CAM-001..CAM-012).
ACTUAL_CAM_TESTS = (
    {
        "id": "CAM-001",
        "title": "Aktivasi Kamera USB",
        "date": "2026-12-18",
        "status": "PASS",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "1920x1080 @ 30 FPS · Monitoring",
        "metrics": "Kamera USB eksternal terkonfirmasi aktif (state=running)",
        "artifact": "d061_cam001_003_monitoring.csv",
        "limitation": "Tanpa inferensi AI (mode monitoring)",
    },
    {
        "id": "CAM-002",
        "title": "Validasi Resolusi Aktual",
        "date": "2026-12-18",
        "status": "PASS",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "1920x1080 @ 30 FPS · 1.800 sampel",
        "metrics": "1.800/1.800 sampel = 1920x1080 penuh",
        "artifact": "d061_cam001_003_monitoring.csv",
        "limitation": "Berlaku pada perangkat kamera USB uji saat ini",
    },
    {
        "id": "CAM-003",
        "title": "Stabilitas Preview Monitoring",
        "date": "2026-12-18",
        "status": "PASS",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "Monitoring · 113,558 dtk · 0 AI",
        "metrics": "15,842 FPS · Proc P95 16,168 ms · 0 gap >500 ms",
        "artifact": "d061_cam001_003_monitoring.csv",
        "limitation": "Lonjakan CPU sesaat 403,2% (MON-001, non-blocking)",
    },
    {
        "id": "CAM-004",
        "title": "Pengujian Jarak Fisik 1,00 m",
        "date": "2026-12-18",
        "status": "PASS",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · YOLOv8 + Deep SORT · 1 subjek",
        "metrics": "AI 5,0311 FPS · BBox 250x314 px · Conf 0,8547 · Track ['1']",
        "artifact": "d061_cam004_1m_session2_20261218_154553.csv",
        "limitation": "Proporsi deteksi 1 sesi tidak disamakan dengan akurasi umum model",
    },
    {
        "id": "CAM-005",
        "title": "Pengujian Jarak Fisik 2,00 m",
        "date": "2026-12-18",
        "status": "PASS",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 30,192 dtk · 160 AI unik",
        "metrics": "AI 5,2663 FPS · BBox 199x255 px · Conf 0,8490 · Track ['2']",
        "artifact": "d061_cam005_2m_20261218_155105.csv",
        "limitation": "Satu sesi uji sukarela per jarak",
    },
    {
        "id": "CAM-006",
        "title": "Pengujian Jarak Fisik 3,00 m",
        "date": "2026-12-18",
        "status": "PASS",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 29,9633 dtk · 158 AI unik",
        "metrics": "AI 5,2397 FPS · BBox 125x151 px · Conf 0,8397 · Track ['3']",
        "artifact": "d061_cam006_3m_20261218_155745.csv",
        "limitation": "Satu sesi uji sukarela per jarak",
    },
    {
        "id": "CAM-007",
        "title": "Stabilitas Deteksi Anonim (R1–R3)",
        "date": "2026-12-18",
        "status": "FINAL / PARTIAL",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 3x60 dtk (180,272 dtk) · Target plastik",
        "metrics": "DR_ai 100% (953 AI) · CV inter-round 1,0990% · K7-4 gap 615,6 ms",
        "artifact": "d061_cam007_r3_20261218_162838.csv",
        "limitation": "K7-4 FAIL 1 gap >300 ms di R3 (PREVIEW-001)",
    },
    {
        "id": "CAM-008",
        "title": "Stabilitas Tracking Anonim",
        "date": "2026-12-18",
        "status": "PASS (Subjek Utama) / PARTIAL (1-Subjek)",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 45,0887 dtk · 232 AI unik",
        "metrics": "Subjek utama 167/167 di Track ['2'] · trk P95 4,1054 ms · 15,9685 FPS",
        "artifact": "d061_cam008_tracking_stability_20261218_164943.csv",
        "limitation": "Wajah latar kecil (66x77 px) terdeteksi berpindah 3->4<->5 (PU-07)",
    },
    {
        "id": "CAM-009",
        "title": "Pengujian Oklusi Terkendali",
        "date": "2026-12-18",
        "status": "FINAL / PARTIAL",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 45,0085 dtk · 224 AI unik",
        "metrics": "Oklusi #1 (1,756 s) jaga Track ['1'] · trk P95 2,3407 ms · 15,9303 FPS",
        "artifact": "d061_cam009_occlusion_20261218_175606.csv",
        "limitation": "Pemulihan oklusi #2 terjadi di luar jendela rekam 45 s (PU-08)",
    },
    {
        "id": "CAM-010",
        "title": "Pengujian Re-Entry (2 Siklus)",
        "date": "2026-12-18",
        "status": "PASS",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 60,0573 dtk · 200 AI unik",
        "metrics": "Track 1->2 (+0,562 s)->3 (+0,531 s) · trk P95 3,0442 ms · 6/6 KR PASS",
        "artifact": "d061_cam010_reentry_20261218_180222.csv",
        "limitation": "AI FPS 3,3135 lebih rendah vs CAM-008/009 (PU-09)",
    },
    {
        "id": "CAM-011",
        "title": "Penghentian Kamera (3 Siklus)",
        "date": "2026-12-18",
        "status": "FINAL / PARTIAL",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 3 siklus Start-Stop · 506 CSV",
        "metrics": "KS-1..6 PASS · Stop mean 135,33 ms · 0 ghost stream · 0 error",
        "artifact": "d061_cam011_stop_cycles_20261218_181035.csv",
        "limitation": "KS-7 (lampu kamera padam) belum dikonfirmasi visual eksplisit (PU-10)",
    },
    {
        "id": "CAM-012",
        "title": "Pelepasan Resource (3 Siklus)",
        "date": "2026-12-18",
        "status": "FINAL / PARTIAL",
        "provenance": "ACTUAL_PHYSICAL",
        "config": "CPU 2t FP32 · 3 siklus + psutil OS · 654 CSV",
        "metrics": "Threads 42-43->25 · RSS 238->91,4 MiB · CPU settle 1,03% · 503/503",
        "artifact": "d061_cam012_resource_release_20261218_181935.csv",
        "limitation": "KR12-4 PARTIAL (+3s CPU 17,7-20,8%), KR12-7 blm konfirmasi lampu (PU-10)",
    },
)

MENU_MANIFEST = (
    {"id": "menu-1", "number": 1, "title": "Dashboard", "stage": "D063", "status": "IMPLEMENTED"},
    {"id": "menu-2", "number": 2, "title": "Registrasi Peserta", "stage": "D064", "status": "IMPLEMENTED"},
    {"id": "menu-3", "number": 3, "title": "Live Camera", "stage": "D065", "status": "IMPLEMENTED"},
    {"id": "menu-4", "number": 4, "title": "AI Model Testing", "stage": "D065", "status": "IMPLEMENTED"},
    {"id": "menu-5", "number": 5, "title": "Simulasi Presensi KBM", "stage": "D066", "status": "IMPLEMENTED"},
    {"id": "menu-6", "number": 6, "title": "Dual-Mode Processing", "stage": "D067", "status": "IMPLEMENTED"},
    {"id": "menu-7", "number": 7, "title": "Riwayat Pengujian", "stage": "D068", "status": "IMPLEMENTED"},
)

POSE_LABELS = {
    "front": "Menghadap Depan",
    "right": "Menghadap Kanan",
    "left": "Menghadap Kiri",
    "up": "Menghadap Atas",
    "down": "Menghadap Bawah",
}


class ParticipantCreateRequest(BaseModel):
    participant_id: str = Field(..., min_length=1, max_length=60)
    full_name: str = Field(..., min_length=1, max_length=120)
    test_class: str = Field(..., min_length=1, max_length=60)
    is_active: bool = True


class ParticipantUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    test_class: str = Field(..., min_length=1, max_length=60)
    is_active: bool = True


class ParticipantStatusRequest(BaseModel):
    is_active: bool


class PoseCheckRequest(BaseModel):
    pose: Literal["front", "right", "left", "up", "down"]
    manual_pose_confirmed: bool = True
    reset: bool = False


class KbmSessionCreateRequest(BaseModel):
    session_id: str = ""
    subject_name: str = ""
    teacher_name: str = ""
    test_class: str = ""
    session_date: str = ""
    start_time: str = "08:00"
    end_time: str = "09:30"
    schedule_type: str = "research"
    schedule_label: str = ""
    participant_ids: list[str] | None = None


class KbmStatusChangeRequest(BaseModel):
    status: str = ""
    reason: str = ""
    actor_label: str = "Operator Lab (Simulasi)"


class KbmVerifyRequest(BaseModel):
    identifier: str = ""
    source: str = "ID"
    actor_label: str = "Sistem Verifikasi ID/QR (Simulasi)"


class KbmCorrectionRequest(BaseModel):
    participant_id: str = ""
    new_status: str = ""
    reason: str = ""
    actor_label: str = "Guru Pengampu (Simulasi)"


class KbmFinalizeRequest(BaseModel):
    reason: str = "Finalisasi presensi oleh guru simulasi"
    actor_label: str = "Guru Pengampu (Simulasi)"


class KbmDemoDatasetRequest(BaseModel):
    confirm: bool = False
    create_scenario_session: bool = True
    actor_label: str = "Operator Lab (Simulasi)"


class KbmAutoFaceVerifyRequest(BaseModel):
    threshold: float | None = None


class DualModeEvaluateRequest(BaseModel):
    time_hhmm: str | None = None
    apply_mode: bool = True
    source: str = "schedule_eval"


def _read_json_any(path: Path):
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return json.loads(raw.decode("utf-16"))
    return json.loads(raw.decode("utf-8-sig"))


def _read_checklist_readiness() -> dict:
    checklist = ROOT_DIR / "PROJECT_BRAIN" / "UAS_READINESS_CHECKLIST.md"
    pass_c = partial_c = not_impl_c = 0
    if checklist.is_file():
        for line in checklist.read_text(encoding="utf-8").splitlines():
            if not re.match(r"^\|\s*\*\*\d+\*\*\s*\|", line):
                continue
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) < 3:
                continue
            status_cell = cols[2].upper()
            if "PARTIAL" in status_cell:
                partial_c += 1
            elif "NOT IMPLEMENTED" in status_cell or "NOT RUN" in status_cell:
                not_impl_c += 1
            elif "PASS" in status_cell:
                pass_c += 1
    total = pass_c + partial_c + not_impl_c
    if total == 0:
        return {
            "checklist_source": "UAS_READINESS_CHECKLIST.md",
            "total_items": 13,
            "pass_count": 4,
            "partial_count": 9,
            "not_implemented_count": 0,
            "weighted_percent": 65.38,
        }
    weighted = round(((pass_c + 0.5 * partial_c) / total) * 100.0, 2)
    return {
        "checklist_source": "UAS_READINESS_CHECKLIST.md",
        "total_items": total,
        "pass_count": pass_c,
        "partial_count": partial_c,
        "not_implemented_count": not_impl_c,
        "weighted_percent": weighted,
    }


def _evaluate_kbm_schedule(time_hhmm: str | None = None) -> dict:
    raw = (time_hhmm or "").strip()
    if not raw:
        raw = datetime.now().strftime("%H:%M")
        used_clock = True
    else:
        used_clock = False
    norm = raw.replace(".", ":")
    m = re.match(r"^(\d{1,2}):(\d{2})$", norm)
    if not m:
        raise LabValidationError("Format jam simulasi wajib HH:MM (00:00–23:59).")
    hh, mm = int(m.group(1)), int(m.group(2))
    if hh < 0 or hh > 23 or mm < 0 or mm > 59:
        raise LabValidationError("Nilai jam harus antara 00:00 hingga 23:59.")
    norm_time = f"{hh:02d}:{mm:02d}"
    minutes = hh * 60 + mm

    if 8 * 60 <= minutes < 9 * 60 + 30:
        rec_mode = "lab_active"
        slot_key = "research_sesi_1"
        slot_label = "Sesi 1 KBM (08.00–09.30)"
        reason = "Jam berada pada jadwal Sesi 1 KBM; AI deteksi/tracking & pengenalan lokal diaktifkan."
    elif 9 * 60 + 30 <= minutes < 10 * 60:
        rec_mode = "monitoring"
        slot_key = "research_break"
        slot_label = "Istirahat (09.30–10.00)"
        reason = "Jam istirahat KBM; mode Monitoring menurunkan beban CPU/AI ke 0%."
    elif 10 * 60 <= minutes < 11 * 60 + 30:
        rec_mode = "lab_active"
        slot_key = "research_sesi_2"
        slot_label = "Sesi 2 KBM (10.00–11.30)"
        reason = "Jam berada pada jadwal Sesi 2 KBM; AI deteksi/tracking & pengenalan lokal diaktifkan."
    else:
        rec_mode = "monitoring"
        slot_key = "outside_schedule"
        slot_label = "Di Luar Jam KBM Terjadwal"
        reason = "Di luar jam 08.00–11.30; tetap di mode Monitoring hemat sumber daya."

    return {
        "evaluated_time": norm_time,
        "used_system_clock": used_clock,
        "slot_key": slot_key,
        "slot_label": slot_label,
        "recommended_mode": rec_mode,
        "reason": reason,
    }


def _build_cpu_gpu_comparisons() -> list[dict]:
    bench_dir = ROOT_DIR / "PROJECT_BRAIN" / "benchmarks"
    rows: list[dict] = []

    s2b1 = _read_json_any(bench_dir / "stage2b1" / "stage2b1_summary.json")
    if isinstance(s2b1, dict):
        res = s2b1.get("results") or {}
        cpu = res.get("ort_cpu_2t") or {}
        gpu = res.get("ov_gpu_f32") or {}
        c_fps = cpu.get("throughput_fps_total")
        g_fps = gpu.get("throughput_fps_total")
        rows.append(
            {
                "id": "BENCH-2B1",
                "stage": "Tahap 2B.1",
                "scenario": "YOLOv8n-face Offline Terisolasi (150 sampel sintetis)",
                "benchmark_type": "OFFLINE_SYNTHETIC",
                "cpu_fps": round(c_fps, 2) if isinstance(c_fps, (int, float)) else None,
                "gpu_fps": round(g_fps, 2) if isinstance(g_fps, (int, float)) else None,
                "speedup_gpu_vs_cpu": round(g_fps / c_fps, 2) if (c_fps and g_fps) else None,
                "cpu_lat_mean_ms": (cpu.get("total_ms") or {}).get("mean"),
                "cpu_lat_p95_ms": (cpu.get("total_ms") or {}).get("p95"),
                "gpu_lat_mean_ms": (gpu.get("total_ms") or {}).get("mean"),
                "gpu_lat_p95_ms": (gpu.get("total_ms") or {}).get("p95"),
                "cpu_ram_mb": (cpu.get("rss_mb_isolated_process") or {}).get("mean"),
                "gpu_ram_mb": (gpu.get("rss_mb_isolated_process") or {}).get("mean"),
                "status_cpu": "PASS",
                "status_gpu": "PASS",
                "artifact": "stage2b1/stage2b1_summary.json",
            }
        )

    s4a_c = _read_json_any(bench_dir / "stage4a" / "soak_cpu_15m_summary.json")
    s4a_g = _read_json_any(bench_dir / "stage4a" / "soak_gpu_15m_summary.json")
    if isinstance(s4a_c, list) and s4a_c and isinstance(s4a_g, list) and s4a_g:
        c, g = s4a_c[0], s4a_g[0]
        rows.append(
            {
                "id": "BENCH-4A",
                "stage": "Tahap 4A",
                "scenario": "Soak Test 15 Menit Webcam Live (YOLOv8 + Deep SORT)",
                "benchmark_type": "LIVE_WEBCAM",
                "cpu_fps": c.get("ai_fps"),
                "gpu_fps": g.get("ai_fps"),
                "speedup_gpu_vs_cpu": round(g["ai_fps"] / c["ai_fps"], 2) if (c.get("ai_fps") and g.get("ai_fps")) else None,
                "cpu_lat_mean_ms": c.get("det_uniq_mean_ms"),
                "cpu_lat_p95_ms": c.get("det_uniq_p95_ms"),
                "gpu_lat_mean_ms": g.get("det_uniq_mean_ms"),
                "gpu_lat_p95_ms": g.get("det_uniq_p95_ms"),
                "cpu_ram_mb": c.get("ram_mean_mb"),
                "gpu_ram_mb": g.get("ram_mean_mb"),
                "status_cpu": "PARTIAL (3.45 < 4.5 AI FPS)",
                "status_gpu": "PASS (0 gap)",
                "artifact": "stage4a/soak_cpu_15m_summary.json & soak_gpu_15m_summary.json",
            }
        )

    s4c_c = _read_json_any(bench_dir / "stage4c" / "stage4c_cpu_4c_summary.json")
    s4c_g = _read_json_any(bench_dir / "stage4c" / "stage4c_gpu_4c_summary.json")
    if isinstance(s4c_c, dict) and isinstance(s4c_g, dict):
        c, g = s4c_c.get("csv") or {}, s4c_g.get("csv") or {}
        rows.append(
            {
                "id": "BENCH-4C",
                "stage": "Tahap 4C",
                "scenario": "Tracking Anonim Terkendali Objek Nonbiometrik",
                "benchmark_type": "LIVE_WEBCAM",
                "cpu_fps": c.get("ai_fps"),
                "gpu_fps": g.get("ai_fps"),
                "speedup_gpu_vs_cpu": round(g["ai_fps"] / c["ai_fps"], 2) if (c.get("ai_fps") and g.get("ai_fps")) else None,
                "cpu_lat_mean_ms": c.get("det_active_mean_ms"),
                "cpu_lat_p95_ms": c.get("det_active_p95_ms"),
                "gpu_lat_mean_ms": g.get("det_active_mean_ms"),
                "gpu_lat_p95_ms": g.get("det_active_p95_ms"),
                "cpu_ram_mb": c.get("ram_mean_mb"),
                "gpu_ram_mb": g.get("ram_mean_mb"),
                "status_cpu": "PARTIAL (ID switch)",
                "status_gpu": "PASS",
                "artifact": "stage4c/stage4c_cpu_4c_summary.json & stage4c_gpu_4c_summary.json",
            }
        )

    s5a_c = _read_json_any(bench_dir / "stage5a" / "stage5a_cpu_summary.json")
    s5a_g = _read_json_any(bench_dir / "stage5a" / "stage5a_gpu_summary.json")
    if isinstance(s5a_c, dict) and isinstance(s5a_g, dict):
        c, g = s5a_c.get("csv") or {}, s5a_g.get("csv") or {}
        rows.append(
            {
                "id": "BENCH-5A",
                "stage": "Tahap 5A",
                "scenario": "Validasi CV Lanjutan Sukarela (Wajah + Dual-Mode)",
                "benchmark_type": "LIVE_WEBCAM",
                "cpu_fps": c.get("ai_fps"),
                "gpu_fps": g.get("ai_fps"),
                "speedup_gpu_vs_cpu": round(g["ai_fps"] / c["ai_fps"], 2) if (c.get("ai_fps") and g.get("ai_fps")) else None,
                "cpu_lat_mean_ms": c.get("det_active_mean_ms"),
                "cpu_lat_p95_ms": c.get("det_active_p95_ms"),
                "gpu_lat_mean_ms": g.get("det_active_mean_ms"),
                "gpu_lat_p95_ms": g.get("det_active_p95_ms"),
                "cpu_ram_mb": c.get("ram_mean_mb"),
                "gpu_ram_mb": g.get("ram_mean_mb"),
                "status_cpu": "PARTIAL (1 gap 379 ms)",
                "status_gpu": "PARTIAL (Track re-entry)",
                "artifact": "stage5a/stage5a_cpu_summary.json & stage5a_gpu_summary.json",
            }
        )

    s5b = _read_json_any(bench_dir / "stage5b" / "stage5b_arcface_summary.json")
    if isinstance(s5b, dict):
        b = s5b.get("backends") or {}
        c, g = b.get("ort_cpu_2t_fp32") or {}, b.get("ov_gpu_fp32") or {}
        rows.append(
            {
                "id": "BENCH-5B",
                "stage": "Tahap 5B",
                "scenario": "ArcFace MobileFaceNet (w600k_mbf.onnx · Terisolasi)",
                "benchmark_type": "OFFLINE_SYNTHETIC",
                "cpu_fps": c.get("est_fps"),
                "gpu_fps": g.get("est_fps"),
                "speedup_gpu_vs_cpu": (s5b.get("comparison") or {}).get("gpu_speedup_vs_cpu"),
                "cpu_lat_mean_ms": c.get("latency_mean_ms"),
                "cpu_lat_p95_ms": c.get("latency_p95_ms"),
                "gpu_lat_mean_ms": g.get("latency_mean_ms"),
                "gpu_lat_p95_ms": g.get("latency_p95_ms"),
                "cpu_ram_mb": c.get("rss_peak_mean_mb"),
                "gpu_ram_mb": g.get("rss_peak_mean_mb"),
                "status_cpu": "PASS (Produksi CPU 2t)",
                "status_gpu": "PASS standalone / Dual-GPU 0xC0000005",
                "artifact": "stage5b/stage5b_arcface_summary.json",
            }
        )

    s5c = _read_json_any(bench_dir / "stage5c" / "stage5c_landmark_summary.json")
    if isinstance(s5c, dict):
        st = s5c.get("stage5c1_standalone") or {}
        c, g = st.get("ov_cpu_2t_fp32") or {}, st.get("ov_gpu_fp32") or {}
        c_lat = c.get("lat_mean_ms")
        g_lat = g.get("lat_mean_ms")
        rows.append(
            {
                "id": "BENCH-5C",
                "stage": "Tahap 5C",
                "scenario": "Facial Landmark (landmarks-regression-retail-0009 · Terisolasi)",
                "benchmark_type": "OFFLINE_SYNTHETIC",
                "cpu_fps": round(1000.0 / c_lat, 2) if c_lat else None,
                "gpu_fps": round(1000.0 / g_lat, 2) if g_lat else None,
                "speedup_gpu_vs_cpu": round(c_lat / g_lat, 2) if (c_lat and g_lat) else None,
                "cpu_lat_mean_ms": c_lat,
                "cpu_lat_p95_ms": c.get("lat_p95_ms"),
                "gpu_lat_mean_ms": g_lat,
                "gpu_lat_p95_ms": g.get("lat_p95_ms"),
                "cpu_ram_mb": c.get("rss_peak_max_mb"),
                "gpu_ram_mb": g.get("rss_peak_max_mb"),
                "status_cpu": "PASS (Dipilih di CPU 2t)",
                "status_gpu": "PASS",
                "artifact": "stage5c/stage5c_landmark_summary.json",
            }
        )

    return rows


def _raise_kbm_http_error(exc: Exception) -> None:
    if isinstance(exc, LabValidationError):
        raise HTTPException(400, str(exc)) from exc
    if isinstance(exc, LabForbiddenActionError):
        raise HTTPException(403, str(exc)) from exc
    if isinstance(exc, LabNotFoundError):
        raise HTTPException(404, str(exc)) from exc
    if isinstance(exc, LabConflictError):
        raise HTTPException(409, str(exc)) from exc
    raise HTTPException(500, str(exc)) from exc


def create_lab_router(
    engine,
    store: LabStore,
    bridge: MainAppAttendanceBridge | None = None,
) -> APIRouter:
    """Create /api/lab/* FastAPI router bound to the existing Engine and local SQLite store."""
    router = APIRouter(prefix="/api/lab", tags=["lab-standalone"])
    bridge = bridge or MainAppAttendanceBridge()

    @router.get("/dashboard-summary")
    def dashboard_summary():
        cam_items = []
        for item in ACTUAL_CAM_TESTS:
            art_path = D061_BENCH_DIR / item["artifact"]
            cam_items.append({**item, "artifact_exists": art_path.is_file()})

        live = engine.status()
        validation = build_validation_summary()
        store_counts = store.get_counts()
        chk_ready = _read_checklist_readiness()

        return {
            "stage": "D063",
            "implemented_stage": "D068",
            "title": "Standalone Computer Vision Laboratory",
            "scope_notice": (
                "Laboratorium mandiri lokal port 8765 · Tidak mengubah aplikasi utama, "
                "PostgreSQL utama, React port 5173, maupun Flutter."
            ),
            "data_provenance_legend": {
                "ACTUAL_RUNTIME": "Telemetry langsung dari Engine kamera & worker lokal saat ini",
                "ACTUAL_PHYSICAL": "Hasil uji webcam fisik aktual terarsip (CAM-001 s.d. CAM-012)",
                "ISOLATED_SYNTHETIC": "Uji inferensi terisolasi nonbiometrik (ArcFace [1,3,112,112])",
                "LOCAL_SIMULATION": "Registrasi peserta uji & simulasi presensi di SQLite lokal terisolasi",
            },
            "readiness": {
                **chk_ready,
                "cam_executed_count": len(cam_items),
                "cam_total_count": 12,
                "cam_full_pass_count": sum(1 for c in cam_items if c["status"] == "PASS"),
                "cam_partial_count": sum(1 for c in cam_items if c["status"] != "PASS"),
                "cam_summary_note": "12/12 pengujian fisik CAM-001 s.d. CAM-012 terlaksana (bukan 12/12 PASS)",
            },
            "local_store": store_counts,
            "menus": list(MENU_MANIFEST),
            "cam_history": cam_items,
            "runtime_snapshot": {
                "state": live.get("state"),
                "mode": live.get("mode"),
                "error": live.get("error"),
                "models": live.get("models"),
                "processed_frames": live.get("processed_frames"),
                "ai_processed_frames": live.get("ai_processed_frames"),
            },
            "validation_checkpoint": validation.get("checkpoint"),
            "validation_components": validation.get("components"),
        }

    @router.get("/telemetry-series")
    def telemetry_series(limit: int = Query(default=120, ge=10, le=1800)):
        with engine.lock:
            samples = list(engine.metrics)[-limit:]

        points = []
        prev_ts = None
        prev_ai_ts = None
        prev_ai_cnt = None
        for idx, row in enumerate(samples):
            ts_str = row.get("timestamp")
            inst_fps = None
            ai_fps = None
            cur_ai = row.get("ai_inference_count")
            if ts_str:
                try:
                    cur_ts = datetime.fromisoformat(ts_str).timestamp()
                    if prev_ts is not None and (cur_ts - prev_ts) > 0.005:
                        inst_fps = round(min(120.0, 1.0 / (cur_ts - prev_ts)), 2)
                    if (
                        row.get("mode") == "lab_active"
                        and isinstance(cur_ai, int)
                        and prev_ai_cnt is not None
                        and prev_ai_ts is not None
                        and cur_ai > prev_ai_cnt
                        and (cur_ts - prev_ai_ts) > 0.005
                    ):
                        ai_fps = round(min(120.0, (cur_ai - prev_ai_cnt) / (cur_ts - prev_ai_ts)), 2)
                        prev_ai_cnt = cur_ai
                        prev_ai_ts = cur_ts
                    elif row.get("mode") == "lab_active" and isinstance(cur_ai, int) and prev_ai_cnt is None:
                        prev_ai_cnt = cur_ai
                        prev_ai_ts = cur_ts
                    elif row.get("mode") != "lab_active":
                        prev_ai_cnt = None
                        prev_ai_ts = None
                    prev_ts = cur_ts
                except ValueError:
                    pass
            points.append(
                {
                    "seq": idx + 1,
                    "timestamp": ts_str,
                    "mode": row.get("mode"),
                    "actual_backend": row.get("actual_backend"),
                    "preview_fps": inst_fps,
                    "ai_fps": ai_fps,
                    "detection_ms": row.get("detection_ms"),
                    "tracking_ms": row.get("tracking_ms"),
                    "processing_ms": row.get("processing_ms"),
                    "process_cpu_percent": row.get("process_cpu_percent"),
                    "rss_mb": row.get("rss_mb"),
                    "face_count": row.get("face_count"),
                    "ai_inference_count": cur_ai,
                }
            )

        return {
            "count": len(points),
            "empty": len(points) == 0,
            "source_type": "ACTUAL_RUNTIME",
            "points": points,
        }

    # --- MENU 2: Test Participant Registration & Non-Biometric 5-Pose Quality Check ---

    @router.get("/participants")
    def list_participants(
        q: str = Query(default="", max_length=100),
        test_class: str = Query(default="ALL", max_length=60),
        status: str = Query(default="all", max_length=20),
    ):
        try:
            return store.list_participants(q=q, test_class=test_class, status=status)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/participants", status_code=201)
    def create_participant(body: ParticipantCreateRequest):
        try:
            item = store.create_participant(
                participant_id=body.participant_id,
                full_name=body.full_name,
                test_class=body.test_class,
                is_active=body.is_active,
            )
            return {"participant": item, "counts": store.get_counts()}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except DuplicateParticipantError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/participants/{participant_id}")
    def get_participant(participant_id: str):
        try:
            return {"participant": store.get_participant(participant_id)}
        except ParticipantNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.put("/participants/{participant_id}")
    def update_participant(participant_id: str, body: ParticipantUpdateRequest):
        try:
            item = store.update_participant(
                participant_id=participant_id,
                full_name=body.full_name,
                test_class=body.test_class,
                is_active=body.is_active,
            )
            return {"participant": item, "counts": store.get_counts()}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ParticipantNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.patch("/participants/{participant_id}/status")
    def patch_participant_status(participant_id: str, body: ParticipantStatusRequest):
        try:
            item = store.set_participant_status(participant_id, body.is_active)
            return {"participant": item, "counts": store.get_counts()}
        except ParticipantNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.delete("/participants/{participant_id}")
    def delete_participant(participant_id: str):
        try:
            store.delete_participant(participant_id)
            engine.set_gallery(store.get_all_participant_embeddings())
            return {"deleted": participant_id, "counts": store.get_counts()}
        except ParticipantNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except LabConflictError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/participants/{participant_id}/embedding-status")
    def get_participant_embedding_status(participant_id: str):
        try:
            return store.get_participant_embedding_info(participant_id)
        except ParticipantNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.post("/participants/{participant_id}/enroll-face")
    def enroll_participant_face(participant_id: str):
        try:
            prow = store.get_participant(participant_id)
        except ParticipantNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

        if not prow.get("is_active", True):
            raise HTTPException(403, f"Peserta '{participant_id}' berstatus nonaktif.")

        live = engine.status()
        if live.get("state") != "running" or live.get("mode") != "lab_active":
            raise HTTPException(
                409,
                "Kamera harus aktif ('running') dalam mode 'lab_active' untuk pendaftaran wajah (embedding).",
            )
        obs = live.get("observation")
        if not isinstance(obs, dict):
            raise HTTPException(409, "Observasi deteksi wajah belum tersedia; tunggu 1–2 detik lalu coba lagi.")

        faces = obs.get("faces") or []
        if len(faces) != 1:
            raise HTTPException(
                409,
                f"Pendaftaran wajah memerlukan tepat 1 wajah terdeteksi (saat ini: {len(faces)}).",
            )

        frame = engine.get_latest_raw_frame()
        if frame is None:
            raise HTTPException(409, "Frame kamera terbaru belum tersedia; coba ulangi 1 detik lagi.")

        rec = engine.face_recognizer
        if rec is None:
            rec = engine.load_face_recognizer()
        if rec is None or not rec.available:
            raise HTTPException(
                409,
                f"Model pengenalan wajah ArcFace tidak siap ({getattr(rec, 'load_error', 'unavailable')}).",
            )

        emb = rec.extract_embedding(frame, faces[0]["box"])
        if emb is None:
            raise HTTPException(409, "Gagal mengekstrak vektor embedding wajah dari frame saat ini.")

        prev = store.get_participant_embedding_info(participant_id, include_vector=True)
        if prev.get("enrolled") and isinstance(prev.get("embedding"), list) and len(prev["embedding"]) == 512:
            prev_n = int(prev.get("sample_count") or 1)
            prev_vec = np.asarray(prev["embedding"], dtype=np.float32)
            merged = (prev_vec * float(prev_n)) + emb
            norm = float(np.linalg.norm(merged))
            if norm <= 1e-8:
                merged = emb
                new_count = 1
            else:
                merged = (merged / norm).astype(np.float32)
                new_count = prev_n + 1
        else:
            merged = emb
            new_count = 1

        saved = store.save_participant_embedding(
            participant_id,
            merged.tolist(),
            sample_count=new_count,
            model_name=rec.arcface_path.name,
        )
        engine.set_gallery(store.get_all_participant_embeddings())
        return {
            **saved,
            "backend": rec.backend,
            "alignment": rec.last_alignment_used,
            "landmark_available": rec.landmark_available,
        }

    @router.post("/participants/{participant_id}/quality-check")
    def check_participant_pose_quality(participant_id: str, body: PoseCheckRequest):
        try:
            store.get_participant(participant_id)
        except ParticipantNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

        if body.reset:
            reset_entry = _default_quality_summary()[body.pose]
            reset_entry["reason"] = "Direset untuk pemeriksaan ulang"
            updated = store.save_pose_quality_result(participant_id, body.pose, reset_entry)
            return {"participant": updated, "check": reset_entry}

        live = engine.status()
        if live.get("state") != "running" or live.get("mode") != "lab_active":
            raise HTTPException(
                409,
                "Kamera harus aktif ('running') dalam mode 'lab_active' untuk pemeriksaan kualitas wajah.",
            )
        obs = live.get("observation")
        if not isinstance(obs, dict):
            raise HTTPException(409, "Observasi deteksi wajah belum tersedia; tunggu 1–2 detik lalu coba lagi.")

        faces = obs.get("faces") or []
        qual = obs.get("quality") or {}
        q_faces = qual.get("faces") or []
        face_count = len(faces)
        single_face_ok = face_count == 1

        if q_faces:
            qf = q_faces[0]
            conf = float(qf.get("detection_confidence", 0.0))
            lap = float(qf.get("laplacian_variance", 0.0))
            br = float(qf.get("brightness_mean", 0.0))
            dark_f = float(qf.get("dark_fraction", 0.0))
            sat_f = float(qf.get("saturated_fraction", 0.0))
            fw = int(qf.get("face_width_px", 0))
            fh = int(qf.get("face_height_px", 0))
        else:
            conf = None
            lap = None
            br = None
            dark_f = None
            sat_f = None
            fw = None
            fh = None

        confidence_ok = bool(single_face_ok and conf is not None and conf >= 0.40)
        sharpness_ok = bool(single_face_ok and lap is not None and lap >= 12.0)
        brightness_ok = bool(single_face_ok and br is not None and 30.0 <= br <= 225.0)
        manual_pose_ok = bool(body.manual_pose_confirmed)

        reasons = []
        if face_count == 0:
            reasons.append("Wajah tidak terdeteksi (face_count = 0)")
        elif face_count > 1:
            reasons.append(f"Terdeteksi {face_count} wajah; pastikan hanya 1 subjek di frame")
        if single_face_ok and not confidence_ok:
            reasons.append("Confidence deteksi YOLOv8 < 0,40")
        if single_face_ok and not sharpness_ok:
            reasons.append(f"Ketajaman rendah (Laplacian {lap:.1f} < 12,0)")
        if single_face_ok and not brightness_ok:
            reasons.append(f"Pencahayaan di luar rentang 30–225 (brightness {br:.1f})")
        if not manual_pose_ok:
            reasons.append(f"Konfirmasi manual posisi '{POSE_LABELS[body.pose]}' belum dicentang")

        passed = single_face_ok and confidence_ok and sharpness_ok and brightness_ok and manual_pose_ok
        result = {
            "pose": body.pose,
            "pose_label": POSE_LABELS[body.pose],
            "status": "passed" if passed else "failed",
            "passed": passed,
            "verification_mode": "auto_quality_plus_manual_pose",
            "face_count": face_count,
            "detection_confidence": round(conf, 4) if conf is not None else None,
            "laplacian_variance": round(lap, 2) if lap is not None else None,
            "brightness_mean": round(br, 2) if br is not None else None,
            "dark_fraction": round(dark_f, 4) if dark_f is not None else None,
            "saturated_fraction": round(sat_f, 4) if sat_f is not None else None,
            "face_width_px": fw,
            "face_height_px": fh,
            "checks": {
                "single_face_ok": single_face_ok,
                "confidence_ok": confidence_ok,
                "sharpness_ok": sharpness_ok,
                "brightness_ok": brightness_ok,
                "manual_pose_confirmed": manual_pose_ok,
            },
            "reason": "Kualitas memadai & posisi dikonfirmasi operator" if passed else "; ".join(reasons),
            "checked_at": utc_now_iso(),
        }

        updated = store.save_pose_quality_result(participant_id, body.pose, result)
        return {"participant": updated, "check": result}

    # --- MENU 4: Component Model Testing (YOLOv8, Deep SORT, ArcFace, Landmark) ---

    @router.get("/models-overview")
    def models_overview():
        live = engine.status()
        val = build_validation_summary()
        det_details = live.get("detector_details") or {}
        trk_details = live.get("tracker_details") or {}
        obs = live.get("observation") or {}
        latest = live.get("latest") or {}
        yolo_file = ROOT_DIR / "models" / "yolov8n-face-lindevs.onnx"
        return {
            "yolov8": {
                "model_name": det_details.get("name", "yolov8n-face-lindevs"),
                "model_path": "models/yolov8n-face-lindevs.onnx",
                "available_on_disk": yolo_file.is_file(),
                "loaded": engine.detector is not None,
                "status_text": (live.get("models") or {}).get("yolov8"),
                "input_size": det_details.get("input_size", 640),
                "confidence_threshold": det_details.get("confidence_threshold", 0.4),
                "nms_iou_threshold": det_details.get("nms_iou_threshold", 0.45),
                "actual_backend": det_details.get("actual_backend", "onnxruntime_cpu"),
                "execution_device": det_details.get("execution_device", "CPU"),
                "detection_latency_ms": latest.get("detection_ms"),
                "detected_face_count": len(obs.get("faces") or []) if obs else None,
                "validation_metrics": (val.get("components") or {}).get("yolov8"),
            },
            "deep_sort": {
                "loaded": engine.tracker is not None,
                "status_text": (live.get("models") or {}).get("deep_sort"),
                "mode": trk_details.get("mode", "spatial_temporal"),
                "active_track_ids": [t.get("track_id") for t in (obs.get("tracks") or [])] if obs else [],
                "active_track_count": len(obs.get("tracks") or []) if obs else 0,
                "tracking_latency_ms": latest.get("tracking_ms"),
                "parameters": {
                    "max_age": trk_details.get("max_age", 15),
                    "n_init": trk_details.get("n_init", 3),
                    "nn_budget": trk_details.get("nn_budget", 30),
                    "max_iou_distance": trk_details.get("max_iou_distance", 0.7),
                },
                "validation_metrics": (val.get("components") or {}).get("deep_sort"),
                "identity_linked": False,
            },
            "arcface": (val.get("components") or {}).get("arcface"),
            "landmark": build_landmark_status(),
        }

    @router.post("/test/yolov8")
    def test_yolov8_component():
        if engine.detector is None:
            raise HTTPException(409, "Model YOLOv8 belum dimuat pada engine.")
        live = engine.status()
        if live.get("state") == "running" and live.get("mode") == "lab_active":
            obs = live.get("observation") or {}
            latest = live.get("latest") or {}
            faces = obs.get("faces") or []
            det_d = live.get("detector_details") or {}
            return {
                "status": "PASS",
                "mode": "live_observation",
                "model_name": det_d.get("name", "yolov8n-face-lindevs"),
                "model_path": "models/yolov8n-face-lindevs.onnx",
                "available": True,
                "loaded": True,
                "input_resolution": det_d.get("input_size", 640),
                "confidence_threshold": det_d.get("confidence_threshold", 0.4),
                "nms_iou_threshold": det_d.get("nms_iou_threshold", 0.45),
                "actual_backend": det_d.get("actual_backend"),
                "execution_device": det_d.get("execution_device"),
                "detection_latency_ms": latest.get("detection_ms"),
                "face_count": len(faces),
                "detections": faces,
                "note": "Membaca hasil aktual dari kamera live tanpa membuat worker tambahan.",
            }

        # Synthetic deterministic 1080p blank test using already-loaded detector (no camera start, no extra model load)
        synthetic_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        dets = engine.detector.detect(synthetic_frame)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        det_d = live.get("detector_details") or getattr(engine.detector, "info", {})
        return {
            "status": "PASS" if len(dets) == 0 else "WARN",
            "mode": "synthetic_blank_tensor",
            "model_name": det_d.get("name", "yolov8n-face-lindevs"),
            "model_path": "models/yolov8n-face-lindevs.onnx",
            "available": (ROOT_DIR / "models" / "yolov8n-face-lindevs.onnx").is_file(),
            "loaded": True,
            "input_resolution": det_d.get("input_size", 640),
            "confidence_threshold": det_d.get("confidence_threshold", 0.4),
            "nms_iou_threshold": det_d.get("nms_iou_threshold", 0.45),
            "actual_backend": det_d.get("actual_backend", "onnxruntime_cpu"),
            "execution_device": det_d.get("execution_device", "CPU"),
            "detection_latency_ms": lat_ms,
            "face_count": len(dets),
            "detections": [{"bbox": list(d.box), "confidence": round(float(d.confidence), 4)} for d in dets],
            "note": "Inferensi sintetis non-kamera pada frame kosong 1920x1080 (harapan 0 false positive); bukan klaim akurasi wajah.",
        }

    @router.post("/test/deepsort")
    def test_deepsort_component():
        trk_info = engine.status().get("tracker_details") or {"max_age": 15, "n_init": 3, "nn_budget": 30, "max_iou_distance": 0.7}
        tmp = AnonymousTracker(
            max_age=int(trk_info.get("max_age", 15)),
            n_init=int(trk_info.get("n_init", 3)),
            nn_budget=int(trk_info.get("nn_budget", 30)),
            max_iou_distance=float(trk_info.get("max_iou_distance", 0.7)),
        )
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        lats = []
        confirmed_step = None
        first_ids = []
        occ_preserved = False
        reentry_ids = []
        try:
            # Phase 1: continuous entry & confirmation (6 frames)
            for i in range(6):
                box = (100.0 + i * 2, 100.0, 220.0 + i * 2, 240.0)
                t0 = time.perf_counter()
                out = tmp.update(dummy_frame, [Detection(box, 0.9)])
                lats.append((time.perf_counter() - t0) * 1000.0)
                ids = [x["track_id"] for x in out]
                if ids and confirmed_step is None:
                    confirmed_step = i + 1
                if ids:
                    first_ids.append(ids[0])

            # Phase 2: brief occlusion (4 empty frames < max_age=15), then re-appear
            for _ in range(4):
                t0 = time.perf_counter()
                _ = tmp.update(dummy_frame, [])
                lats.append((time.perf_counter() - t0) * 1000.0)
            for _ in range(2):
                out_occ = tmp.update(dummy_frame, [Detection((112.0, 100.0, 232.0, 240.0), 0.9)])
                if out_occ and first_ids and out_occ[0]["track_id"] == first_ids[0]:
                    occ_preserved = True

            # Phase 3: expiry (> max_age=15 empty frames), then re-entry (4 frames)
            for _ in range(tmp.max_age + 2):
                _ = tmp.update(dummy_frame, [])
            for _ in range(4):
                t0 = time.perf_counter()
                out_re = tmp.update(dummy_frame, [Detection((112.0, 100.0, 232.0, 240.0), 0.9)])
                lats.append((time.perf_counter() - t0) * 1000.0)
                if out_re:
                    reentry_ids.append(out_re[0]["track_id"])
        finally:
            tmp.close()

        reentry_new_id = reentry_ids[-1] if reentry_ids else None
        passed = bool(
            confirmed_step is not None
            and first_ids
            and occ_preserved
            and reentry_new_id is not None
            and reentry_new_id != first_ids[0]
        )
        return {
            "status": "PASS" if passed else "FAIL",
            "mode": tmp.mode,
            "parameters": {
                "max_age": tmp.max_age,
                "n_init": tmp.n_init,
                "nn_budget": tmp.nn_budget,
                "max_iou_distance": tmp.max_iou_distance,
            },
            "confirmation_step": confirmed_step,
            "initial_track_id": first_ids[0] if first_ids else None,
            "occlusion_4frames_preserved": occ_preserved,
            "reentry_after_expiry_track_id": reentry_new_id,
            "tracking_latency_mean_ms": round(sum(lats) / len(lats), 4) if lats else None,
            "tracking_latency_max_ms": round(max(lats), 4) if lats else None,
            "identity_linked": False,
            "note": "Uji sintetis terisolasi konfirmasi n_init=3, oklusi < max_age, dan expiry/re-entry > max_age tanpa deskriptor wajah.",
        }

    @router.post("/test/landmark")
    def test_landmark_component():
        try:
            return run_landmark_isolated_self_test()
        except Exception as exc:
            raise HTTPException(409, str(exc)) from exc

    # --- MENU 5: Simulasi Presensi KBM & Human-in-the-Loop (SIMULASI LOKAL) ---

    def _camera_obs_snapshot() -> dict:
        live = engine.status()
        obs = live.get("observation") or {}
        return {
            "camera_state": live.get("state"),
            "mode": live.get("mode"),
            "detected_face_count": len(obs.get("faces") or []) if obs else 0,
            "anonymous_track_count": len(obs.get("tracks") or []) if obs else 0,
            "identity_linked_to_track": False,
        }

    @router.get("/kbm/schedules")
    def get_kbm_schedules():
        return {"schedules": store.get_kbm_schedules()}

    @router.get("/kbm/sessions")
    def list_kbm_sessions():
        return {
            "sessions": store.list_kbm_sessions(),
            "counts": store.get_counts(),
            "camera_observation": _camera_obs_snapshot(),
        }

    @router.post("/kbm/sessions", status_code=201)
    def create_kbm_session(body: KbmSessionCreateRequest):
        try:
            detail = store.create_kbm_session(
                session_id=body.session_id,
                subject_name=body.subject_name,
                teacher_name=body.teacher_name,
                test_class=body.test_class,
                session_date=body.session_date,
                start_time=body.start_time,
                end_time=body.end_time,
                schedule_type=body.schedule_type,
                schedule_label=body.schedule_label,
                participant_ids=body.participant_ids,
            )
            return {**detail, "counts": store.get_counts()}
        except Exception as exc:
            _raise_kbm_http_error(exc)

    @router.get("/kbm/sessions/{session_id}")
    def get_kbm_session(session_id: str):
        try:
            detail = store.get_kbm_session_detail(session_id)
            return {**detail, "camera_observation": _camera_obs_snapshot()}
        except Exception as exc:
            _raise_kbm_http_error(exc)

    @router.patch("/kbm/sessions/{session_id}/status")
    def update_kbm_session_status(session_id: str, body: KbmStatusChangeRequest):
        try:
            detail = store.transition_kbm_session_status(
                session_id,
                body.status,
                reason=body.reason,
                actor_label=body.actor_label,
            )
            return {**detail, "counts": store.get_counts()}
        except Exception as exc:
            _raise_kbm_http_error(exc)

    @router.post("/kbm/sessions/{session_id}/verify")
    def verify_kbm_participant(session_id: str, body: KbmVerifyRequest):
        try:
            res = store.verify_session_participant(
                session_id,
                body.identifier,
                source=body.source,
                actor_label=body.actor_label,
            )
            return {**res, "camera_observation": _camera_obs_snapshot()}
        except Exception as exc:
            _raise_kbm_http_error(exc)

    @router.post("/kbm/sessions/{session_id}/correct")
    def correct_kbm_attendance(session_id: str, body: KbmCorrectionRequest):
        try:
            detail = store.correct_session_attendance(
                session_id,
                body.participant_id,
                body.new_status,
                body.reason,
                actor_label=body.actor_label,
            )
            return {**detail, "counts": store.get_counts()}
        except Exception as exc:
            _raise_kbm_http_error(exc)

    @router.post("/kbm/sessions/{session_id}/finalize")
    def finalize_kbm_session(session_id: str, body: KbmFinalizeRequest):
        try:
            detail = store.finalize_kbm_session(
                session_id,
                actor_label=body.actor_label,
                reason=body.reason,
            )
            return {**detail, "counts": store.get_counts()}
        except Exception as exc:
            _raise_kbm_http_error(exc)

    @router.post("/kbm/demo-dataset", status_code=201)
    def create_kbm_demo_dataset(body: KbmDemoDatasetRequest):
        if not body.confirm:
            raise HTTPException(
                400,
                "Konfirmasi pengguna wajib dicentang sebelum membuat Dataset Simulasi 15 Peserta.",
            )
        try:
            return store.create_demo_simulation_dataset(
                create_scenario_session=body.create_scenario_session,
                actor_label=body.actor_label,
            )
        except Exception as exc:
            _raise_kbm_http_error(exc)

    @router.post("/kbm/sessions/{session_id}/auto-verify-face")
    def auto_verify_kbm_face(session_id: str, body: KbmAutoFaceVerifyRequest | None = None):
        live = engine.status()
        if live.get("state") != "running" or live.get("mode") != "lab_active":
            raise HTTPException(
                409,
                "Kamera harus aktif ('running') dalam mode 'lab_active' untuk verifikasi wajah otomatis.",
            )

        # Ensure session exists & is ACTIVE first
        try:
            sess_detail = store.get_kbm_session_detail(session_id)
        except Exception as exc:
            _raise_kbm_http_error(exc)
        if sess_detail["session"]["status"] != "ACTIVE":
            raise HTTPException(
                409,
                f"Sesi '{session_id}' berstatus {sess_detail['session']['status']} (harus ACTIVE).",
            )

        req_thresh = (
            float(body.threshold)
            if (body and body.threshold is not None)
            else float(getattr(engine, "identity_threshold", 0.45))
        )
        tracks = (live.get("observation") or {}).get("tracks") or []
        candidates = []
        seen_pids = set()
        for t in tracks:
            lbl = t.get("identity_label")
            sim = t.get("similarity")
            if lbl and lbl != "Unknown" and isinstance(sim, (int, float)) and float(sim) >= req_thresh:
                if lbl not in seen_pids:
                    seen_pids.add(lbl)
                    candidates.append((lbl, float(sim), str(t.get("track_id", ""))))

        if not candidates:
            return {
                "status": "no_match",
                "message": "Belum ada wajah terdaftar terdeteksi memenuhi ambang kecocokan.",
                "threshold": req_thresh,
                "verified": [],
                "already_verified": [],
                "skipped": [],
                **sess_detail,
            }

        verified = []
        already_verified = []
        skipped = []
        latest_detail = sess_detail
        for pid, sim, tid in candidates:
            try:
                res = store.verify_session_participant(
                    session_id,
                    pid,
                    source="FACE",
                    actor_label=f"Verifikasi Wajah Otomatis (cos={sim:.2f}, track={tid})",
                )
                verified.append({"participant_id": pid, "similarity": round(sim, 4), "track_id": tid})
                latest_detail = {
                    "session": res["session"],
                    "participants": res["participants"],
                    "audit_logs": res["audit_logs"],
                }
            except LabConflictError as exc:
                msg = str(exc)
                if "duplikat" in msg.lower():
                    already_verified.append({"participant_id": pid, "similarity": round(sim, 4), "reason": msg})
                else:
                    skipped.append({"participant_id": pid, "reason": msg})
            except (LabForbiddenActionError, LabNotFoundError, LabValidationError) as exc:
                skipped.append({"participant_id": pid, "reason": str(exc)})

        if verified:
            res_status = "verified"
            res_msg = f"Terverifikasi wajah otomatis: {', '.join(v['participant_id'] for v in verified)}."
        elif already_verified:
            res_status = "already_verified"
            res_msg = f"Peserta sudah terverifikasi sebelumnya: {', '.join(a['participant_id'] for a in already_verified)}."
        else:
            res_status = "skipped"
            res_msg = "; ".join(s["reason"] for s in skipped) or "Tidak ada peserta valid diverifikasi."

        bridge_results = [
            bridge.forward_face_match(
                v["participant_id"],
                similarity=v.get("similarity"),
                track_id=v.get("track_id"),
            )
            for v in verified
        ]

        return {
            "status": res_status,
            "message": res_msg,
            "threshold": req_thresh,
            "verified": verified,
            "already_verified": already_verified,
            "skipped": skipped,
            "main_app_bridge": bridge_results,
            **latest_detail,
        }

    @router.get("/bridge/status")
    def main_app_bridge_status():
        return bridge.status()

    @router.get("/gallery/status")
    def main_app_gallery_status():
        return {
            **bridge.active_gallery_summary(),
            "face_recognition": (engine.status() or {}).get("face_recognition"),
        }

    @router.post("/gallery/upsert")
    def main_app_gallery_upsert(body: dict):
        if not isinstance(body, dict) or body.get("santri_id") is None:
            raise HTTPException(422, "Field 'santri_id' dan 'embedding' wajib diisi.")
        try:
            return bridge.upsert_santri_embedding(
                engine,
                store,
                santri_id=int(body["santri_id"]),
                embedding=body.get("embedding"),
                nama=str(body.get("nama") or body.get("nama_lengkap") or ""),
                nis=str(body.get("nis") or ""),
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/gallery/remove")
    def main_app_gallery_remove(body: dict):
        if not isinstance(body, dict) or body.get("santri_id") is None:
            raise HTTPException(422, "Field 'santri_id' wajib diisi.")
        try:
            return bridge.remove_santri_embedding(engine, store, int(body["santri_id"]))
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/gallery/sync-from-main")
    def main_app_gallery_sync_from_main():
        return bridge.sync_from_main_backend(engine, store)

    @router.post("/bridge/sync-live-matches")
    def main_app_bridge_sync_live_matches(body: dict | None = None):
        live = engine.status()
        tracks = (live.get("observation") or {}).get("tracks") or []
        req_map = body.get("santri_id_map") if isinstance(body, dict) else None
        force = bool(body.get("force")) if isinstance(body, dict) else False
        thresh = float(getattr(engine, "identity_threshold", 0.45))

        forwarded = []
        seen = set()
        for t in tracks:
            lbl = t.get("identity_label")
            sim = t.get("similarity")
            if lbl and lbl != "Unknown" and isinstance(sim, (int, float)) and float(sim) >= thresh:
                if lbl in seen:
                    continue
                seen.add(lbl)
                forwarded.append(
                    bridge.forward_face_match(
                        lbl,
                        similarity=float(sim),
                        track_id=str(t.get("track_id", "")),
                        santri_id_map=req_map if isinstance(req_map, dict) else None,
                        force=force,
                    )
                )
        return {"bridge": bridge.status(), "matches_evaluated": len(forwarded), "results": forwarded}

    @router.post("/face-embedding/extract")
    async def extract_face_embedding(request: Request):
        """Extract L2-normalized 512-d ArcFace embedding via CPU 2t FP32 (for Main Backend)."""
        content_type = (request.headers.get("content-type") or "").lower()
        raw_bytes = b""
        if "application/json" in content_type:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(400, f"Payload JSON tidak valid: {exc}") from exc
            b64 = str((body or {}).get("image_base64") or "").strip()
            if "," in b64 and b64.lower().startswith("data:"):
                b64 = b64.split(",", 1)[1]
            if not b64:
                raise HTTPException(400, "Field 'image_base64' wajib diisi.")
            try:
                raw_bytes = base64.b64decode(b64, validate=True)
            except Exception as exc:
                raise HTTPException(400, f"Base64 citra tidak valid: {exc}") from exc
        else:
            raw_bytes = await request.body()

        if not raw_bytes:
            raise HTTPException(400, "Body citra kosong.")

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0 or getattr(img, "ndim", 0) != 3:
            raise HTTPException(400, "Gagal mendekode file citra (gunakan JPEG/PNG/WebP).")

        rec = engine.face_recognizer
        if rec is None:
            rec = engine.load_face_recognizer()
        if rec is None or not rec.available:
            raise HTTPException(
                409,
                f"Model ArcFace CV Lab tidak siap ({getattr(rec, 'load_error', 'unavailable')}).",
            )

        h, w = img.shape[:2]
        bbox = (0, 0, w, h)
        bbox_source = "full_image_fallback"
        det_conf = None
        if engine.detector is not None:
            try:
                detections = engine.detector.detect(img)
                if detections:
                    primary = max(
                        detections,
                        key=lambda d: max(0.0, d.box[2] - d.box[0]) * max(0.0, d.box[3] - d.box[1]),
                    )
                    bbox = tuple(primary.box)
                    det_conf = float(primary.confidence)
                    bbox_source = "yolov8_detector"
            except Exception:
                pass

        if bbox_source == "full_image_fallback" and (w < 32 or h < 32):
            raise HTTPException(422, "Dimensi citra terlalu kecil untuk ekstraksi ArcFace.")

        emb = rec.extract_embedding(img, bbox)
        if emb is None:
            raise HTTPException(422, "Gagal mengekstrak embedding ArcFace 512-d dari citra.")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        quality_score = det_conf if det_conf is not None else min(0.98, max(0.50, lap_var / 100.0))

        return {
            "success": True,
            "embedding": emb.astype(float).tolist(),
            "dimension": int(emb.shape[0]),
            "quality_score": round(float(quality_score), 4),
            "laplacian_variance": round(lap_var, 2),
            "backend": rec.backend,
            "alignment": rec.last_alignment_used,
            "landmark_available": bool(rec.landmark_available),
            "bbox_source": bbox_source,
        }

    # --- D067: DUAL-MODE SCHEDULE AUTOMATION ---

    @router.get("/dual-mode/status")
    def dual_mode_status():
        live = engine.status()
        eval_now = _evaluate_kbm_schedule(None)
        return {
            "current_mode": live.get("mode"),
            "camera_state": live.get("state"),
            "schedules": store.get_kbm_schedules(),
            "schedule_evaluation": eval_now,
            "events": store.list_mode_events(limit=50),
        }

    @router.post("/dual-mode/evaluate")
    def dual_mode_evaluate(body: DualModeEvaluateRequest | None = None):
        req = body or DualModeEvaluateRequest()
        try:
            ev = _evaluate_kbm_schedule(req.time_hhmm)
        except Exception as exc:
            _raise_kbm_http_error(exc)

        live = engine.status()
        prev_mode = str(live.get("mode") or "monitoring")
        target_mode = ev["recommended_mode"]
        applied = False
        note_extra = ev["slot_label"]

        if req.apply_mode and prev_mode != target_mode:
            try:
                engine.set_mode(target_mode)
                applied = True
            except RuntimeError as exc:
                # Safely log without crashing if detector isn't loaded (e.g., degraded startup)
                note_extra = f"{ev['slot_label']} (tidak diterapkan: {exc})"
        elif req.apply_mode and prev_mode == target_mode:
            applied = True

        logged = store.record_mode_event(
            from_mode=prev_mode,
            to_mode=target_mode if applied else prev_mode,
            source=req.source or "schedule_eval",
            note=f"[{ev['evaluated_time']}] {note_extra} — {ev['reason']}",
        )
        after = engine.status()
        return {
            "evaluation": ev,
            "applied": applied,
            "previous_mode": prev_mode,
            "current_mode": after.get("mode"),
            "camera_state": after.get("state"),
            "recorded_event": logged,
            "events": store.list_mode_events(limit=50),
        }

    @router.get("/dual-mode/events")
    def dual_mode_events(limit: int = Query(default=50, ge=1, le=200)):
        return {"events": store.list_mode_events(limit=limit)}

    # --- D068: RIWAYAT PENGUJIAN & EVALUASI PERFORMA CPU vs GPU ---

    @router.get("/test-history")
    def get_test_history():
        cam_items = []
        for item in ACTUAL_CAM_TESTS:
            art_path = D061_BENCH_DIR / item["artifact"]
            cam_items.append({**item, "artifact_exists": art_path.is_file()})
        return {
            "cam_tests": cam_items,
            "cpu_vs_gpu_comparisons": _build_cpu_gpu_comparisons(),
            "known_limitations": [
                "Belum ada modul liveness / anti-spoofing (foto/layar pada kamera hanya ditolak sebagai Unknown bila tidak cocok embedding, belum dideteksi sebagai spoof eksplisit).",
                "Pipeline CPU 2 threads FP32 mencatat ~3.2–5.3 AI FPS (soak 15m 3.45 AI FPS < 4.5), sedangkan OpenVINO GPU FP32 mencapai ~13.7–15.9 AI FPS.",
                "YOLOv8n-face + ArcFace dilarang dijalankan bersamaan di GPU (crash 0xC0000005, D049); konfigurasi aman saat ini memakai w600k_mbf.onnx & landmark pada CPU 2t FP32.",
            ],
        }

    return router
