"""Stage 5B.1 Isolated Hybrid Resource & Co-Residency Validation.

Evaluates loading and running BOTH models concurrently in the same isolated subprocess
using heterogeneous hardware/backends (NEVER repeating the dual-GPU configuration that
crashed with 0xC0000005 in D049):
  Pattern A (dual_runtime_hybrid):
    - YOLOv8n-face on OpenVINO GPU FP32 (['GPU.0'], f32)
    - w600k_mbf.onnx on ONNX Runtime CPU 2t FP32 (intra=2, inter=1)
  Pattern B (single_runtime_hetero_hybrid):
    - YOLOv8n-face on OpenVINO GPU FP32 (['GPU.0'], f32)
    - w600k_mbf.onnx on OpenVINO CPU 2t FP32 (INFERENCE_NUM_THREADS=2, f32)

Checks free system RAM >= 500 MiB before each round and aborts safely if insufficient.
Uses deterministic non-biometric synthetic tensors (seed=20261209).
NO biometric registration, NO identity matching, NO attendance, NO cv_lab/ modifications.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
ARCFACE_DIR = ROOT.parent.parent / "work" / "eval_models" / "arcface"
MBF_PATH = ARCFACE_DIR / "w600k_mbf.onnx"
YOLO_PATH = ROOT / "models" / "yolov8n-face-lindevs.onnx"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage5b1"

EXPECTED_YOLO_SHA256 = "8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414"
EXPECTED_MBF_SHA256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
MIN_FREE_RAM_MIB = 500.0
SEED = 20261209


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _crumb(msg: str) -> None:
    print(f"[CRUMB] {msg}", file=sys.stderr, flush=True)


def _hybrid_worker(pattern: str, round_idx: int, warmup: int, iters: int, worker_json: Path) -> int:
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    vm_before = psutil.virtual_memory()
    avail_before_mb = vm_before.available / (1024 * 1024)
    _crumb(f"pattern={pattern} round={round_idx} start avail_mb={avail_before_mb:.1f}")
    if avail_before_mb < MIN_FREE_RAM_MIB:
        worker_json.write_text(
            json.dumps({"pattern": pattern, "round": round_idx, "status": "ABORTED_LOW_RAM", "sys_avail_before_mb": round(avail_before_mb, 1)}),
            encoding="utf-8",
        )
        return 0

    rss_before = proc.memory_info().rss / (1024 * 1024)
    rng = np.random.default_rng(SEED + round_idx)
    yolo_in = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(1, 3, 640, 640)).astype(np.float32))
    mbf_in = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(1, 3, 112, 112)).astype(np.float32))

    ov_cache = ROOT.parent.parent / "work" / "ov_cache_5b1"
    ov_cache.mkdir(parents=True, exist_ok=True)

    if pattern == "dual_runtime_hybrid":
        _crumb("importing onnxruntime then openvino")
        import onnxruntime as ort
        import openvino as ov

        t_yolo0 = time.perf_counter()
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(ov_cache)})
        m_yolo = core.read_model(str(YOLO_PATH))
        c_yolo = core.compile_model(m_yolo, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
        yolo_device = str(c_yolo.get_property("EXECUTION_DEVICES"))
        yolo_prec_raw = str(c_yolo.get_property("INFERENCE_PRECISION_HINT"))
        yolo_prec = "FP32" if ("float32" in yolo_prec_raw.lower() or yolo_prec_raw.strip().lower() == "f32") else yolo_prec_raw
        ireq_yolo = c_yolo.create_infer_request()
        yolo_compile_ms = (time.perf_counter() - t_yolo0) * 1000.0
        rss_after_yolo = proc.memory_info().rss / (1024 * 1024)

        t_mbf0 = time.perf_counter()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess_mbf = ort.InferenceSession(str(MBF_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
        mbf_inp_name = sess_mbf.get_inputs()[0].name
        mbf_out_name = sess_mbf.get_outputs()[0].name
        mbf_compile_ms = (time.perf_counter() - t_mbf0) * 1000.0
        mbf_device = "CPU (ORT 2t FP32)"
        mbf_prec = "FP32"
        rss_after_both = proc.memory_info().rss / (1024 * 1024)

        def run_yolo():
            return np.asarray(next(iter(ireq_yolo.infer({0: yolo_in}).values())), dtype=np.float32)

        def run_mbf():
            return sess_mbf.run([mbf_out_name], {mbf_inp_name: mbf_in})[0]

        def release_all():
            nonlocal sess_mbf, ireq_yolo, c_yolo, m_yolo, core
            sess_mbf = None
            ireq_yolo = None
            c_yolo = None
            m_yolo = None
            core = None
            gc.collect()

    elif pattern == "single_runtime_hetero_hybrid":
        _crumb("importing openvino only (GPU+CPU)")
        import openvino as ov

        t_yolo0 = time.perf_counter()
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(ov_cache)})
        m_yolo = core.read_model(str(YOLO_PATH))
        c_yolo = core.compile_model(m_yolo, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
        yolo_device = str(c_yolo.get_property("EXECUTION_DEVICES"))
        yolo_prec_raw = str(c_yolo.get_property("INFERENCE_PRECISION_HINT"))
        yolo_prec = "FP32" if ("float32" in yolo_prec_raw.lower() or yolo_prec_raw.strip().lower() == "f32") else yolo_prec_raw
        ireq_yolo = c_yolo.create_infer_request()
        yolo_compile_ms = (time.perf_counter() - t_yolo0) * 1000.0
        rss_after_yolo = proc.memory_info().rss / (1024 * 1024)

        t_mbf0 = time.perf_counter()
        m_mbf = core.read_model(str(MBF_PATH))
        m_mbf.reshape({m_mbf.inputs[0].any_name: [1, 3, 112, 112]})
        c_mbf = core.compile_model(m_mbf, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": "2"})
        mbf_prec_raw = str(c_mbf.get_property("INFERENCE_PRECISION_HINT"))
        mbf_prec = "FP32" if ("float32" in mbf_prec_raw.lower() or mbf_prec_raw.strip().lower() == "f32") else mbf_prec_raw
        mbf_device = f"{c_mbf.get_property('EXECUTION_DEVICES')} (OV CPU 2t)"
        ireq_mbf = c_mbf.create_infer_request()
        mbf_compile_ms = (time.perf_counter() - t_mbf0) * 1000.0
        rss_after_both = proc.memory_info().rss / (1024 * 1024)

        def run_yolo():
            return np.asarray(next(iter(ireq_yolo.infer({0: yolo_in}).values())), dtype=np.float32)

        def run_mbf():
            return np.asarray(next(iter(ireq_mbf.infer({0: mbf_in}).values())), dtype=np.float32)

        def release_all():
            nonlocal ireq_mbf, c_mbf, m_mbf, ireq_yolo, c_yolo, m_yolo, core
            ireq_mbf = None
            c_mbf = None
            m_mbf = None
            ireq_yolo = None
            c_yolo = None
            m_yolo = None
            core = None
            gc.collect()
    else:
        raise ValueError(pattern)

    _crumb("warmup")
    t_warm0 = time.perf_counter()
    for _ in range(warmup):
        _ = run_yolo()
        _ = run_mbf()
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    _crumb("measured cycles")
    yolo_lats, mbf_lats, comb_lats, cpu_samples = [], [], [], []
    peak_rss = rss_after_both
    yolo_ok = True
    mbf_ok = True
    mbf_norm = 0.0
    yolo_shape = []
    mbf_shape = []

    proc.cpu_percent(None)
    for _ in range(iters):
        tc0 = time.perf_counter()
        ty0 = time.perf_counter()
        y_arr = run_yolo()
        ty_ms = (time.perf_counter() - ty0) * 1000.0

        tm0 = time.perf_counter()
        m_arr = run_mbf()
        tm_ms = (time.perf_counter() - tm0) * 1000.0

        tc_ms = (time.perf_counter() - tc0) * 1000.0
        yolo_lats.append(ty_ms)
        mbf_lats.append(tm_ms)
        comb_lats.append(tc_ms)
        cpu_samples.append(proc.cpu_percent(None))

        cur_rss = proc.memory_info().rss / (1024 * 1024)
        if cur_rss > peak_rss:
            peak_rss = cur_rss

        if not np.isfinite(y_arr).all() or list(y_arr.shape) != [1, 5, 8400]:
            yolo_ok = False
        if not np.isfinite(m_arr).all() or list(m_arr.shape) != [1, 512]:
            mbf_ok = False
        yolo_shape = list(y_arr.shape)
        mbf_shape = list(m_arr.shape)
        mbf_norm = float(np.linalg.norm(m_arr.reshape(-1)))

    _crumb("releasing")
    release_all()
    rss_after_close = proc.memory_info().rss / (1024 * 1024)
    vm_after = psutil.virtual_memory()

    res = {
        "pattern": pattern,
        "round": round_idx,
        "status": "PASS",
        "yolo_device": yolo_device,
        "yolo_precision": yolo_prec,
        "yolo_shape": yolo_shape,
        "mbf_device": mbf_device,
        "mbf_precision": mbf_prec,
        "mbf_shape": mbf_shape,
        "yolo_outputs_valid": yolo_ok,
        "mbf_outputs_valid": mbf_ok and mbf_norm > 1e-6,
        "mbf_l2_norm": round(mbf_norm, 6),
        "yolo_compile_ms": round(yolo_compile_ms, 2),
        "mbf_compile_ms": round(mbf_compile_ms, 2),
        "warmup_ms": round(warmup_ms, 2),
        "yolo_lats_ms": [round(x, 4) for x in yolo_lats],
        "mbf_lats_ms": [round(x, 4) for x in mbf_lats],
        "combined_lats_ms": [round(x, 4) for x in comb_lats],
        "cpu_mean_pct": round(float(np.mean(cpu_samples)), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_yolo_mb": round(rss_after_yolo, 2),
        "rss_after_both_mb": round(rss_after_both, 2),
        "rss_peak_mb": round(peak_rss, 2),
        "rss_after_close_mb": round(rss_after_close, 2),
        "sys_avail_before_mb": round(avail_before_mb, 1),
        "sys_avail_after_mb": round(vm_after.available / (1024 * 1024), 1),
    }
    worker_json.write_text(json.dumps(res), encoding="utf-8")
    _crumb("done")
    return 0


def _run_pattern(pattern: str, raw_rows: list[dict]) -> dict:
    rounds_out = []
    failed_rounds = []
    for r_idx in range(1, 4):
        avail_mb = psutil.virtual_memory().available / (1024 * 1024)
        if avail_mb < MIN_FREE_RAM_MIB:
            failed_rounds.append({"round": r_idx, "status": "ABORTED_LOW_RAM", "sys_avail_before_mb": round(avail_mb, 1)})
            break
        wjson = OUT_DIR / f"worker_{pattern}_r{r_idx}.json"
        wjson.unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", "--pattern", pattern, "--round", str(r_idx), "--worker-json", str(wjson)]
        proc_res = subprocess.run(cmd, capture_output=True, text=True)
        wdata = json.loads(wjson.read_text(encoding="utf-8")) if wjson.exists() else None
        wjson.unlink(missing_ok=True)

        if proc_res.returncode != 0:
            failed_rounds.append({
                "round": r_idx,
                "status": "FAIL_NATIVE_CRASH",
                "exit_code": proc_res.returncode,
                "exit_code_hex": hex(proc_res.returncode & 0xFFFFFFFF),
                "sys_avail_before_mb": round(avail_mb, 1),
                "completed_work_before_crash": wdata is not None,
                "rss_peak_mb": wdata.get("rss_peak_mb") if wdata else None,
                "breadcrumbs": proc_res.stderr.strip(),
            })
            continue
        if wdata is None or wdata.get("status") != "PASS":
            failed_rounds.append(wdata or {"round": r_idx, "status": "FAIL_NO_OUTPUT"})
            continue

        rounds_out.append(wdata)
        for it, (yl, ml, cl) in enumerate(zip(wdata["yolo_lats_ms"], wdata["mbf_lats_ms"], wdata["combined_lats_ms"]), start=1):
            raw_rows.append(
                {
                    "pattern": pattern,
                    "round": r_idx,
                    "iter": it,
                    "yolo_gpu_ms": yl,
                    "arcface_cpu_ms": ml,
                    "combined_cycle_ms": cl,
                    "rss_after_both_mb": wdata["rss_after_both_mb"],
                    "rss_peak_mb": wdata["rss_peak_mb"],
                    "rss_after_close_mb": wdata["rss_after_close_mb"],
                    "cpu_mean_pct": wdata["cpu_mean_pct"],
                }
            )

    y_all = np.array([x for d in rounds_out for x in d["yolo_lats_ms"]], dtype=np.float64)
    m_all = np.array([x for d in rounds_out for x in d["mbf_lats_ms"]], dtype=np.float64)
    c_all = np.array([x for d in rounds_out for x in d["combined_lats_ms"]], dtype=np.float64)
    return {
        "pattern": pattern,
        "rounds_passed": len(rounds_out),
        "rounds_failed": failed_rounds,
        "samples": int(y_all.size),
        "compile_ms": {
            "yolo_first": rounds_out[0]["yolo_compile_ms"] if rounds_out else None,
            "yolo_warm_mean": round(float(np.mean([d["yolo_compile_ms"] for d in rounds_out[1:]])), 2) if len(rounds_out) > 1 else None,
            "mbf_mean": round(float(np.mean([d["mbf_compile_ms"] for d in rounds_out])), 2) if rounds_out else None,
        },
        "latency_ms": {
            "yolo_gpu_mean": round(float(y_all.mean()), 4) if y_all.size else None,
            "yolo_gpu_p95": round(float(np.percentile(y_all, 95)), 4) if y_all.size else None,
            "arcface_cpu_mean": round(float(m_all.mean()), 4) if m_all.size else None,
            "arcface_cpu_p95": round(float(np.percentile(m_all, 95)), 4) if m_all.size else None,
            "combined_mean": round(float(c_all.mean()), 4) if c_all.size else None,
            "combined_p95": round(float(np.percentile(c_all, 95)), 4) if c_all.size else None,
            "est_combined_fps": round(1000.0 / float(c_all.mean()), 2) if c_all.size else None,
        },
        "resources": {
            "cpu_mean_pct": round(float(np.mean([d["cpu_mean_pct"] for d in rounds_out])), 2) if rounds_out else None,
            "rss_before_mean_mb": round(float(np.mean([d["rss_before_mb"] for d in rounds_out])), 2) if rounds_out else None,
            "rss_after_yolo_mean_mb": round(float(np.mean([d["rss_after_yolo_mb"] for d in rounds_out])), 2) if rounds_out else None,
            "rss_after_both_mean_mb": round(float(np.mean([d["rss_after_both_mb"] for d in rounds_out])), 2) if rounds_out else None,
            "rss_peak_mean_mb": round(float(np.mean([d["rss_peak_mb"] for d in rounds_out])), 2) if rounds_out else None,
            "rss_after_close_mean_mb": round(float(np.mean([d["rss_after_close_mb"] for d in rounds_out])), 2) if rounds_out else None,
            "sys_avail_min_after_mb": min(d["sys_avail_after_mb"] for d in rounds_out) if rounds_out else None,
        },
        "per_round": [{k: v for k, v in d.items() if not k.endswith("_lats_ms")} for d in rounds_out],
        "pass": (
            len(rounds_out) == 3
            and len(failed_rounds) == 0
            and all(d["yolo_outputs_valid"] and d["mbf_outputs_valid"] and d["yolo_precision"] == "FP32" and d["mbf_precision"] == "FP32" for d in rounds_out)
        ),
    }


def _orchestrate() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    yolo_sha = _sha256(YOLO_PATH)
    mbf_sha = _sha256(MBF_PATH)

    raw_rows: list[dict] = []
    # Pattern A: OpenVINO GPU FP32 (YOLO) + ONNX Runtime CPU 2t FP32 (ArcFace)
    pat_a = _run_pattern("dual_runtime_hybrid", raw_rows)
    # Pattern B: Single OpenVINO Core heterogeneous devices: GPU FP32 (YOLO) + CPU 2t FP32 (ArcFace)
    pat_b = _run_pattern("single_runtime_hetero_hybrid", raw_rows)

    summary = {
        "hashes_verified": {
            "yolo_sha256_match": yolo_sha == EXPECTED_YOLO_SHA256,
            "mbf_sha256_match": mbf_sha == EXPECTED_MBF_SHA256,
        },
        "dual_gpu_repeated": False,
        "patterns": {
            "dual_runtime_hybrid": pat_a,
            "single_runtime_hetero_hybrid": pat_b,
        },
        "any_hybrid_pattern_pass": pat_a["pass"] or pat_b["pass"],
        "scientific_disclaimer": "Isolated synthetic hybrid resource validation only; alignment, identity matching, and attendance remain NOT IMPLEMENTED / NOT TESTED.",
    }

    if raw_rows:
        raw_csv = OUT_DIR / "stage5b1_hybrid_raw.csv"
        with raw_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(raw_rows[0].keys()))
            w.writeheader()
            w.writerows(raw_rows)
    (OUT_DIR / "stage5b1_hybrid_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["any_hybrid_pattern_pass"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--pattern", default="dual_runtime_hybrid")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--worker-json", default=None)
    args = parser.parse_args()
    if args.worker:
        return _hybrid_worker(args.pattern, args.round, warmup=10, iters=30, worker_json=Path(args.worker_json))
    return _orchestrate()


if __name__ == "__main__":
    raise SystemExit(main())
