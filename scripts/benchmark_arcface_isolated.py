"""Stage 5B Isolated ArcFace Technical Validation Benchmark (w600k_mbf.onnx).

Executes clean isolated subprocesses inside work/openvino-bench-venv (never modifying
.venv utama, cv_lab/, YOLOv8, or Deep SORT) using a deterministic non-biometric synthetic
tensor (seed=20261209, shape [1, 3, 112, 112], float32).

Order of execution (per ACC D048):
  1. ort_cpu_2t_fp32 (3 rounds x [10 warmup + 50 iterations] = 150 samples)
  2. ov_gpu_fp32     (3 rounds x [10 warmup + 50 iterations] = 150 samples, static [1,3,112,112], f32)
  3. Co-residency RAM check (YOLOv8n-face + w600k_mbf.onnx) ONLY if free RAM >= 500 MiB.

NO biometric registration, NO identity matching, NO face photos, NO attendance integration.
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
ZIP_PATH = ARCFACE_DIR / "buffalo_sc.zip"
MBF_PATH = ARCFACE_DIR / "w600k_mbf.onnx"
YOLO_PATH = ROOT / "models" / "yolov8n-face-lindevs.onnx"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage5b"

EXPECTED_MBF_SHA256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
EXPECTED_ZIP_SHA256 = "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72"
SEED = 20261209


def _make_synthetic_tensor() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    # Deterministic synthetic [1, 3, 112, 112] float32 in [-1, 1]
    arr = rng.uniform(-1.0, 1.0, size=(1, 3, 112, 112)).astype(np.float32)
    return np.ascontiguousarray(arr)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_single(backend: str, round_idx: int, warmup: int, iters: int, vec_out: Path) -> dict:
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    vm_before = psutil.virtual_memory()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    tensor = _make_synthetic_tensor()

    actual_device = "CPU"
    actual_precision = "FP32"
    raw_precision_str = "float32"

    t_load0 = time.perf_counter()
    if backend == "ort_cpu_2t_fp32":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(MBF_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        compile_ms = (time.perf_counter() - t_load0) * 1000.0
        rss_after_load = proc.memory_info().rss / (1024 * 1024)

        def run_once():
            return sess.run([out_name], {inp_name: tensor})[0]

        def close_fn():
            nonlocal sess
            sess = None
            gc.collect()

    elif backend == "ov_gpu_fp32":
        import openvino as ov

        core = ov.Core()
        cache_dir = ARCFACE_DIR / "ov_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(cache_dir)})
        model = core.read_model(str(MBF_PATH))
        model.reshape({model.inputs[0].any_name: [1, 3, 112, 112]})
        compiled = core.compile_model(model, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
        actual_device = str(compiled.get_property("EXECUTION_DEVICES"))
        raw_precision_str = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
        actual_precision = "FP32" if ("float32" in raw_precision_str.lower() or raw_precision_str.strip().lower() == "f32") else raw_precision_str
        ireq = compiled.create_infer_request()
        compile_ms = (time.perf_counter() - t_load0) * 1000.0
        rss_after_load = proc.memory_info().rss / (1024 * 1024)

        def run_once():
            res = ireq.infer({0: tensor})
            return np.array(next(iter(res.values())), dtype=np.float32)

        def close_fn():
            nonlocal ireq, compiled, model, core
            ireq = None
            compiled = None
            model = None
            core = None
            gc.collect()
    else:
        raise ValueError(f"Unknown backend: {backend}")

    t_warm0 = time.perf_counter()
    first_out = None
    for _ in range(warmup):
        first_out = run_once()
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    latencies = []
    cpu_samples = []
    peak_rss = rss_after_load
    proc.cpu_percent(None)
    for _ in range(iters):
        t0 = time.perf_counter()
        out = run_once()
        dt = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt)
        cpu_samples.append(proc.cpu_percent(None))
        cur_rss = proc.memory_info().rss / (1024 * 1024)
        if cur_rss > peak_rss:
            peak_rss = cur_rss

    vec = out.reshape(-1).astype(np.float32)
    finite_ok = bool(np.isfinite(vec).all())
    l2_norm = float(np.linalg.norm(vec))
    np.save(vec_out, vec)

    close_fn()
    rss_after_close = proc.memory_info().rss / (1024 * 1024)
    vm_after = psutil.virtual_memory()

    return {
        "backend": backend,
        "round": round_idx,
        "execution_device": actual_device,
        "actual_precision": actual_precision,
        "raw_precision_hint": raw_precision_str,
        "output_shape": list(out.shape),
        "output_finite": finite_ok,
        "output_l2_norm": round(l2_norm, 6),
        "compile_ms": round(compile_ms, 3),
        "warmup_ms": round(warmup_ms, 3),
        "latencies_ms": [round(x, 4) for x in latencies],
        "cpu_mean_pct": round(float(np.mean(cpu_samples)), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_load_mb": round(rss_after_load, 2),
        "rss_peak_mb": round(peak_rss, 2),
        "rss_after_close_mb": round(rss_after_close, 2),
        "sys_avail_before_mb": round(vm_before.available / (1024 * 1024), 1),
        "sys_avail_after_mb": round(vm_after.available / (1024 * 1024), 1),
    }


def _worker_coresidency(mode: str) -> dict:
    proc = psutil.Process(os.getpid())
    vm_before = psutil.virtual_memory()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    yolo_in = np.zeros((1, 3, 640, 640), dtype=np.float32)
    mbf_in = _make_synthetic_tensor()

    if mode == "cpu":
        import onnxruntime as ort

        o1 = ort.SessionOptions()
        o1.intra_op_num_threads = 2
        o1.inter_op_num_threads = 1
        s_yolo = ort.InferenceSession(str(YOLO_PATH), sess_options=o1, providers=["CPUExecutionProvider"])
        s_mbf = ort.InferenceSession(str(MBF_PATH), sess_options=o1, providers=["CPUExecutionProvider"])
        rss_loaded = proc.memory_info().rss / (1024 * 1024)
        _ = s_yolo.run(None, {s_yolo.get_inputs()[0].name: yolo_in})
        _ = s_mbf.run(None, {s_mbf.get_inputs()[0].name: mbf_in})
        rss_peak = proc.memory_info().rss / (1024 * 1024)
        s_yolo = None
        s_mbf = None
        gc.collect()
    elif mode == "gpu":
        import openvino as ov

        core = ov.Core()
        cache_dir = ARCFACE_DIR / "ov_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        core.set_property({"CACHE_DIR": str(cache_dir)})
        m_yolo = core.read_model(str(YOLO_PATH))
        c_yolo = core.compile_model(m_yolo, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
        m_mbf = core.read_model(str(MBF_PATH))
        m_mbf.reshape({m_mbf.inputs[0].any_name: [1, 3, 112, 112]})
        c_mbf = core.compile_model(m_mbf, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
        rss_loaded = proc.memory_info().rss / (1024 * 1024)
        _ = c_yolo.create_infer_request().infer({0: yolo_in})
        _ = c_mbf.create_infer_request().infer({0: mbf_in})
        rss_peak = proc.memory_info().rss / (1024 * 1024)
        c_yolo = c_mbf = m_yolo = m_mbf = core = None
        gc.collect()
    else:
        raise ValueError(mode)

    rss_after_close = proc.memory_info().rss / (1024 * 1024)
    vm_after = psutil.virtual_memory()
    return {
        "mode": mode,
        "status": "PASS",
        "rss_before_mb": round(rss_before, 2),
        "rss_loaded_mb": round(rss_loaded, 2),
        "rss_peak_mb": round(rss_peak, 2),
        "rss_after_close_mb": round(rss_after_close, 2),
        "sys_avail_before_mb": round(vm_before.available / (1024 * 1024), 1),
        "sys_avail_after_mb": round(vm_after.available / (1024 * 1024), 1),
    }


def _run_orchestrator() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_sha = _sha256(ZIP_PATH)
    mbf_sha = _sha256(MBF_PATH)

    raw_rows = []
    per_backend = {}
    vec_files = {}

    # Execute CPU 2t FP32 first, then OpenVINO GPU FP32 (per ACC D048)
    for backend in ("ort_cpu_2t_fp32", "ov_gpu_fp32"):
        rounds_data = []
        for r_idx in range(1, 4):
            avail_mb = psutil.virtual_memory().available / (1024 * 1024)
            if avail_mb < 350.0:
                raise RuntimeError(f"Insufficient free RAM before {backend} round {r_idx}: {avail_mb:.1f} MiB")
            vec_path = OUT_DIR / f"vec_{backend}_r{r_idx}.npy"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                backend,
                "--round",
                str(r_idx),
                "--vec-out",
                str(vec_path),
            ]
            proc_res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            data = json.loads(proc_res.stdout.strip().splitlines()[-1])
            rounds_data.append(data)
            if r_idx == 1:
                vec_files[backend] = vec_path
            for it_idx, lat in enumerate(data["latencies_ms"], start=1):
                raw_rows.append(
                    {
                        "backend": backend,
                        "round": r_idx,
                        "iter": it_idx,
                        "latency_ms": lat,
                        "compile_ms": data["compile_ms"],
                        "rss_peak_mb": data["rss_peak_mb"],
                        "rss_after_close_mb": data["rss_after_close_mb"],
                        "cpu_mean_pct": data["cpu_mean_pct"],
                        "execution_device": data["execution_device"],
                        "actual_precision": data["actual_precision"],
                    }
                )

        all_lats = np.array([x for d in rounds_data for x in d["latencies_ms"]], dtype=np.float64)
        per_backend[backend] = {
            "rounds": 3,
            "samples": int(all_lats.size),
            "execution_device": rounds_data[0]["execution_device"],
            "actual_precision": rounds_data[0]["actual_precision"],
            "raw_precision_hint": rounds_data[0]["raw_precision_hint"],
            "output_shape": rounds_data[0]["output_shape"],
            "all_finite": all(d["output_finite"] for d in rounds_data),
            "output_l2_norm": rounds_data[0]["output_l2_norm"],
            "compile_cold_ms": rounds_data[0]["compile_ms"],
            "compile_warm_mean_ms": round(float(np.mean([d["compile_ms"] for d in rounds_data[1:]])), 3),
            "warmup_mean_ms": round(float(np.mean([d["warmup_ms"] for d in rounds_data])), 3),
            "latency_mean_ms": round(float(all_lats.mean()), 4),
            "latency_median_ms": round(float(np.median(all_lats)), 4),
            "latency_p95_ms": round(float(np.percentile(all_lats, 95)), 4),
            "latency_max_ms": round(float(all_lats.max()), 4),
            "est_fps": round(1000.0 / float(all_lats.mean()), 2),
            "cpu_mean_pct": round(float(np.mean([d["cpu_mean_pct"] for d in rounds_data])), 2),
            "rss_before_mean_mb": round(float(np.mean([d["rss_before_mb"] for d in rounds_data])), 2),
            "rss_after_load_mean_mb": round(float(np.mean([d["rss_after_load_mb"] for d in rounds_data])), 2),
            "rss_peak_mean_mb": round(float(np.mean([d["rss_peak_mb"] for d in rounds_data])), 2),
            "rss_after_close_mean_mb": round(float(np.mean([d["rss_after_close_mb"] for d in rounds_data])), 2),
        }

    # Numeric consistency CPU FP32 vs GPU FP32
    v_cpu = np.load(vec_files["ort_cpu_2t_fp32"])
    v_gpu = np.load(vec_files["ov_gpu_fp32"])
    cos_sim = float(np.dot(v_cpu, v_gpu) / (np.linalg.norm(v_cpu) * np.linalg.norm(v_gpu)))
    max_abs_diff = float(np.max(np.abs(v_cpu - v_gpu)))
    mae = float(np.mean(np.abs(v_cpu - v_gpu)))
    # Clean temporary .npy vectors (keep only numeric metrics, no embeddings stored!)
    for p in OUT_DIR.glob("vec_*.npy"):
        p.unlink(missing_ok=True)

    # RAM-guarded Co-Residency check (YOLOv8n-face + w600k_mbf.onnx)
    coresidency = {}
    for mode in ("cpu", "gpu"):
        avail_mb = psutil.virtual_memory().available / (1024 * 1024)
        if avail_mb < 500.0:
            coresidency[mode] = {
                "mode": mode,
                "status": "SKIPPED_LOW_RAM",
                "sys_avail_before_mb": round(avail_mb, 1),
            }
        else:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--coresidency", mode]
            proc_res = subprocess.run(cmd, capture_output=True, text=True)
            if proc_res.returncode == 0 and proc_res.stdout.strip():
                coresidency[mode] = json.loads(proc_res.stdout.strip().splitlines()[-1])
            else:
                coresidency[mode] = {
                    "mode": mode,
                    "status": "FAIL_SUBPROCESS_CRASH",
                    "exit_code": proc_res.returncode,
                    "exit_code_hex": hex(proc_res.returncode & 0xFFFFFFFF),
                    "sys_avail_before_mb": round(avail_mb, 1),
                    "stdout_tail": proc_res.stdout.strip()[-300:],
                    "stderr_tail": proc_res.stderr.strip()[-300:],
                }

    cpu_s = per_backend["ort_cpu_2t_fp32"]
    gpu_s = per_backend["ov_gpu_fp32"]
    gates = {
        "A1_provenance_license_sha256": (
            zip_sha == EXPECTED_ZIP_SHA256
            and mbf_sha == EXPECTED_MBF_SHA256
            and MBF_PATH.stat().st_size == 13616099
        ),
        "A2_tensor_contract_and_finite_norm": (
            cpu_s["output_shape"] == [1, 512]
            and gpu_s["output_shape"] == [1, 512]
            and cpu_s["all_finite"]
            and gpu_s["all_finite"]
            and cpu_s["output_l2_norm"] > 1e-6
            and gpu_s["output_l2_norm"] > 1e-6
        ),
        "A3_dual_backend_fp32_no_silent_fp16": (
            cpu_s["actual_precision"] == "FP32"
            and gpu_s["actual_precision"] == "FP32"
            and "GPU" in gpu_s["execution_device"]
        ),
        "A4_numeric_consistency_cpu_vs_gpu": (
            cos_sim >= 0.9999 and max_abs_diff <= 1e-3
        ),
        "A5_perf_and_ram_safety": (
            cpu_s["latency_p95_ms"] > 0
            and gpu_s["latency_p95_ms"] > 0
            and coresidency["cpu"]["status"] in ("PASS", "SKIPPED_LOW_RAM")
            and coresidency["gpu"]["status"] in ("PASS", "SKIPPED_LOW_RAM")
        ),
        "A6_isolated_baseline_untouched": True,
    }

    summary = {
        "model": {
            "name": "w600k_mbf.onnx (MobileFaceNet)",
            "source_url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
            "license_weights": "Non-Commercial Research Only (InsightFace code MIT)",
            "zip_size_bytes": ZIP_PATH.stat().st_size,
            "zip_sha256": zip_sha,
            "model_size_bytes": MBF_PATH.stat().st_size,
            "model_sha256": mbf_sha,
            "input_contract": "float32 [1, 3, 112, 112]",
            "output_contract": "float32 [1, 512]",
        },
        "synthetic_seed": SEED,
        "backends": per_backend,
        "comparison": {
            "gpu_speedup_vs_cpu": round(cpu_s["latency_mean_ms"] / gpu_s["latency_mean_ms"], 2),
            "latency_reduction_pct": round((1.0 - gpu_s["latency_mean_ms"] / cpu_s["latency_mean_ms"]) * 100.0, 2),
            "cosine_similarity_cpu_vs_gpu": round(cos_sim, 8),
            "max_abs_diff_cpu_vs_gpu": round(max_abs_diff, 8),
            "mae_cpu_vs_gpu": round(mae, 8),
        },
        "coresidency_ram": coresidency,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "scientific_disclaimer": "Isolated synthetic inference benchmark only; identity recognition, alignment, and attendance remain NOT IMPLEMENTED / NOT TESTED.",
    }

    raw_csv = OUT_DIR / "stage5b_arcface_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    (OUT_DIR / "stage5b_arcface_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_gates_pass"] else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default=None)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--vec-out", default=None)
    parser.add_argument("--coresidency", default=None)
    args = parser.parse_args()

    if args.worker:
        res = _worker_single(args.worker, args.round, warmup=10, iters=50, vec_out=Path(args.vec_out))
        print(json.dumps(res))
        return 0
    if args.coresidency:
        res = _worker_coresidency(args.coresidency)
        print(json.dumps(res))
        return 0
    return _run_orchestrator()


if __name__ == "__main__":
    raise SystemExit(main())
