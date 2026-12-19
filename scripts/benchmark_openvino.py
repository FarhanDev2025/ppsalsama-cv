"""Stage 2B controlled isolated offline benchmark: ONNX Runtime vs OpenVINO.

Runs inside an isolated OpenVINO venv without touching the main .venv or server.
Uses the exact same deterministic synthetic non-biometric 1920x1080 input as Stage 2A
and reads models/yolov8n-face-lindevs.onnx strictly read-only after SHA-256 verification.
"""
from datetime import datetime, timezone
import csv
import gc
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import openvino as ov
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.vision import checked_model, decode, letterbox  # noqa: E402

MANIFEST = ROOT / "models" / "detector.json"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage2b"

WARMUP_ITERS = 10
MEASURE_ITERS = 50
INPUT_SEED = 20261208
FRAME_SHAPE = (1080, 1920, 3)
GPU_MIN_AVAIL_RAM_MB = 400.0


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return None
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
        "std": round(float(np.std(arr, ddof=1)), 3) if arr.size > 1 else 0.0,
    }


def get_cpu_name():
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor()


def build_runner(cfg_name, model_path, ov_core):
    t0 = time.perf_counter()
    if cfg_name == "ort_cpu_2t":
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        compile_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "runtime": f"onnxruntime {ort.__version__}",
            "device": "CPUExecutionProvider",
            "threads": "intra=2, inter=1",
            "precision": "FP32 (model native)",
        }

        def run_fn(tensor):
            return sess.run(None, {inp_name: tensor})[0]

        return run_fn, compile_ms, meta, sess

    if cfg_name in ("ov_cpu_2t", "ov_cpu_4t"):
        n_threads = 2 if cfg_name == "ov_cpu_2t" else 4
        ov_cfg = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_NUM_THREADS": n_threads,
            "NUM_STREAMS": "1",
        }
        compiled = ov_core.compile_model(str(model_path), "CPU", ov_cfg)
        req = compiled.create_infer_request()
        compile_ms = (time.perf_counter() - t0) * 1000.0
        try:
            prec = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
        except Exception:
            prec = "default (auto)"
        try:
            exec_dev = str(compiled.get_property("EXECUTION_DEVICES"))
        except Exception:
            exec_dev = "CPU"
        meta = {
            "runtime": f"openvino {ov.__version__}",
            "device": exec_dev,
            "threads": f"INFERENCE_NUM_THREADS={n_threads}, NUM_STREAMS=1",
            "precision": prec,
        }

        def run_fn(tensor):
            res = req.infer({0: tensor})
            return next(iter(res.values()))

        return run_fn, compile_ms, meta, (compiled, req)

    if cfg_name == "ov_gpu":
        ov_cfg = {"PERFORMANCE_HINT": "LATENCY"}
        compiled = ov_core.compile_model(str(model_path), "GPU", ov_cfg)
        req = compiled.create_infer_request()
        compile_ms = (time.perf_counter() - t0) * 1000.0
        try:
            prec = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
        except Exception:
            prec = "default (auto/FP16 on Intel GPU)"
        try:
            exec_dev = str(compiled.get_property("EXECUTION_DEVICES"))
        except Exception:
            exec_dev = "GPU"
        meta = {
            "runtime": f"openvino {ov.__version__}",
            "device": exec_dev,
            "threads": "GPU device",
            "precision": prec,
        }

        def run_fn(tensor):
            res = req.infer({0: tensor})
            return next(iter(res.values()))

        return run_fn, compile_ms, meta, (compiled, req)

    raise ValueError(f"Unknown config: {cfg_name}")


def run_benchmark():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path, model_meta = checked_model(MANIFEST, "YOLOv8-face")
    input_size = int(model_meta["input_size"])
    conf_thresh = float(model_meta.get("confidence_threshold", 0.4))
    iou_thresh = float(model_meta.get("nms_iou_threshold", 0.45))

    rng = np.random.default_rng(INPUT_SEED)
    frame = rng.integers(0, 256, size=FRAME_SHAPE, dtype=np.uint8)

    ov_core = ov.Core()
    ov_devices = list(ov_core.available_devices)
    print("OpenVINO version:", ov.__version__, "Available devices:", ov_devices, flush=True)

    # Build reference output from ONNX Runtime CPU 2 threads
    ref_fn, _, _, ref_obj = build_runner("ort_cpu_2t", model_path, ov_core)
    ref_t, ref_r, ref_dx, ref_dy = letterbox(frame, input_size)
    ref_raw = ref_fn(ref_t)
    ref_dets = decode(ref_raw, frame.shape, ref_r, ref_dx, ref_dy, conf_thresh, iou_thresh)
    del ref_fn, ref_obj
    gc.collect()

    configs = ["ort_cpu_2t", "ov_cpu_2t", "ov_cpu_4t"]
    gpu_status = {"attempted": False, "included": False, "note": ""}

    if "GPU" in ov_devices:
        avail_mb = psutil.virtual_memory().available / (1024 ** 2)
        gpu_status["attempted"] = True
        if avail_mb >= GPU_MIN_AVAIL_RAM_MB:
            try:
                print(f"Probing OpenVINO GPU (avail RAM {avail_mb:.1f} MB)...", flush=True)
                probe_fn, probe_ms, probe_meta, probe_obj = build_runner("ov_gpu", model_path, ov_core)
                _ = probe_fn(ref_t)
                del probe_fn, probe_obj
                gc.collect()
                configs.append("ov_gpu")
                gpu_status["included"] = True
                gpu_status["note"] = f"Probe succeeded (compile={probe_ms:.1f} ms, precision={probe_meta['precision']})"
                print("OpenVINO GPU probe OK:", gpu_status["note"], flush=True)
            except Exception as exc:
                gpu_status["note"] = f"Probe failed: {type(exc).__name__}: {exc}"
                print("OpenVINO GPU probe FAILED:", gpu_status["note"], flush=True)
        else:
            gpu_status["note"] = f"Skipped: available RAM {avail_mb:.1f} MB < {GPU_MIN_AVAIL_RAM_MB} MB threshold"
            print("OpenVINO GPU skipped:", gpu_status["note"], flush=True)
    else:
        gpu_status["note"] = f"GPU device not listed by OpenVINO Core (available: {ov_devices})"

    # 3 rounds with varied order
    round_orders = [
        list(configs),
        list(reversed(configs)),
        configs[1:] + configs[:1],
    ]

    proc = psutil.Process()
    raw_rows = []
    compile_times = {c: [] for c in configs}
    runtime_metas = {}
    errors = []
    started_at = datetime.now(timezone.utc).isoformat()

    for round_idx, order in enumerate(round_orders, start=1):
        for cfg in order:
            try:
                run_fn, compile_ms, meta, handle = build_runner(cfg, model_path, ov_core)
                compile_times[cfg].append(round(compile_ms, 3))
                runtime_metas[cfg] = meta

                for _ in range(WARMUP_ITERS):
                    t_arr, r, dx, dy = letterbox(frame, input_size)
                    raw = run_fn(t_arr)
                    _ = decode(raw, frame.shape, r, dx, dy, conf_thresh, iou_thresh)

                proc.cpu_percent(None)
                psutil.cpu_percent(None)

                for it in range(1, MEASURE_ITERS + 1):
                    t0 = time.perf_counter()
                    t_arr, r, dx, dy = letterbox(frame, input_size)
                    t1 = time.perf_counter()
                    raw = run_fn(t_arr)
                    t2 = time.perf_counter()
                    dets = decode(raw, frame.shape, r, dx, dy, conf_thresh, iou_thresh)
                    t3 = time.perf_counter()

                    pre_ms = (t1 - t0) * 1000.0
                    inf_ms = (t2 - t1) * 1000.0
                    post_ms = (t3 - t2) * 1000.0
                    tot_ms = (t3 - t0) * 1000.0
                    rss_mb = proc.memory_info().rss / (1024 ** 2)
                    p_cpu = proc.cpu_percent(None)
                    s_cpu = psutil.cpu_percent(None)
                    vm = psutil.virtual_memory()
                    diff = float(np.max(np.abs(raw - ref_raw)))

                    raw_rows.append({
                        "round": round_idx,
                        "config": cfg,
                        "compile_ms": round(compile_ms, 3),
                        "iteration": it,
                        "preprocess_ms": round(pre_ms, 4),
                        "inference_ms": round(inf_ms, 4),
                        "postprocess_ms": round(post_ms, 4),
                        "total_ms": round(tot_ms, 4),
                        "process_cpu_percent": round(p_cpu, 2),
                        "system_cpu_percent": round(s_cpu, 2),
                        "rss_mb": round(rss_mb, 3),
                        "sys_ram_used_gb": round(vm.used / (1024 ** 3), 3),
                        "sys_ram_avail_gb": round(vm.available / (1024 ** 3), 3),
                        "detections_count": len(dets),
                        "max_abs_diff_vs_ort2t": f"{diff:.3e}",
                        "allclose_1e4": bool(np.allclose(raw, ref_raw, rtol=1e-4, atol=1e-4)),
                        "allclose_1e3": bool(np.allclose(raw, ref_raw, rtol=1e-3, atol=1e-3)),
                    })

                last_tot = np.mean([r["total_ms"] for r in raw_rows[-MEASURE_ITERS:]])
                last_inf = np.mean([r["inference_ms"] for r in raw_rows[-MEASURE_ITERS:]])
                print(
                    f"Round {round_idx} | {cfg:10s} | compile={compile_ms:7.1f} ms | "
                    f"mean_total={last_tot:6.2f} ms | mean_inf={last_inf:6.2f} ms",
                    flush=True,
                )
                del run_fn, handle
                gc.collect()
                time.sleep(1.0)
            except Exception as exc:
                msg = f"Round {round_idx} {cfg} failed: {type(exc).__name__}: {exc}"
                errors.append(msg)
                print("ERROR:", msg, flush=True)

    finished_at = datetime.now(timezone.utc).isoformat()

    raw_csv_path = OUT_DIR / "stage2b_raw.csv"
    with raw_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    results = {}
    for cfg in configs:
        sub = [r for r in raw_rows if r["config"] == cfg]
        if not sub:
            continue
        tot_s = summarize([r["total_ms"] for r in sub])
        inf_s = summarize([r["inference_ms"] for r in sub])
        pre_s = summarize([r["preprocess_ms"] for r in sub])
        post_s = summarize([r["postprocess_ms"] for r in sub])
        pcpu_s = summarize([r["process_cpu_percent"] for r in sub])
        scpu_s = summarize([r["system_cpu_percent"] for r in sub])
        rss_s = summarize([r["rss_mb"] for r in sub])
        sram_s = summarize([r["sys_ram_avail_gb"] for r in sub])
        fps_tot = 1000.0 / tot_s["mean"]
        fps_per_core = fps_tot / (pcpu_s["mean"] / 100.0) if pcpu_s["mean"] > 0 else None
        per_round = {
            f"round_{rd}": round(float(np.mean([r["total_ms"] for r in sub if r["round"] == rd])), 3)
            for rd in (1, 2, 3)
            if any(r["round"] == rd for r in sub)
        }
        results[cfg] = {
            "runtime_meta": runtime_metas.get(cfg),
            "samples": len(sub),
            "compile_ms": summarize(compile_times[cfg]),
            "preprocess_ms": pre_s,
            "inference_ms": inf_s,
            "postprocess_ms": post_s,
            "total_ms": tot_s,
            "throughput_fps_total": round(fps_tot, 4),
            "throughput_fps_inference": round(1000.0 / inf_s["mean"], 4),
            "efficiency_fps_per_100pct_cpu": round(fps_per_core, 4) if fps_per_core else None,
            "process_cpu_percent": pcpu_s,
            "system_cpu_percent": scpu_s,
            "rss_mb": rss_s,
            "sys_ram_avail_gb": sram_s,
            "per_round_mean_total_ms": per_round,
            "numerical_consistency_vs_ort2t": {
                "max_abs_diff": max(float(r["max_abs_diff_vs_ort2t"]) for r in sub),
                "allclose_1e4": all(r["allclose_1e4"] for r in sub),
                "allclose_1e3": all(r["allclose_1e3"] for r in sub),
                "detections_count_unique": sorted({r["detections_count"] for r in sub}),
                "reference_detections_count": len(ref_dets),
            },
        }

    vm = psutil.virtual_memory()
    summary = {
        "experiment": "Stage 2B — Isolated Offline OpenVINO vs ONNX Runtime Benchmark",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "hardware_and_runtime": {
            "cpu_name": get_cpu_name(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_processors": psutil.cpu_count(logical=True),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_available_gb_at_end": round(vm.available / (1024 ** 3), 2),
            "onnxruntime_version": ort.__version__,
            "openvino_version": ov.__version__,
            "openvino_available_devices": ov_devices,
        },
        "gpu_probe_status": gpu_status,
        "locked_variables": {
            "model_file": model_path.name,
            "model_sha256": model_meta["sha256"],
            "input_size": input_size,
            "confidence_threshold": conf_thresh,
            "nms_iou_threshold": iou_thresh,
            "synthetic_frame_shape": list(FRAME_SHAPE),
            "synthetic_input_seed": INPUT_SEED,
            "input_note": "Deterministic synthetic non-biometric uint8 frame (same as Stage 2A); not a face accuracy test.",
            "warmup_iterations": WARMUP_ITERS,
            "measured_iterations_per_round": MEASURE_ITERS,
            "rounds": len(round_orders),
            "round_orders": round_orders,
        },
        "errors": errors,
        "results": results,
    }

    summary_path = OUT_DIR / "stage2b_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved:", raw_csv_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    run_benchmark()
