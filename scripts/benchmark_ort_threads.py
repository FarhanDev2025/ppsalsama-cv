"""Stage 2A controlled offline benchmark: ONNX Runtime CPU intra-op threading.

Read-only with respect to models and server configuration. Uses a deterministic
synthetic non-biometric 1920x1080 frame (no human images, no webcam).
"""
from datetime import datetime, timezone
import csv
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

from cv_lab.vision import checked_model, decode, letterbox


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "detector.json"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage2a"

ROUND_ORDERS = [
    [1, 2, 4, 6],
    [6, 4, 2, 1],
    [2, 6, 1, 4],
]
WARMUP_ITERS = 10
MEASURE_ITERS = 50
INTER_OP_THREADS = 1
INPUT_SEED = 20261208
FRAME_SHAPE = (1080, 1920, 3)


def summarize(values):
    arr = np.asarray(values, dtype=np.float64)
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


def run_benchmark():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path, meta = checked_model(MANIFEST, "YOLOv8-face")
    input_size = int(meta["input_size"])
    conf_thresh = float(meta.get("confidence_threshold", 0.4))
    iou_thresh = float(meta.get("nms_iou_threshold", 0.45))

    # Deterministic synthetic non-biometric 1920x1080 uint8 frame
    rng = np.random.default_rng(INPUT_SEED)
    frame = rng.integers(0, 256, size=FRAME_SHAPE, dtype=np.uint8)

    # Pre-capture 2-thread reference raw output for numerical consistency checks
    ref_opts = ort.SessionOptions()
    ref_opts.intra_op_num_threads = 2
    ref_opts.inter_op_num_threads = INTER_OP_THREADS
    ref_sess = ort.InferenceSession(str(model_path), ref_opts, providers=["CPUExecutionProvider"])
    ref_input_name = ref_sess.get_inputs()[0].name
    ref_tensor, ref_r, ref_dx, ref_dy = letterbox(frame, input_size)
    ref_raw = ref_sess.run(None, {ref_input_name: ref_tensor})[0]
    ref_dets = decode(ref_raw, frame.shape, ref_r, ref_dx, ref_dy, conf_thresh, iou_thresh)
    del ref_sess
    gc.collect()

    proc = psutil.Process()
    raw_rows = []
    started_at = datetime.now(timezone.utc).isoformat()

    for round_idx, order in enumerate(ROUND_ORDERS, start=1):
        for threads in order:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = INTER_OP_THREADS
            session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name

            # Warmup
            for _ in range(WARMUP_ITERS):
                t_arr, r, dx, dy = letterbox(frame, input_size)
                raw = session.run(None, {input_name: t_arr})[0]
                _ = decode(raw, frame.shape, r, dx, dy, conf_thresh, iou_thresh)

            # Prime CPU percent measurement window
            proc.cpu_percent(None)
            config_t0 = time.perf_counter()

            for it in range(1, MEASURE_ITERS + 1):
                t0 = time.perf_counter()
                t_arr, r, dx, dy = letterbox(frame, input_size)
                t1 = time.perf_counter()
                raw = session.run(None, {input_name: t_arr})[0]
                t2 = time.perf_counter()
                dets = decode(raw, frame.shape, r, dx, dy, conf_thresh, iou_thresh)
                t3 = time.perf_counter()

                pre_ms = (t1 - t0) * 1000.0
                inf_ms = (t2 - t1) * 1000.0
                post_ms = (t3 - t2) * 1000.0
                tot_ms = (t3 - t0) * 1000.0
                rss_mb = proc.memory_info().rss / (1024 ** 2)
                cpu_pct = proc.cpu_percent(None)

                max_abs_diff = float(np.max(np.abs(raw - ref_raw)))
                is_close = bool(np.allclose(raw, ref_raw, rtol=1e-4, atol=1e-4))

                raw_rows.append({
                    "round": round_idx,
                    "intra_op_threads": threads,
                    "inter_op_threads": INTER_OP_THREADS,
                    "iteration": it,
                    "preprocess_ms": round(pre_ms, 4),
                    "inference_ms": round(inf_ms, 4),
                    "postprocess_ms": round(post_ms, 4),
                    "total_ms": round(tot_ms, 4),
                    "process_cpu_percent": round(cpu_pct, 2),
                    "rss_mb": round(rss_mb, 3),
                    "detections_count": len(dets),
                    "max_abs_diff_vs_2t": f"{max_abs_diff:.3e}",
                    "allclose_1e4": is_close,
                })

            config_elapsed = time.perf_counter() - config_t0
            print(
                f"Round {round_idx} | threads={threads} | "
                f"wall={config_elapsed:.2f}s | "
                f"mean_total={np.mean([r['total_ms'] for r in raw_rows[-MEASURE_ITERS:]]):.2f} ms | "
                f"mean_inf={np.mean([r['inference_ms'] for r in raw_rows[-MEASURE_ITERS:]]):.2f} ms",
                flush=True,
            )

            del session
            gc.collect()
            time.sleep(1.0)

    finished_at = datetime.now(timezone.utc).isoformat()

    # Write raw CSV
    raw_csv_path = OUT_DIR / "stage2a_raw.csv"
    with raw_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    # Aggregate summary per thread config
    by_threads = {}
    for threads in (1, 2, 4, 6):
        sub = [r for r in raw_rows if r["intra_op_threads"] == threads]
        tot_s = summarize([r["total_ms"] for r in sub])
        inf_s = summarize([r["inference_ms"] for r in sub])
        pre_s = summarize([r["preprocess_ms"] for r in sub])
        post_s = summarize([r["postprocess_ms"] for r in sub])
        cpu_s = summarize([r["process_cpu_percent"] for r in sub])
        ram_s = summarize([r["rss_mb"] for r in sub])
        per_round_mean_total = {
            f"round_{rd}": round(
                float(np.mean([r["total_ms"] for r in sub if r["round"] == rd])), 3
            )
            for rd in (1, 2, 3)
        }
        max_diff_overall = max(float(r["max_abs_diff_vs_2t"]) for r in sub)
        all_close_all = all(r["allclose_1e4"] for r in sub)
        det_counts_unique = sorted({r["detections_count"] for r in sub})

        by_threads[str(threads)] = {
            "intra_op_threads": threads,
            "inter_op_threads": INTER_OP_THREADS,
            "samples": len(sub),
            "preprocess_ms": pre_s,
            "inference_ms": inf_s,
            "postprocess_ms": post_s,
            "total_ms": tot_s,
            "throughput_fps_from_mean_total": round(1000.0 / tot_s["mean"], 4),
            "throughput_fps_from_mean_inference": round(1000.0 / inf_s["mean"], 4),
            "process_cpu_percent": cpu_s,
            "rss_mb": ram_s,
            "per_round_mean_total_ms": per_round_mean_total,
            "numerical_consistency_vs_2t": {
                "max_abs_diff": max_diff_overall,
                "allclose_rtol1e4_atol1e4": all_close_all,
                "detections_count_unique": det_counts_unique,
                "reference_detections_count": len(ref_dets),
            },
        }

    vm = psutil.virtual_memory()
    summary = {
        "experiment": "Stage 2A — Controlled Offline ONNX Runtime CPU Threading Benchmark",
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
            "available_providers": ort.get_available_providers(),
            "cpu_temperature_sensor": "UNAVAILABLE via psutil on Windows",
        },
        "locked_variables": {
            "model_file": model_path.name,
            "model_sha256": meta["sha256"],
            "input_size": input_size,
            "confidence_threshold": conf_thresh,
            "nms_iou_threshold": iou_thresh,
            "execution_provider": "CPUExecutionProvider",
            "inter_op_num_threads": INTER_OP_THREADS,
            "synthetic_frame_shape": list(FRAME_SHAPE),
            "synthetic_input_seed": INPUT_SEED,
            "input_note": "Deterministic synthetic non-biometric uint8 frame; not a face accuracy test.",
            "warmup_iterations": WARMUP_ITERS,
            "measured_iterations_per_round": MEASURE_ITERS,
            "rounds": len(ROUND_ORDERS),
            "round_orders": ROUND_ORDERS,
        },
        "results_by_threads": by_threads,
        "artifacts": {
            "raw_csv": str(raw_csv_path.relative_to(ROOT)),
            "summary_json": str((OUT_DIR / "stage2a_summary.json").relative_to(ROOT)),
        },
    }

    summary_path = OUT_DIR / "stage2a_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved:", raw_csv_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    run_benchmark()
