"""Stage 2B.1 — Isolated OpenVINO GPU FP32 vs FP16 verification & PERF-003 investigation.

Uses per-config isolated subprocesses so process RSS (rss_mb) is NOT contaminated
by loading both ONNX Runtime and OpenVINO in the same process.
Reads models/yolov8n-face-lindevs.onnx strictly read-only after SHA-256 verification.
"""
from datetime import datetime, timezone
import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.vision import checked_model, decode, letterbox  # noqa: E402

MANIFEST = ROOT / "models" / "detector.json"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage2b1"
REF_NPY = OUT_DIR / "ref_ort2t_output.npy"

WARMUP_ITERS = 10
MEASURE_ITERS = 50
INPUT_SEED = 20261208
FRAME_SHAPE = (1080, 1920, 3)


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


def inspect_runtime_precisions(compiled_model):
    """Inspect actual runtimePrecision attributes on compiled OpenVINO ops."""
    counts = Counter()
    try:
        rt_model = compiled_model.get_runtime_model()
        for op in rt_model.get_ops():
            rt_info = op.get_rt_info()
            if "runtimePrecision" in rt_info:
                counts[str(rt_info["runtimePrecision"])] += 1
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return dict(counts.most_common())


def numeric_analysis(raw, ref_raw):
    """Detailed channel-separated numerical diff analysis (coords 0..3 vs prob 4)."""
    diff = np.abs(raw.astype(np.float64) - ref_raw.astype(np.float64))
    ref64 = ref_raw.astype(np.float64)

    # Coordinate channels: [0, 0:4, :]
    c_diff = diff[0, 0:4, :]
    c_ref = ref64[0, 0:4, :]
    c_raw = raw[0, 0:4, :].astype(np.float64)
    c_max_flat = int(np.argmax(c_diff))
    c_ch, c_anchor = divmod(c_max_flat, c_diff.shape[1])
    c_rel_mask = np.abs(c_ref) > 1e-6
    c_rel = c_diff[c_rel_mask] / np.abs(c_ref[c_rel_mask])

    # Probability channel: [0, 4, :]
    p_diff = diff[0, 4, :]
    p_ref = ref64[0, 4, :]
    p_raw = raw[0, 4, :].astype(np.float64)
    p_max_anchor = int(np.argmax(p_diff))
    p_rel_mask = np.abs(p_ref) > 1e-6
    p_rel = p_diff[p_rel_mask] / np.abs(p_ref[p_rel_mask])

    # Top-100 highest probability anchors in reference
    top100_idx = np.argsort(p_ref)[-100:]
    top100_p_diff = p_diff[top100_idx]
    top100_c_diff = c_diff[:, top100_idx]

    ch_names = ["cx", "cy", "w", "h"]
    return {
        "overall_max_abs_error": round(float(np.max(diff)), 6),
        "overall_mae": round(float(np.mean(diff)), 6),
        "overall_allclose_1e4": bool(np.allclose(raw, ref_raw, rtol=1e-4, atol=1e-4)),
        "overall_allclose_1e3": bool(np.allclose(raw, ref_raw, rtol=1e-3, atol=1e-3)),
        "coordinates_ch0_3": {
            "mae": round(float(np.mean(c_diff)), 6),
            "median_abs_error": round(float(np.median(c_diff)), 6),
            "p95_abs_error": round(float(np.percentile(c_diff, 95)), 6),
            "p99_abs_error": round(float(np.percentile(c_diff, 99)), 6),
            "max_abs_error": round(float(np.max(c_diff)), 6),
            "mean_relative_error": round(float(np.mean(c_rel)), 6) if c_rel.size else None,
            "p95_relative_error": round(float(np.percentile(c_rel, 95)), 6) if c_rel.size else None,
            "max_error_location": {
                "channel": ch_names[c_ch],
                "anchor_index": int(c_anchor),
                "ref_value": round(float(c_ref[c_ch, c_anchor]), 6),
                "candidate_value": round(float(c_raw[c_ch, c_anchor]), 6),
                "anchor_ref_prob": round(float(p_ref[c_anchor]), 6),
                "anchor_candidate_prob": round(float(p_raw[c_anchor]), 6),
            },
            "allclose_1e4": bool(np.allclose(c_raw, c_ref, rtol=1e-4, atol=1e-4)),
            "allclose_1e3": bool(np.allclose(c_raw, c_ref, rtol=1e-3, atol=1e-3)),
            "pct_elements_gt_0_1px": round(float(np.mean(c_diff > 0.1) * 100.0), 4),
            "pct_elements_gt_1_0px": round(float(np.mean(c_diff > 1.0) * 100.0), 4),
        },
        "probability_ch4": {
            "mae": round(float(np.mean(p_diff)), 6),
            "median_abs_error": round(float(np.median(p_diff)), 6),
            "p95_abs_error": round(float(np.percentile(p_diff, 95)), 6),
            "p99_abs_error": round(float(np.percentile(p_diff, 99)), 6),
            "max_abs_error": round(float(np.max(p_diff)), 6),
            "mean_relative_error": round(float(np.mean(p_rel)), 6) if p_rel.size else None,
            "max_error_location": {
                "anchor_index": int(p_max_anchor),
                "ref_prob": round(float(p_ref[p_max_anchor]), 6),
                "candidate_prob": round(float(p_raw[p_max_anchor]), 6),
            },
            "allclose_1e4": bool(np.allclose(p_raw, p_ref, rtol=1e-4, atol=1e-4)),
            "allclose_1e3": bool(np.allclose(p_raw, p_ref, rtol=1e-3, atol=1e-3)),
            "top100_anchors_max_prob_abs_error": round(float(np.max(top100_p_diff)), 6),
            "top100_anchors_max_coord_abs_error": round(float(np.max(top100_c_diff)), 6),
        },
    }


def run_worker(cfg_name, round_idx, out_json_path):
    """Run a single (config, round) in a clean process with ONLY its own runtime imported."""
    model_path, model_meta = checked_model(MANIFEST, "YOLOv8-face")
    input_size = int(model_meta["input_size"])
    conf_thresh = float(model_meta.get("confidence_threshold", 0.4))
    iou_thresh = float(model_meta.get("nms_iou_threshold", 0.45))

    rng = np.random.default_rng(INPUT_SEED)
    frame = rng.integers(0, 256, size=FRAME_SHAPE, dtype=np.uint8)
    proc = psutil.Process()

    t_compile0 = time.perf_counter()
    if cfg_name == "ort_cpu_2t":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        compile_ms = (time.perf_counter() - t_compile0) * 1000.0
        meta = {
            "runtime": f"onnxruntime {ort.__version__}",
            "requested_device": "CPUExecutionProvider",
            "actual_device": "CPUExecutionProvider",
            "requested_precision": "FP32",
            "actual_precision_property": "FP32 (model native)",
            "runtime_graph_precisions": {"FP32": "native"},
        }

        def run_fn(tensor):
            return sess.run(None, {inp_name: tensor})[0]

    elif cfg_name in ("ov_gpu_f16", "ov_gpu_f32"):
        import openvino as ov
        req_prec = "f16" if cfg_name == "ov_gpu_f16" else "f32"
        core = ov.Core()
        ov_cfg = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": req_prec,
        }
        compiled = core.compile_model(str(model_path), "GPU", ov_cfg)
        req = compiled.create_infer_request()
        compile_ms = (time.perf_counter() - t_compile0) * 1000.0
        try:
            actual_prec = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
        except Exception as exc:
            actual_prec = f"error: {exc}"
        try:
            actual_dev = str(compiled.get_property("EXECUTION_DEVICES"))
        except Exception:
            actual_dev = "GPU"
        rt_precs = inspect_runtime_precisions(compiled)
        meta = {
            "runtime": f"openvino {ov.__version__}",
            "requested_device": "GPU",
            "actual_device": actual_dev,
            "requested_precision": req_prec,
            "actual_precision_property": actual_prec,
            "runtime_graph_precisions": rt_precs,
        }

        def run_fn(tensor):
            res = req.infer({0: tensor})
            return next(iter(res.values()))
    else:
        raise ValueError(f"Unknown config: {cfg_name}")

    # Warmup
    last_raw = None
    for _ in range(WARMUP_ITERS):
        t_arr, r, dx, dy = letterbox(frame, input_size)
        last_raw = run_fn(t_arr)
        _ = decode(last_raw, frame.shape, r, dx, dy, conf_thresh, iou_thresh)

    if cfg_name == "ort_cpu_2t" and round_idx == 1:
        np.save(REF_NPY, last_raw)

    ref_raw = np.load(REF_NPY) if REF_NPY.exists() else last_raw
    num_info = numeric_analysis(last_raw, ref_raw) if round_idx == 1 else None

    proc.cpu_percent(None)
    psutil.cpu_percent(None)

    rows = []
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
        diff_all = float(np.max(np.abs(raw.astype(np.float64) - ref_raw.astype(np.float64))))
        diff_prob = float(np.max(np.abs(raw[0, 4, :].astype(np.float64) - ref_raw[0, 4, :].astype(np.float64))))

        rows.append({
            "round": round_idx,
            "config": cfg_name,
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
            "max_abs_diff_all": round(diff_all, 6),
            "max_abs_diff_prob": round(diff_prob, 6),
        })

    payload = {
        "round": round_idx,
        "config": cfg_name,
        "compile_ms": round(compile_ms, 3),
        "runtime_meta": meta,
        "numeric_analysis": num_info,
        "rows": rows,
    }
    Path(out_json_path).write_text(json.dumps(payload), encoding="utf-8")


def run_coordinator():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path, model_meta = checked_model(MANIFEST, "YOLOv8-face")

    # Round 1 starts with ort_cpu_2t so REF_NPY is created first
    round_orders = [
        ["ort_cpu_2t", "ov_gpu_f16", "ov_gpu_f32"],
        ["ov_gpu_f32", "ov_gpu_f16", "ort_cpu_2t"],
        ["ov_gpu_f16", "ort_cpu_2t", "ov_gpu_f32"],
    ]

    all_rows = []
    compile_times = {c: [] for c in ("ort_cpu_2t", "ov_gpu_f16", "ov_gpu_f32")}
    runtime_metas = {}
    numeric_investigations = {}
    errors = []
    started_at = datetime.now(timezone.utc).isoformat()

    for round_idx, order in enumerate(round_orders, start=1):
        for cfg in order:
            tmp_out = OUT_DIR / f"_worker_r{round_idx}_{cfg}.json"
            if tmp_out.exists():
                tmp_out.unlink()
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker", cfg,
                "--round", str(round_idx),
                "--out", str(tmp_out),
            ]
            proc_res = subprocess.run(cmd, capture_output=True, text=True)
            if proc_res.returncode != 0 or not tmp_out.exists():
                msg = f"Round {round_idx} {cfg} FAILED (rc={proc_res.returncode}): {proc_res.stderr.strip()}"
                errors.append(msg)
                print("ERROR:", msg, flush=True)
                continue
            data = json.loads(tmp_out.read_text(encoding="utf-8"))
            tmp_out.unlink()
            all_rows.extend(data["rows"])
            compile_times[cfg].append(data["compile_ms"])
            runtime_metas[cfg] = data["runtime_meta"]
            if data["numeric_analysis"] is not None:
                numeric_investigations[cfg] = data["numeric_analysis"]

            mean_tot = np.mean([r["total_ms"] for r in data["rows"]])
            mean_inf = np.mean([r["inference_ms"] for r in data["rows"]])
            mean_rss = np.mean([r["rss_mb"] for r in data["rows"]])
            print(
                f"Round {round_idx} | {cfg:10s} | compile={data['compile_ms']:8.1f} ms | "
                f"mean_tot={mean_tot:6.2f} ms | mean_inf={mean_inf:6.2f} ms | rss={mean_rss:6.1f} MiB | "
                f"prec={data['runtime_meta']['actual_precision_property']}",
                flush=True,
            )
            time.sleep(1.0)

    finished_at = datetime.now(timezone.utc).isoformat()

    raw_csv_path = OUT_DIR / "stage2b1_raw.csv"
    with raw_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    results = {}
    for cfg in ("ort_cpu_2t", "ov_gpu_f16", "ov_gpu_f32"):
        sub = [r for r in all_rows if r["config"] == cfg]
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
        c_list = compile_times[cfg]
        results[cfg] = {
            "runtime_meta": runtime_metas.get(cfg),
            "samples": len(sub),
            "compile_ms_per_round": c_list,
            "cold_first_compile_ms": c_list[0] if c_list else None,
            "warm_compile_ms_mean": round(float(np.mean(c_list[1:])), 3) if len(c_list) > 1 else None,
            "preprocess_ms": pre_s,
            "inference_ms": inf_s,
            "postprocess_ms": post_s,
            "total_ms": tot_s,
            "throughput_fps_total": round(fps_tot, 4),
            "throughput_fps_inference": round(1000.0 / inf_s["mean"], 4),
            "efficiency_fps_per_100pct_cpu": round(fps_tot / (pcpu_s["mean"] / 100.0), 4) if pcpu_s["mean"] > 0 else None,
            "process_cpu_percent": pcpu_s,
            "system_cpu_percent": scpu_s,
            "rss_mb_isolated_process": rss_s,
            "sys_ram_avail_gb": sram_s,
            "per_round_mean_total_ms": {
                f"round_{rd}": round(float(np.mean([r["total_ms"] for r in sub if r["round"] == rd])), 3)
                for rd in (1, 2, 3)
                if any(r["round"] == rd for r in sub)
            },
            "detections_count_unique": sorted({r["detections_count"] for r in sub}),
        }

    num_path = OUT_DIR / "stage2b1_numeric_investigation.json"
    num_path.write_text(json.dumps(numeric_investigations, indent=2), encoding="utf-8")

    vm = psutil.virtual_memory()
    summary = {
        "experiment": "Stage 2B.1 — Isolated OpenVINO GPU FP32 vs FP16 Verification & PERF-003 Investigation",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "isolation_note": "Each (config, round) executed in a clean subprocess importing ONLY its own runtime so process RSS is uncontaminated.",
        "hardware_and_runtime": {
            "cpu_name": get_cpu_name(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_processors": psutil.cpu_count(logical=True),
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_available_gb_at_end": round(vm.available / (1024 ** 3), 2),
            "gpu_utilization_telemetry": "Not directly exposed via psutil on Windows",
        },
        "locked_variables": {
            "model_file": model_path.name,
            "model_sha256": model_meta["sha256"],
            "input_size": int(model_meta["input_size"]),
            "confidence_threshold": float(model_meta.get("confidence_threshold", 0.4)),
            "nms_iou_threshold": float(model_meta.get("nms_iou_threshold", 0.45)),
            "synthetic_frame_shape": list(FRAME_SHAPE),
            "synthetic_input_seed": INPUT_SEED,
            "warmup_iterations": WARMUP_ITERS,
            "measured_iterations_per_round": MEASURE_ITERS,
            "rounds": len(round_orders),
            "round_orders": round_orders,
        },
        "errors": errors,
        "results": results,
        "artifacts": {
            "raw_csv": str(raw_csv_path.relative_to(ROOT)),
            "summary_json": str((OUT_DIR / "stage2b1_summary.json").relative_to(ROOT)),
            "numeric_investigation_json": str(num_path.relative_to(ROOT)),
        },
    }

    summary_path = OUT_DIR / "stage2b1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if REF_NPY.exists():
        REF_NPY.unlink()
    print("\nSaved:", raw_csv_path)
    print("Saved:", summary_path)
    print("Saved:", num_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default=None)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker, args.round, args.out)
    else:
        run_coordinator()
