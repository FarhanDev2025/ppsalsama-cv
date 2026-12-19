"""Stage 5C Isolated Facial Landmark Technical Validation (landmarks-regression-retail-0009).

Evaluates OpenVINO Open Model Zoo v2022.1 landmarks-regression-retail-0009 (FP32 IR,
Apache-2.0) in isolated subprocesses using work/openvino-bench-venv:
  - 5C.1: Standalone CPU (2t FP32) and GPU (FP32) latency/compile/CPU/RAM benchmark
          across 3 rounds x (10 warmup + 50 iterations) = 150 samples/device using
          deterministic synthetic [1,3,48,48] BGR float32 tensors + CPU/GPU consistency.
  - 5C.2: Geometric consistency & non-degenerate 112x112 affine alignment check on 30
          nonpersonal single-frontal GT crops (S2_single_frontal_clean, WIDER FACE val).
          Does NOT store cropped images, biometric templates, or ArcFace embeddings.
  - 5C.3: Isolated Pattern B co-residency (YOLOv8n-face GPU FP32 + landmark CPU 2t FP32
          in one ov.Core, 3 rounds x [10 warmup + 30 cycles]) guarded by >= 500 MiB RAM.

Does NOT modify cv_lab/, .venv, YOLOv8, or Deep SORT, and does NOT open the webcam.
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
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = ROOT.parent.parent / "work"
LM_DIR = WORK_ROOT / "eval_models" / "landmark"
LM_XML = LM_DIR / "landmarks-regression-retail-0009.xml"
LM_BIN = LM_DIR / "landmarks-regression-retail-0009.bin"
YOLO_PATH = ROOT / "models" / "yolov8n-face-lindevs.onnx"
MANIFEST_L2A = ROOT / "PROJECT_BRAIN" / "benchmarks" / "det001_layer2a" / "sample_manifest.json"
DATASET_DIR = WORK_ROOT / "eval_datasets" / "widerface_val"
GT_FILE = DATASET_DIR / "wider_face_split" / "wider_face_val_bbx_gt.txt"
IMG_ROOT = DATASET_DIR / "WIDER_val" / "images"
OV_CACHE = WORK_ROOT / "ov_cache_5c"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage5c"

EXPECTED_LM_XML_SHA256 = "4664b6785c1454c25483d008a6a542bd95aec4f7d6269106b351b31999979600"
EXPECTED_LM_BIN_SHA256 = "0700711ab6d1a738cc16fafda2b040de8e9e0cc8b13430ee3ddd6abbe8c81969"
EXPECTED_YOLO_SHA256 = "8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414"
EXPECTED_MAIN_VENV_FREEZE_SHA256 = "029b056b58c8c4b7f63daffda9b1a4cc52019ae5cb748e8b756f5fa668735df3"

SEED = 20261209
MIN_FREE_RAM_MIB = 500.0

ARCFACE_REF_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _crumb(msg: str) -> None:
    print(f"[CRUMB] {msg}", file=sys.stderr, flush=True)


def _parse_wider_val_gt(gt_path: Path) -> dict[str, list[list[float]]]:
    """Return mapping rel_path -> list of valid [x1, y1, x2, y2] boxes."""
    lines = gt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    mapping: dict[str, list[list[float]]] = {}
    i = 0
    n = len(lines)
    while i < n:
        rel_path = lines[i].strip()
        i += 1
        if not rel_path or i >= n:
            break
        num_faces = int(lines[i].strip())
        i += 1
        valid: list[list[float]] = []
        if num_faces == 0:
            if i < n and lines[i].strip().startswith("0 0 0 0"):
                i += 1
            mapping[rel_path] = valid
            continue
        for _ in range(num_faces):
            if i >= n:
                break
            parts = lines[i].strip().split()
            i += 1
            if len(parts) < 10:
                continue
            x, y, w, h = map(float, parts[:4])
            invalid_flag = int(float(parts[7]))
            if invalid_flag == 0 and w > 0.0 and h > 0.0:
                valid.append([x, y, x + w, y + h])
        mapping[rel_path] = valid
    return mapping


def _norm_precision(raw: str) -> str:
    low = raw.strip().lower()
    if "float32" in low or low == "f32":
        return "FP32"
    if "float16" in low or low == "f16":
        return "FP16"
    return raw.strip()


def _compile_landmark(core, ov_device: str, ov_cache: Path):
    core.set_property({"CACHE_DIR": str(ov_cache)})
    model = core.read_model(str(LM_XML))
    cfg = {"INFERENCE_PRECISION_HINT": "f32"}
    if ov_device == "CPU":
        cfg["INFERENCE_NUM_THREADS"] = "2"
    compiled = core.compile_model(model, ov_device, cfg)
    exec_dev = str(compiled.get_property("EXECUTION_DEVICES"))
    prec = _norm_precision(str(compiled.get_property("INFERENCE_PRECISION_HINT")))
    ireq = compiled.create_infer_request()
    return model, compiled, exec_dev, prec, ireq


def _standalone_worker(device_tag: str, round_idx: int, warmup: int, iters: int, worker_json: Path) -> int:
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    vm_before = psutil.virtual_memory()
    avail_before_mb = vm_before.available / (1024 * 1024)
    _crumb(f"standalone={device_tag} round={round_idx} avail_mb={avail_before_mb:.1f}")
    if avail_before_mb < MIN_FREE_RAM_MIB:
        worker_json.write_text(
            json.dumps(
                {
                    "stage": "5C.1_standalone",
                    "device_tag": device_tag,
                    "round": round_idx,
                    "status": "ABORTED_LOW_RAM",
                    "sys_avail_before_mb": round(avail_before_mb, 1),
                }
            ),
            encoding="utf-8",
        )
        return 0

    rss_before = proc.memory_info().rss / (1024 * 1024)
    rng = np.random.default_rng(SEED + round_idx)
    inp = np.ascontiguousarray(rng.uniform(0.0, 255.0, size=(1, 3, 48, 48)).astype(np.float32))
    OV_CACHE.mkdir(parents=True, exist_ok=True)
    ov_device = "CPU" if device_tag == "ov_cpu_2t_fp32" else "GPU"

    import openvino as ov

    core = None
    model = compiled = ireq = None
    try:
        t0 = time.perf_counter()
        core = ov.Core()
        model, compiled, exec_dev, prec, ireq = _compile_landmark(core, ov_device, OV_CACHE)
        compile_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        rss_after_close = proc.memory_info().rss / (1024 * 1024)
        worker_json.write_text(
            json.dumps(
                {
                    "stage": "5C.1_standalone",
                    "device_tag": device_tag,
                    "round": round_idx,
                    "status": "COMPILE_ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                    "sys_avail_before_mb": round(avail_before_mb, 1),
                    "rss_before_mb": round(rss_before, 2),
                    "rss_after_close_mb": round(rss_after_close, 2),
                }
            ),
            encoding="utf-8",
        )
        return 0

    rss_after_load = proc.memory_info().rss / (1024 * 1024)
    t_w0 = time.perf_counter()
    for _ in range(warmup):
        _ = next(iter(ireq.infer({0: inp}).values()))
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    lats, cpu_samples = [], []
    peak_rss = rss_after_load
    out_shape: list[int] = []
    all_finite = True

    proc.cpu_percent(None)
    for _ in range(iters):
        t_i0 = time.perf_counter()
        arr = np.asarray(next(iter(ireq.infer({0: inp}).values())), dtype=np.float32)
        lats.append((time.perf_counter() - t_i0) * 1000.0)
        cpu_samples.append(proc.cpu_percent(None))
        rss_now = proc.memory_info().rss / (1024 * 1024)
        if rss_now > peak_rss:
            peak_rss = rss_now
        if not out_shape:
            out_shape = list(arr.shape)
        if not np.all(np.isfinite(arr)):
            all_finite = False

    ireq = None
    compiled = None
    model = None
    core = None
    gc.collect()
    rss_after_close = proc.memory_info().rss / (1024 * 1024)
    avail_after_mb = psutil.virtual_memory().available / (1024 * 1024)

    result = {
        "stage": "5C.1_standalone",
        "device_tag": device_tag,
        "round": round_idx,
        "status": "PASS",
        "execution_devices": exec_dev,
        "actual_precision": prec,
        "compile_ms": round(compile_ms, 3),
        "warmup_ms": round(warmup_ms, 3),
        "iters": iters,
        "latencies_ms": [round(x, 4) for x in lats],
        "lat_mean_ms": round(float(np.mean(lats)), 4),
        "lat_median_ms": round(float(np.median(lats)), 4),
        "lat_p95_ms": round(float(np.percentile(lats, 95)), 4),
        "lat_max_ms": round(float(np.max(lats)), 4),
        "cpu_mean_pct": round(float(np.mean(cpu_samples)), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_load_mb": round(rss_after_load, 2),
        "rss_peak_mb": round(peak_rss, 2),
        "rss_after_close_mb": round(rss_after_close, 2),
        "sys_avail_before_mb": round(avail_before_mb, 1),
        "sys_avail_after_mb": round(avail_after_mb, 1),
        "output_shape": out_shape,
        "all_finite": all_finite,
    }
    worker_json.write_text(json.dumps(result), encoding="utf-8")
    return 0


def _consistency_worker(worker_json: Path) -> int:
    """Compare CPU vs GPU numerical outputs on 10 deterministic synthetic tensors."""
    import openvino as ov

    rng = np.random.default_rng(SEED)
    tensors = [np.ascontiguousarray(rng.uniform(0.0, 255.0, size=(1, 3, 48, 48)).astype(np.float32)) for _ in range(10)]
    OV_CACHE.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    _, c_cpu, _, _, req_cpu = _compile_landmark(core, "CPU", OV_CACHE)
    cpu_outs = [np.asarray(next(iter(req_cpu.infer({0: t}).values())), dtype=np.float32).reshape(-1) for t in tensors]

    gpu_error = None
    gpu_outs = []
    try:
        _, c_gpu, exec_gpu, prec_gpu, req_gpu = _compile_landmark(core, "GPU", OV_CACHE)
        gpu_outs = [np.asarray(next(iter(req_gpu.infer({0: t}).values())), dtype=np.float32).reshape(-1) for t in tensors]
        diffs = [np.abs(a - b) for a, b in zip(cpu_outs, gpu_outs)]
        mae = float(np.mean(diffs))
        max_abs = float(np.max(diffs))
        payload = {
            "status": "PASS",
            "gpu_execution_devices": exec_gpu,
            "gpu_precision": prec_gpu,
            "num_samples": len(tensors),
            "mae_norm": round(mae, 8),
            "max_abs_diff_norm": round(max_abs, 8),
        }
    except Exception as exc:
        gpu_error = f"{type(exc).__name__}: {exc}"
        payload = {"status": "GPU_UNAVAILABLE_OR_ERROR", "error": gpu_error, "num_samples": len(tensors)}

    worker_json.write_text(json.dumps(payload), encoding="utf-8")
    return 0


def _geometry_worker(worker_json: Path, geom_csv: Path, include_gpu_diff: int) -> int:
    """Evaluate 30 nonpersonal S2_single_frontal_clean crops without storing crops/templates."""
    import openvino as ov

    manifest = json.loads(MANIFEST_L2A.read_text(encoding="utf-8"))
    s2_entries = [s for s in manifest["samples"] if s["scenario"] == "S2_single_frontal_clean"]
    gt_map = _parse_wider_val_gt(GT_FILE)

    OV_CACHE.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    _, _, _, _, req_cpu = _compile_landmark(core, "CPU", OV_CACHE)
    req_gpu = None
    if include_gpu_diff:
        try:
            _, _, _, _, req_gpu = _compile_landmark(core, "GPU", OV_CACHE)
        except Exception:
            req_gpu = None

    rows = []
    crop_lats_ms = []
    for idx, entry in enumerate(s2_entries, start=1):
        rel = entry["rel_path"]
        img_path = IMG_ROOT / rel
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Failed to read validation image: {img_path}")
        h_img, w_img = img.shape[:2]
        boxes = gt_map.get(rel, [])
        if len(boxes) != 1:
            raise RuntimeError(f"Expected 1 valid GT box for {rel}, got {len(boxes)}")
        x1, y1, x2, y2 = boxes[0]
        ix1 = max(0, min(w_img - 1, int(round(x1))))
        iy1 = max(0, min(h_img - 1, int(round(y1))))
        ix2 = max(ix1 + 1, min(w_img, int(round(x2))))
        iy2 = max(iy1 + 1, min(h_img, int(round(y2))))

        crop = img[iy1:iy2, ix1:ix2]
        resized = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(resized.transpose(2, 0, 1)[None, ...].astype(np.float32))

        t0 = time.perf_counter()
        out_cpu = np.asarray(next(iter(req_cpu.infer({0: blob}).values())), dtype=np.float32)
        crop_lats_ms.append((time.perf_counter() - t0) * 1000.0)

        out_shape_ok = list(out_cpu.shape) == [1, 10, 1, 1]
        pts = out_cpu.reshape(5, 2)
        all_finite = bool(np.all(np.isfinite(pts)))
        in_range = bool(all_finite and np.all((pts >= 0.0) & (pts <= 1.0)))

        # Viewer-space anatomical consistency for frontal faces
        eye_order_ok = bool(pts[0, 0] < pts[1, 0])
        mouth_order_ok = bool(pts[3, 0] < pts[4, 0])
        avg_eye_y = float(0.5 * (pts[0, 1] + pts[1, 1]))
        avg_mouth_y = float(0.5 * (pts[3, 1] + pts[4, 1]))
        vertical_order_ok = bool(avg_eye_y < float(pts[2, 1]) < avg_mouth_y)
        anat_all_ok = bool(in_range and eye_order_ok and mouth_order_ok and vertical_order_ok)

        # Similarity affine 112x112 geometric transform validity check ONLY (not passed to ArcFace)
        pts_112 = (pts * 112.0).astype(np.float32)
        m_aff, _ = cv2.estimateAffinePartial2D(pts_112, ARCFACE_REF_112, method=cv2.LMEDS)
        affine_det = 0.0
        affine_scale = 0.0
        affine_ok = False
        if m_aff is not None and m_aff.shape == (2, 3) and np.all(np.isfinite(m_aff)):
            lin = m_aff[:, :2]
            affine_det = float(np.linalg.det(lin))
            affine_scale = float(np.sqrt(max(0.0, affine_det)))
            if affine_det > 1e-4:
                warped = cv2.warpAffine(crop, m_aff, (112, 112), borderValue=0.0)
                affine_ok = bool(warped.shape == (112, 112, 3))

        cpu_gpu_max_diff = ""
        if req_gpu is not None:
            out_gpu = np.asarray(next(iter(req_gpu.infer({0: blob}).values())), dtype=np.float32).reshape(5, 2)
            cpu_gpu_max_diff = round(float(np.max(np.abs(pts - out_gpu))), 8)

        rows.append(
            {
                "sample_idx": idx,
                "rel_path": rel,
                "crop_w": ix2 - ix1,
                "crop_h": iy2 - iy1,
                "out_shape_ok": out_shape_ok,
                "all_finite": all_finite,
                "in_range_0_1": in_range,
                "le_x": round(float(pts[0, 0]), 5),
                "le_y": round(float(pts[0, 1]), 5),
                "re_x": round(float(pts[1, 0]), 5),
                "re_y": round(float(pts[1, 1]), 5),
                "nose_x": round(float(pts[2, 0]), 5),
                "nose_y": round(float(pts[2, 1]), 5),
                "lm_x": round(float(pts[3, 0]), 5),
                "lm_y": round(float(pts[3, 1]), 5),
                "rm_x": round(float(pts[4, 0]), 5),
                "rm_y": round(float(pts[4, 1]), 5),
                "eye_order_ok": eye_order_ok,
                "mouth_order_ok": mouth_order_ok,
                "vertical_order_ok": vertical_order_ok,
                "anat_all_ok": anat_all_ok,
                "affine_ok": affine_ok,
                "affine_det": round(affine_det, 6),
                "affine_scale": round(affine_scale, 5),
                "cpu_gpu_max_diff": cpu_gpu_max_diff,
            }
        )

    geom_csv.parent.mkdir(parents=True, exist_ok=True)
    with geom_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    n_total = len(rows)
    summary = {
        "n_crops": n_total,
        "shape_ok_count": sum(1 for r in rows if r["out_shape_ok"]),
        "finite_count": sum(1 for r in rows if r["all_finite"]),
        "in_range_0_1_count": sum(1 for r in rows if r["in_range_0_1"]),
        "eye_order_ok_count": sum(1 for r in rows if r["eye_order_ok"]),
        "mouth_order_ok_count": sum(1 for r in rows if r["mouth_order_ok"]),
        "vertical_order_ok_count": sum(1 for r in rows if r["vertical_order_ok"]),
        "anat_all_ok_count": sum(1 for r in rows if r["anat_all_ok"]),
        "anat_all_ok_pct": round(100.0 * sum(1 for r in rows if r["anat_all_ok"]) / n_total, 2),
        "affine_ok_count": sum(1 for r in rows if r["affine_ok"]),
        "affine_ok_pct": round(100.0 * sum(1 for r in rows if r["affine_ok"]) / n_total, 2),
        "crop_lat_mean_ms": round(float(np.mean(crop_lats_ms)), 4),
        "crop_lat_p95_ms": round(float(np.percentile(crop_lats_ms, 95)), 4),
        "crop_diffs_max_norm": (
            round(float(max(r["cpu_gpu_max_diff"] for r in rows if r["cpu_gpu_max_diff"] != "")), 8)
            if any(r["cpu_gpu_max_diff"] != "" for r in rows)
            else None
        ),
        "failed_anat_rel_paths": [r["rel_path"] for r in rows if not r["anat_all_ok"]],
        "failed_affine_rel_paths": [r["rel_path"] for r in rows if not r["affine_ok"]],
    }
    worker_json.write_text(json.dumps(summary), encoding="utf-8")
    return 0


def _coresidency_worker(round_idx: int, warmup: int, cycles: int, worker_json: Path) -> int:
    """Pattern B co-residency: YOLOv8n-face (OV GPU FP32) + landmark (OV CPU 2t FP32) in 1 ov.Core."""
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    vm_before = psutil.virtual_memory()
    avail_before_mb = vm_before.available / (1024 * 1024)
    _crumb(f"coresidency round={round_idx} avail_mb={avail_before_mb:.1f}")
    if avail_before_mb < MIN_FREE_RAM_MIB:
        worker_json.write_text(
            json.dumps(
                {
                    "stage": "5C.3_coresidency",
                    "round": round_idx,
                    "status": "ABORTED_LOW_RAM",
                    "sys_avail_before_mb": round(avail_before_mb, 1),
                }
            ),
            encoding="utf-8",
        )
        return 0

    rss_before = proc.memory_info().rss / (1024 * 1024)
    rng = np.random.default_rng(SEED + 100 + round_idx)
    yolo_in = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=(1, 3, 640, 640)).astype(np.float32))
    lm_in = np.ascontiguousarray(rng.uniform(0.0, 255.0, size=(1, 3, 48, 48)).astype(np.float32))

    import openvino as ov

    OV_CACHE.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(OV_CACHE)})

    t_y0 = time.perf_counter()
    m_yolo = core.read_model(str(YOLO_PATH))
    c_yolo = core.compile_model(m_yolo, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
    yolo_dev = str(c_yolo.get_property("EXECUTION_DEVICES"))
    yolo_prec = _norm_precision(str(c_yolo.get_property("INFERENCE_PRECISION_HINT")))
    req_yolo = c_yolo.create_infer_request()
    yolo_compile_ms = (time.perf_counter() - t_y0) * 1000.0
    rss_after_yolo = proc.memory_info().rss / (1024 * 1024)

    t_l0 = time.perf_counter()
    m_lm, c_lm, lm_dev, lm_prec, req_lm = _compile_landmark(core, "CPU", OV_CACHE)
    lm_compile_ms = (time.perf_counter() - t_l0) * 1000.0
    rss_after_both = proc.memory_info().rss / (1024 * 1024)

    t_w0 = time.perf_counter()
    for _ in range(warmup):
        _ = next(iter(req_yolo.infer({0: yolo_in}).values()))
        _ = next(iter(req_lm.infer({0: lm_in}).values()))
    warmup_ms = (time.perf_counter() - t_w0) * 1000.0

    yolo_lats, lm_lats, comb_lats, cpu_samples = [], [], [], []
    peak_rss = rss_after_both
    yolo_ok = True
    lm_ok = True

    proc.cpu_percent(None)
    for _ in range(cycles):
        tc0 = time.perf_counter()
        ty0 = time.perf_counter()
        y_arr = np.asarray(next(iter(req_yolo.infer({0: yolo_in}).values())), dtype=np.float32)
        ty_ms = (time.perf_counter() - ty0) * 1000.0

        tl0 = time.perf_counter()
        l_arr = np.asarray(next(iter(req_lm.infer({0: lm_in}).values())), dtype=np.float32)
        tl_ms = (time.perf_counter() - tl0) * 1000.0
        tc_ms = (time.perf_counter() - tc0) * 1000.0

        yolo_lats.append(ty_ms)
        lm_lats.append(tl_ms)
        comb_lats.append(tc_ms)
        cpu_samples.append(proc.cpu_percent(None))
        rss_now = proc.memory_info().rss / (1024 * 1024)
        if rss_now > peak_rss:
            peak_rss = rss_now
        if list(y_arr.shape) != [1, 5, 8400] or not np.all(np.isfinite(y_arr)):
            yolo_ok = False
        if list(l_arr.shape) != [1, 10, 1, 1] or not np.all(np.isfinite(l_arr)):
            lm_ok = False

    req_lm = c_lm = m_lm = req_yolo = c_yolo = m_yolo = core = None
    gc.collect()
    rss_after_close = proc.memory_info().rss / (1024 * 1024)
    avail_after_mb = psutil.virtual_memory().available / (1024 * 1024)

    result = {
        "stage": "5C.3_coresidency",
        "round": round_idx,
        "status": "PASS" if (yolo_ok and lm_ok) else "FAIL_OUTPUT",
        "yolo_device": yolo_dev,
        "yolo_precision": yolo_prec,
        "lm_device": lm_dev,
        "lm_precision": lm_prec,
        "yolo_compile_ms": round(yolo_compile_ms, 3),
        "lm_compile_ms": round(lm_compile_ms, 3),
        "warmup_ms": round(warmup_ms, 3),
        "cycles": cycles,
        "yolo_lats_ms": [round(x, 4) for x in yolo_lats],
        "lm_lats_ms": [round(x, 4) for x in lm_lats],
        "comb_lats_ms": [round(x, 4) for x in comb_lats],
        "yolo_mean_ms": round(float(np.mean(yolo_lats)), 4),
        "yolo_p95_ms": round(float(np.percentile(yolo_lats, 95)), 4),
        "lm_mean_ms": round(float(np.mean(lm_lats)), 4),
        "lm_p95_ms": round(float(np.percentile(lm_lats, 95)), 4),
        "comb_mean_ms": round(float(np.mean(comb_lats)), 4),
        "comb_p95_ms": round(float(np.percentile(comb_lats, 95)), 4),
        "cpu_mean_pct": round(float(np.mean(cpu_samples)), 2),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_yolo_mb": round(rss_after_yolo, 2),
        "rss_after_both_mb": round(rss_after_both, 2),
        "rss_peak_mb": round(peak_rss, 2),
        "rss_after_close_mb": round(rss_after_close, 2),
        "sys_avail_before_mb": round(avail_before_mb, 1),
        "sys_avail_after_mb": round(avail_after_mb, 1),
        "yolo_ok": yolo_ok,
        "lm_ok": lm_ok,
    }
    worker_json.write_text(json.dumps(result), encoding="utf-8")
    return 0


def _run_subprocess(args: list[str], out_json: Path, timeout_s: int = 180) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve())] + args + ["--worker-json", str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        return {
            "status": "CRASH",
            "returncode": proc.returncode,
            "hex_code": f"0x{proc.returncode & 0xFFFFFFFF:08X}",
            "stderr_tail": proc.stderr[-500:],
        }
    return json.loads(out_json.read_text(encoding="utf-8"))


def _aggregate_standalone(runs: list[dict]) -> dict:
    ok_runs = [r for r in runs if r.get("status") == "PASS"]
    if not ok_runs:
        return {"status": runs[0].get("status", "ERROR") if runs else "EMPTY", "runs": runs}
    all_lats = [x for r in ok_runs for x in r["latencies_ms"]]
    return {
        "status": "PASS",
        "rounds_passed": len(ok_runs),
        "rounds_total": len(runs),
        "execution_devices": ok_runs[-1]["execution_devices"],
        "actual_precision": ok_runs[-1]["actual_precision"],
        "output_shape": ok_runs[-1]["output_shape"],
        "all_finite": all(r["all_finite"] for r in ok_runs),
        "total_iters": len(all_lats),
        "compile_cold_ms": ok_runs[0]["compile_ms"],
        "compile_warm_mean_ms": round(float(np.mean([r["compile_ms"] for r in ok_runs[1:]])), 3) if len(ok_runs) > 1 else ok_runs[0]["compile_ms"],
        "warmup_mean_ms": round(float(np.mean([r["warmup_ms"] for r in ok_runs])), 3),
        "lat_mean_ms": round(float(np.mean(all_lats)), 4),
        "lat_median_ms": round(float(np.median(all_lats)), 4),
        "lat_p95_ms": round(float(np.percentile(all_lats, 95)), 4),
        "lat_max_ms": round(float(np.max(all_lats)), 4),
        "cpu_mean_pct": round(float(np.mean([r["cpu_mean_pct"] for r in ok_runs])), 2),
        "rss_before_mean_mb": round(float(np.mean([r["rss_before_mb"] for r in ok_runs])), 2),
        "rss_after_load_mean_mb": round(float(np.mean([r["rss_after_load_mb"] for r in ok_runs])), 2),
        "rss_peak_max_mb": round(float(np.max([r["rss_peak_mb"] for r in ok_runs])), 2),
        "rss_after_close_mean_mb": round(float(np.mean([r["rss_after_close_mb"] for r in ok_runs])), 2),
        "sys_avail_after_min_mb": round(float(np.min([r["sys_avail_after_mb"] for r in ok_runs])), 1),
    }


def _aggregate_coresidency(runs: list[dict]) -> dict:
    ok_runs = [r for r in runs if r.get("status") == "PASS"]
    if len(ok_runs) != len(runs):
        return {"status": "PARTIAL_OR_FAIL", "rounds_passed": len(ok_runs), "rounds_total": len(runs)}
    y_all = [x for r in ok_runs for x in r["yolo_lats_ms"]]
    l_all = [x for r in ok_runs for x in r["lm_lats_ms"]]
    c_all = [x for r in ok_runs for x in r["comb_lats_ms"]]
    return {
        "status": "PASS",
        "rounds_passed": len(ok_runs),
        "rounds_total": len(runs),
        "total_cycles": len(c_all),
        "yolo_device": ok_runs[-1]["yolo_device"],
        "yolo_precision": ok_runs[-1]["yolo_precision"],
        "lm_device": ok_runs[-1]["lm_device"],
        "lm_precision": ok_runs[-1]["lm_precision"],
        "yolo_mean_ms": round(float(np.mean(y_all)), 4),
        "yolo_p95_ms": round(float(np.percentile(y_all, 95)), 4),
        "lm_mean_ms": round(float(np.mean(l_all)), 4),
        "lm_p95_ms": round(float(np.percentile(l_all, 95)), 4),
        "comb_mean_ms": round(float(np.mean(c_all)), 4),
        "comb_p95_ms": round(float(np.percentile(c_all, 95)), 4),
        "cpu_mean_pct": round(float(np.mean([r["cpu_mean_pct"] for r in ok_runs])), 2),
        "rss_before_mean_mb": round(float(np.mean([r["rss_before_mb"] for r in ok_runs])), 2),
        "rss_after_yolo_mean_mb": round(float(np.mean([r["rss_after_yolo_mb"] for r in ok_runs])), 2),
        "rss_after_both_mean_mb": round(float(np.mean([r["rss_after_both_mb"] for r in ok_runs])), 2),
        "rss_peak_max_mb": round(float(np.max([r["rss_peak_mb"] for r in ok_runs])), 2),
        "rss_after_close_mean_mb": round(float(np.mean([r["rss_after_close_mb"] for r in ok_runs])), 2),
        "sys_avail_after_min_mb": round(float(np.min([r["sys_avail_after_mb"] for r in ok_runs])), 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["standalone", "consistency", "geometry", "coresidency"], default=None)
    ap.add_argument("--device-tag", default="ov_cpu_2t_fp32")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--include-gpu-diff", type=int, default=1)
    ap.add_argument("--worker-json", type=Path, default=None)
    ap.add_argument("--geom-csv", type=Path, default=OUT_DIR / "stage5c_geometry_30crops.csv")
    args = ap.parse_args()

    if args.worker == "standalone":
        return _standalone_worker(args.device_tag, args.round, args.warmup, args.iters, args.worker_json)
    if args.worker == "consistency":
        return _consistency_worker(args.worker_json)
    if args.worker == "geometry":
        return _geometry_worker(args.worker_json, args.geom_csv, args.include_gpu_diff)
    if args.worker == "coresidency":
        return _coresidency_worker(args.round, args.warmup, args.iters, args.worker_json)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = WORK_ROOT / "stage5c_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    xml_sha = _sha256(LM_XML)
    bin_sha = _sha256(LM_BIN)
    yolo_sha = _sha256(YOLO_PATH)
    assert xml_sha == EXPECTED_LM_XML_SHA256, f"XML SHA mismatch: {xml_sha}"
    assert bin_sha == EXPECTED_LM_BIN_SHA256, f"BIN SHA mismatch: {bin_sha}"
    assert yolo_sha == EXPECTED_YOLO_SHA256, f"YOLO SHA mismatch: {yolo_sha}"

    raw_rows = []
    standalone_runs: dict[str, list[dict]] = {"ov_cpu_2t_fp32": [], "ov_gpu_fp32": []}

    for dev_tag in ("ov_cpu_2t_fp32", "ov_gpu_fp32"):
        for r_idx in (1, 2, 3):
            wj = tmp_dir / f"standalone_{dev_tag}_r{r_idx}.json"
            res = _run_subprocess(
                ["--worker", "standalone", "--device-tag", dev_tag, "--round", str(r_idx), "--warmup", "10", "--iters", "50"],
                wj,
            )
            standalone_runs[dev_tag].append(res)
            raw_rows.append(
                {
                    "section": "5C.1_standalone",
                    "config": dev_tag,
                    "round": r_idx,
                    "status": res.get("status"),
                    "device": res.get("execution_devices", ""),
                    "precision": res.get("actual_precision", ""),
                    "compile_ms": res.get("compile_ms", ""),
                    "warmup_ms": res.get("warmup_ms", ""),
                    "lm_mean_ms": res.get("lat_mean_ms", ""),
                    "lm_p95_ms": res.get("lat_p95_ms", ""),
                    "yolo_mean_ms": "",
                    "yolo_p95_ms": "",
                    "comb_mean_ms": "",
                    "comb_p95_ms": "",
                    "cpu_mean_pct": res.get("cpu_mean_pct", ""),
                    "rss_before_mb": res.get("rss_before_mb", ""),
                    "rss_after_load_mb": res.get("rss_after_load_mb", ""),
                    "rss_peak_mb": res.get("rss_peak_mb", ""),
                    "rss_after_close_mb": res.get("rss_after_close_mb", ""),
                    "sys_avail_after_mb": res.get("sys_avail_after_mb", ""),
                    "note": res.get("error", ""),
                }
            )
            time.sleep(0.5)

    cpu_agg = _aggregate_standalone(standalone_runs["ov_cpu_2t_fp32"])
    gpu_agg = _aggregate_standalone(standalone_runs["ov_gpu_fp32"])

    cons_res = _run_subprocess(["--worker", "consistency"], tmp_dir / "consistency.json")

    geom_csv = OUT_DIR / "stage5c_geometry_30crops.csv"
    include_gpu = 1 if gpu_agg.get("status") == "PASS" else 0
    geom_res = _run_subprocess(
        ["--worker", "geometry", "--geom-csv", str(geom_csv), "--include-gpu-diff", str(include_gpu)],
        tmp_dir / "geometry.json",
    )

    coresidency_runs = []
    for r_idx in (1, 2, 3):
        wj = tmp_dir / f"coresidency_r{r_idx}.json"
        res = _run_subprocess(
            ["--worker", "coresidency", "--round", str(r_idx), "--warmup", "10", "--iters", "30"],
            wj,
            timeout_s=240,
        )
        coresidency_runs.append(res)
        raw_rows.append(
            {
                "section": "5C.3_coresidency_pattern_b",
                "config": "yolo_gpu_fp32+lm_cpu_2t_fp32",
                "round": r_idx,
                "status": res.get("status"),
                "device": f"{res.get('yolo_device', '')}+{res.get('lm_device', '')}",
                "precision": f"{res.get('yolo_precision', '')}+{res.get('lm_precision', '')}",
                "compile_ms": round(float(res.get("yolo_compile_ms", 0.0)) + float(res.get("lm_compile_ms", 0.0)), 3) if res.get("status") == "PASS" else "",
                "warmup_ms": res.get("warmup_ms", ""),
                "lm_mean_ms": res.get("lm_mean_ms", ""),
                "lm_p95_ms": res.get("lm_p95_ms", ""),
                "yolo_mean_ms": res.get("yolo_mean_ms", ""),
                "yolo_p95_ms": res.get("yolo_p95_ms", ""),
                "comb_mean_ms": res.get("comb_mean_ms", ""),
                "comb_p95_ms": res.get("comb_p95_ms", ""),
                "cpu_mean_pct": res.get("cpu_mean_pct", ""),
                "rss_before_mb": res.get("rss_before_mb", ""),
                "rss_after_load_mb": res.get("rss_after_both_mb", ""),
                "rss_peak_mb": res.get("rss_peak_mb", ""),
                "rss_after_close_mb": res.get("rss_after_close_mb", ""),
                "sys_avail_after_mb": res.get("sys_avail_after_mb", ""),
                "note": res.get("error", res.get("stderr_tail", "")),
            }
        )
        time.sleep(0.5)

    co_agg = _aggregate_coresidency(coresidency_runs)

    raw_csv = OUT_DIR / "stage5c_landmark_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    best_p95 = min(
        [x for x in (cpu_agg.get("lat_p95_ms"), gpu_agg.get("lat_p95_ms")) if isinstance(x, (int, float))],
        default=999.0,
    )
    l1_pass = (xml_sha == EXPECTED_LM_XML_SHA256) and (bin_sha == EXPECTED_LM_BIN_SHA256)
    l2_pass = (
        cpu_agg.get("output_shape") == [1, 10, 1, 1]
        and cpu_agg.get("all_finite") is True
        and geom_res.get("shape_ok_count") == 30
        and geom_res.get("finite_count") == 30
        and geom_res.get("in_range_0_1_count") == 30
    )
    l3_pass = (geom_res.get("anat_all_ok_count", 0) >= 27) and (geom_res.get("affine_ok_count", 0) == 30)
    l4_pass = best_p95 <= 5.0
    l5_pass = (co_agg.get("status") == "PASS") and (co_agg.get("rounds_passed") == 3) and (co_agg.get("sys_avail_after_min_mb", 0.0) >= 350.0)
    l6_pass = yolo_sha == EXPECTED_YOLO_SHA256

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "model": {
            "name": "landmarks-regression-retail-0009",
            "source_url": "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/landmarks-regression-retail-0009/FP32/",
            "license": "Apache License 2.0",
            "xml_bytes": LM_XML.stat().st_size,
            "xml_sha256": xml_sha,
            "bin_bytes": LM_BIN.stat().st_size,
            "bin_sha256": bin_sha,
            "yolov8_sha256": yolo_sha,
        },
        "stage5c1_standalone": {
            "ov_cpu_2t_fp32": cpu_agg,
            "ov_gpu_fp32": gpu_agg,
            "cpu_gpu_consistency_synthetic": cons_res,
        },
        "stage5c2_geometry_30crops": geom_res,
        "stage5c3_coresidency_pattern_b": co_agg,
        "gates": {
            "L1_provenance_license_sha256": "PASS" if l1_pass else "FAIL",
            "L2_tensor_contract_finiteness": "PASS" if l2_pass else "FAIL",
            "L3_geometry_order_affine_112": "PASS" if l3_pass else "FAIL",
            "L4_standalone_p95_le_5ms": "PASS" if l4_pass else "FAIL",
            "L5_coresidency_pattern_b_3_of_3": "PASS" if l5_pass else "FAIL",
            "L6_baseline_isolation_yolo_intact": "PASS" if l6_pass else "FAIL",
        },
    }

    summary_json = OUT_DIR / "stage5c_landmark_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
