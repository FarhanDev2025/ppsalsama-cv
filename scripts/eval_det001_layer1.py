"""DET-001 Layer 1 — Deterministic Synthetic Non-Biometric Negative Evaluation.

Evaluates false positive rate (FPR) on 30 deterministic 1920x1080 negative images
across 6 categories (all ground truth empty) and compares output consistency
between ONNX Runtime CPU 2t FP32 and OpenVINO GPU FP32 on identical inputs.

Precision, Recall, F1, and IoU are explicitly marked UNDEFINED because all
ground truth is empty (negative-only suite). Does NOT modify models, thresholds,
or server configuration.
"""
from datetime import datetime, timezone
import csv
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.vision import FaceDetector, decode, letterbox  # noqa: E402

MANIFEST = ROOT / "models" / "detector.json"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "det001_layer1"
SEED = 20261208
H, W = 1080, 1920


def build_negative_suite(seed=SEED):
    """Return list of (image_id, category, description, bgr_uint8_frame)."""
    rng = np.random.default_rng(seed)
    suite = []
    yy, xx = np.mgrid[0:H, 0:W]
    xn = xx / float(W - 1)
    yn = yy / float(H - 1)

    # 1. blank_solid (5)
    for name, val in [
        ("solid_black_0", 0),
        ("solid_dark_gray_40", 40),
        ("solid_mid_gray_128", 128),
        ("solid_light_gray_210", 210),
        ("solid_white_255", 255),
    ]:
        suite.append((name, "blank_solid", f"Uniform constant pixel={val}", np.full((H, W, 3), val, np.uint8)))

    # 2. lighting_extremes (5)
    suite.append(("light_very_dark_tint", "lighting_extremes", "Very dark tinted frame", np.full((H, W, 3), (18, 15, 12), np.uint8)))
    suite.append(("light_dim_warm", "lighting_extremes", "Dim warm tone", np.full((H, W, 3), (20, 28, 36), np.uint8)))
    suite.append(("light_overexposed", "lighting_extremes", "Overexposed bright frame", np.full((H, W, 3), (242, 245, 248), np.uint8)))
    dist = np.sqrt((xn - 0.5) ** 2 + (yn - 0.5) ** 2)
    vig = np.clip((1.0 - dist * 1.4) * 235, 5, 245).astype(np.uint8)
    suite.append(("light_vignette_center", "lighting_extremes", "Bright center vignette", np.repeat(vig[:, :, None], 3, axis=2)))
    inv_vig = np.clip((dist * 1.5) * 240, 5, 250).astype(np.uint8)
    suite.append(("light_inverse_vignette", "lighting_extremes", "Dark center bright edges", np.repeat(inv_vig[:, :, None], 3, axis=2)))

    # 3. lighting_gradients (5)
    gh = (xn * 255).astype(np.uint8)
    suite.append(("grad_horizontal", "lighting_gradients", "Horizontal linear gradient", np.repeat(gh[:, :, None], 3, axis=2)))
    gv = (yn * 255).astype(np.uint8)
    suite.append(("grad_vertical", "lighting_gradients", "Vertical linear gradient", np.repeat(gv[:, :, None], 3, axis=2)))
    gd = (((xn + yn) * 0.5) * 255).astype(np.uint8)
    suite.append(("grad_diagonal", "lighting_gradients", "Diagonal linear gradient", np.repeat(gd[:, :, None], 3, axis=2)))
    rad = np.clip((1.0 - np.sqrt((xn - 0.3) ** 2 + (yn - 0.35) ** 2) * 1.3) * 255, 0, 255).astype(np.uint8)
    suite.append(("grad_spotlight_offcenter", "lighting_gradients", "Off-center radial spotlight", np.repeat(rad[:, :, None], 3, axis=2)))
    wave = ((0.5 + 0.5 * np.sin(xn * 6 * np.pi) * np.cos(yn * 4 * np.pi)) * 255).astype(np.uint8)
    suite.append(("grad_sinusoidal_wave", "lighting_gradients", "2D sinusoidal lighting wave", np.repeat(wave[:, :, None], 3, axis=2)))

    # 4. geometric_patterns (5)
    cb32 = (((xx // 32) + (yy // 32)) % 2 * 255).astype(np.uint8)
    suite.append(("geom_checkerboard_32", "geometric_patterns", "32px checkerboard", np.repeat(cb32[:, :, None], 3, axis=2)))
    cb96 = (((xx // 96) + (yy // 96)) % 2 * 220 + 20).astype(np.uint8)
    suite.append(("geom_checkerboard_96", "geometric_patterns", "96px checkerboard", np.repeat(cb96[:, :, None], 3, axis=2)))

    ovals = np.full((H, W, 3), 210, np.uint8)
    for cx, cy, rx, ry, col in [
        (480, 540, 120, 160, (140, 165, 195)),
        (960, 540, 150, 200, (125, 150, 180)),
        (1440, 540, 90, 120, (160, 180, 205)),
    ]:
        cv2.ellipse(ovals, (cx, cy), (rx, ry), 0, 0, 360, col, -1)
        cv2.ellipse(ovals, (cx, cy), (rx, ry), 0, 0, 360, (60, 60, 60), 3)
    suite.append(("geom_skin_tone_ovals", "geometric_patterns", "Non-face geometric ovals stress test", ovals))

    grid = np.full((H, W, 3), 240, np.uint8)
    grid[::60, :, :] = 30
    grid[:, ::60, :] = 30
    suite.append(("geom_grid_lines", "geometric_patterns", "Regular 60px grid lines", grid))

    rects = np.full((H, W, 3), 120, np.uint8)
    for _ in range(35):
        x1, y1 = int(rng.integers(0, W - 200)), int(rng.integers(0, H - 200))
        x2, y2 = x1 + int(rng.integers(40, 260)), y1 + int(rng.integers(40, 260))
        col = tuple(int(c) for c in rng.integers(0, 256, size=3))
        cv2.rectangle(rects, (x1, y1), (min(x2, W - 1), min(y2, H - 1)), col, -1)
    suite.append(("geom_random_rectangles", "geometric_patterns", "Random colored rectangles", rects))

    # 5. background_textures_noise (5)
    suite.append(("tex_uniform_noise", "background_textures_noise", "Uniform random RGB noise", rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)))
    gnoise = np.clip(rng.normal(128.0, 42.0, size=(H, W, 3)), 0, 255).astype(np.uint8)
    suite.append(("tex_gaussian_noise", "background_textures_noise", "Gaussian noise mean=128 std=42", gnoise))
    sp = np.full((H, W, 3), 128, np.uint8)
    mask = rng.random((H, W))
    sp[mask < 0.08] = 0
    sp[mask > 0.92] = 255
    suite.append(("tex_salt_pepper", "background_textures_noise", "Salt and pepper noise 16%", sp))
    low_freq = cv2.resize(rng.integers(20, 235, size=(36, 64, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    suite.append(("tex_smooth_perlin_like", "background_textures_noise", "Smooth low-frequency background texture", low_freq))
    stripes = np.full((H, W, 3), 185, np.uint8)
    for y in range(0, H, 90):
        cv2.line(stripes, (0, y), (W, y), (110, 110, 110), 4)
        offset = 90 if (y // 90) % 2 else 0
        for x in range(offset, W, 180):
            cv2.line(stripes, (x, y), (x, min(H, y + 90)), (110, 110, 110), 4)
    suite.append(("tex_brick_wall", "background_textures_noise", "Synthetic brick wall pattern", stripes))

    # 6. contrast_variations (5)
    low_c = np.clip(120 + (low_freq.astype(np.float32) - 128.0) * 0.12, 0, 255).astype(np.uint8)
    suite.append(("contrast_very_low", "contrast_variations", "Very low contrast texture", low_c))
    hi_stripes = (((xx // 12) % 2) * 255).astype(np.uint8)
    suite.append(("contrast_high_vertical_bars", "contrast_variations", "High-contrast 12px vertical bars", np.repeat(hi_stripes[:, :, None], 3, axis=2)))
    moire = ((0.5 + 0.5 * np.sin(xx * 0.25) * np.sin(yy * 0.25 + xx * 0.03)) * 255).astype(np.uint8)
    suite.append(("contrast_moire_pattern", "contrast_variations", "High-contrast Moire interference", np.repeat(moire[:, :, None], 3, axis=2)))
    blocks = cv2.resize(rng.integers(0, 256, size=(18, 32, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    suite.append(("contrast_sharp_blocks", "contrast_variations", "High-contrast sharp color blocks", blocks))
    blobs = (cv2.GaussianBlur(rng.integers(0, 256, size=(H, W), dtype=np.uint8), (61, 61), 0) > 127).astype(np.uint8) * 255
    suite.append(("contrast_bimodal_blobs", "contrast_variations", "Bimodal black/white high-contrast blobs", np.repeat(blobs[:, :, None], 3, axis=2)))

    return suite


def infer_raw_and_dets(detector, frame):
    tensor, ratio, dx, dy = letterbox(frame, detector.size)
    if detector.actual_backend == "openvino_gpu_fp32":
        res = detector._ov_req.infer({0: tensor})
        raw = next(iter(res.values())).copy()
    else:
        raw = detector.session.run(None, {detector.input: tensor})[0].copy()
    dets = decode(raw, frame.shape, ratio, dx, dy, detector.confidence, detector.iou)
    return raw, dets


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suite = build_negative_suite(SEED)
    started_at = datetime.now(timezone.utc).isoformat()

    # Pass 1: ONNX Runtime CPU 2t FP32 (isolated from GPU model load)
    det_cpu = FaceDetector(MANIFEST, backend="onnxruntime_cpu")
    cpu_info = dict(det_cpu.info)
    cpu_results = {}
    for img_id, cat, desc, frame in suite:
        raw, dets = infer_raw_and_dets(det_cpu, frame)
        cpu_results[img_id] = (raw, dets)
    det_cpu.close()
    del det_cpu
    gc.collect()

    # Pass 2: OpenVINO GPU FP32 (isolated after CPU session released)
    det_gpu = FaceDetector(MANIFEST, backend="openvino_gpu_fp32")
    gpu_info = dict(det_gpu.info)
    if gpu_info.get("actual_backend") != "openvino_gpu_fp32" or gpu_info.get("fallback_active"):
        raise RuntimeError(f"Expected active OpenVINO GPU FP32 without fallback, got: {gpu_info}")
    gpu_results = {}
    for img_id, cat, desc, frame in suite:
        raw, dets = infer_raw_and_dets(det_gpu, frame)
        gpu_results[img_id] = (raw, dets)
    det_gpu.close()
    del det_gpu
    gc.collect()

    finished_at = datetime.now(timezone.utc).isoformat()

    # Compare & build raw rows
    raw_rows = []
    by_cat = {}
    for img_id, cat, desc, _ in suite:
        c_raw, c_dets = cpu_results[img_id]
        g_raw, g_dets = gpu_results[img_id]
        diff = np.abs(g_raw.astype(np.float64) - c_raw.astype(np.float64))
        max_all = float(np.max(diff))
        max_coord = float(np.max(diff[0, 0:4, :]))
        max_prob = float(np.max(diff[0, 4, :]))
        allclose_1e4 = bool(np.allclose(g_raw, c_raw, rtol=1e-4, atol=1e-4))
        allclose_1e3 = bool(np.allclose(g_raw, c_raw, rtol=1e-3, atol=1e-3))

        c_fp = len(c_dets)
        g_fp = len(g_dets)
        count_match = (c_fp == g_fp)
        status = "PASS" if (c_fp == 0 and g_fp == 0 and count_match) else "FAIL"

        row = {
            "image_id": img_id,
            "category": cat,
            "description": desc,
            "gt_count": 0,
            "cpu_fp_count": c_fp,
            "gpu_fp_count": g_fp,
            "cpu_max_conf": round(max((d.confidence for d in c_dets), default=0.0), 6),
            "gpu_max_conf": round(max((d.confidence for d in g_dets), default=0.0), 6),
            "count_match_cpu_gpu": count_match,
            "tensor_max_abs_diff_all": round(max_all, 6),
            "tensor_max_abs_diff_coord": round(max_coord, 6),
            "tensor_max_abs_diff_prob": round(max_prob, 6),
            "tensor_allclose_1e4": allclose_1e4,
            "tensor_allclose_1e3": allclose_1e3,
            "scenario_status": status,
        }
        raw_rows.append(row)
        by_cat.setdefault(cat, []).append(row)

    csv_path = OUT_DIR / "det001_layer1_raw.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    cat_summary = {}
    for cat, rows in by_cat.items():
        n = len(rows)
        c_fps = sum(r["cpu_fp_count"] for r in rows)
        g_fps = sum(r["gpu_fp_count"] for r in rows)
        c_img_fp = sum(1 for r in rows if r["cpu_fp_count"] > 0)
        g_img_fp = sum(1 for r in rows if r["gpu_fp_count"] > 0)
        cat_summary[cat] = {
            "images": n,
            "cpu_total_fp": c_fps,
            "gpu_total_fp": g_fps,
            "cpu_pct_images_with_fp": round(c_img_fp / n * 100.0, 2),
            "gpu_pct_images_with_fp": round(g_img_fp / n * 100.0, 2),
            "cpu_fp_per_image": round(c_fps / n, 4),
            "gpu_fp_per_image": round(g_fps / n, 4),
            "count_match_pct": round(sum(1 for r in rows if r["count_match_cpu_gpu"]) / n * 100.0, 2),
            "max_abs_diff_all": round(max(r["tensor_max_abs_diff_all"] for r in rows), 6),
            "max_abs_diff_prob": round(max(r["tensor_max_abs_diff_prob"] for r in rows), 6),
            "allclose_1e4_all": all(r["tensor_allclose_1e4"] for r in rows),
            "status": "PASS" if all(r["scenario_status"] == "PASS" for r in rows) else "FAIL",
        }

    total_n = len(raw_rows)
    total_c_fp = sum(r["cpu_fp_count"] for r in raw_rows)
    total_g_fp = sum(r["gpu_fp_count"] for r in raw_rows)
    total_c_img_fp = sum(1 for r in raw_rows if r["cpu_fp_count"] > 0)
    total_g_img_fp = sum(1 for r in raw_rows if r["gpu_fp_count"] > 0)

    summary = {
        "experiment": "DET-001 Layer 1 — Deterministic Synthetic Non-Biometric Negative Suite",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "seed": SEED,
        "frame_resolution": [W, H],
        "total_images": total_n,
        "categories_count": len(cat_summary),
        "ground_truth_policy": "All ground truth empty (0 faces per image); negative-only false-positive & backend consistency evaluation.",
        "undefined_metrics_notice": {
            "precision": "UNDEFINED (no positive ground truth; TP+FP=0 or TP=0)",
            "recall": "UNDEFINED (no positive ground truth; TP+FN=0)",
            "f1_score": "UNDEFINED (no positive ground truth)",
            "mean_iou": "UNDEFINED (no positive ground truth)",
        },
        "backends": {
            "cpu_reference": cpu_info,
            "gpu_optional": gpu_info,
        },
        "overall": {
            "cpu_total_fp": total_c_fp,
            "gpu_total_fp": total_g_fp,
            "cpu_images_with_fp": total_c_img_fp,
            "gpu_images_with_fp": total_g_img_fp,
            "cpu_pct_images_with_fp": round(total_c_img_fp / total_n * 100.0, 2),
            "gpu_pct_images_with_fp": round(total_g_img_fp / total_n * 100.0, 2),
            "cpu_fp_per_image": round(total_c_fp / total_n, 4),
            "gpu_fp_per_image": round(total_g_fp / total_n, 4),
            "cpu_gpu_count_match_pct": round(sum(1 for r in raw_rows if r["count_match_cpu_gpu"]) / total_n * 100.0, 2),
            "tensor_max_abs_diff_all": round(max(r["tensor_max_abs_diff_all"] for r in raw_rows), 6),
            "tensor_max_abs_diff_coord": round(max(r["tensor_max_abs_diff_coord"] for r in raw_rows), 6),
            "tensor_max_abs_diff_prob": round(max(r["tensor_max_abs_diff_prob"] for r in raw_rows), 6),
            "tensor_allclose_1e4_pct": round(sum(1 for r in raw_rows if r["tensor_allclose_1e4"]) / total_n * 100.0, 2),
            "tensor_allclose_1e3_pct": round(sum(1 for r in raw_rows if r["tensor_allclose_1e3"]) / total_n * 100.0, 2),
            "layer1_status": "PASS" if all(r["scenario_status"] == "PASS" for r in raw_rows) else "FAIL",
            "det001_overall_status": "OPEN (Layer 2 positive face detection evaluation NOT TESTED)",
        },
        "by_category": cat_summary,
        "artifacts": {
            "raw_csv": str(csv_path.relative_to(ROOT)),
            "summary_json": str((OUT_DIR / "det001_layer1_summary.json").relative_to(ROOT)),
        },
    }

    sum_path = OUT_DIR / "det001_layer1_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))
    print("\nBy category:")
    for cat, cs in cat_summary.items():
        print(f"  {cat:28s}: {cs['status']} | cpu_fp={cs['cpu_total_fp']} gpu_fp={cs['gpu_total_fp']} match={cs['count_match_pct']}% max_diff={cs['max_abs_diff_all']} max_prob_diff={cs['max_abs_diff_prob']}")


if __name__ == "__main__":
    main()
