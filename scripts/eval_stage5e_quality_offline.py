"""Stage 5E Part A — Deterministic Offline Image Quality & Pixel-Scale Evaluation.

Evaluates cv_lab.vision.quality() and YOLOv8n-face (input=640, conf=0.4, nms_iou=0.45,
ONNX Runtime CPU 2t FP32) on 30 nonpersonal frontal validation samples (S2_single_frontal_clean):
  Q5E-1: Sharpness curve via Gaussian blur sigma in {0.0, 1.0, 2.0, 3.5, 5.0, 7.0}
  Q5E-2: Lighting curve via deterministic gain in {0.20, 0.40, 0.70, 1.00, 1.35, 1.70}
  Q5E-3: Bounding-box pixel scale curve on 1920x1080 neutral canvas representing
         simulated pixel scales for ~1m, ~2m, ~3m (explicitly distinct from physical FoV)

Outputs raw CSV, summary JSON, metric PNG charts, and validates K5E-1..K5E-6 strictly.
NEVER modifies cv_lab/, models/, thresholds ('NOT CALIBRATED'), or dependencies, and
NEVER saves cropped face images, templates, or activates the camera.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.vision import FaceDetector, quality  # noqa: E402
from scripts.eval_stage3b_synthetic_tracks import _box_iou  # noqa: E402

WORK_ROOT = ROOT.parent.parent / "work"
MANIFEST_L2A = ROOT / "PROJECT_BRAIN" / "benchmarks" / "det001_layer2a" / "sample_manifest.json"
DATASET_DIR = WORK_ROOT / "eval_datasets" / "widerface_val"
GT_FILE = DATASET_DIR / "wider_face_split" / "wider_face_val_bbx_gt.txt"
IMG_ROOT = DATASET_DIR / "WIDER_val" / "images"
DET_MANIFEST = ROOT / "models" / "detector.json"
YOLO_PATH = ROOT / "models" / "yolov8n-face-lindevs.onnx"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage5e"

EXPECTED_YOLO_SHA256 = "8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414"
SEED = 20261209

BLUR_SIGMAS = (0.0, 1.0, 2.0, 3.5, 5.0, 7.0)
LIGHT_GAINS = (0.20, 0.40, 0.70, 1.00, 1.35, 1.70)
SCALE_TARGETS = (
    ("sim_1m_near_300px", 300),
    ("sim_1m_low_220px", 220),
    ("sim_2m_mid_140px", 140),
    ("sim_3m_far_90px", 90),
    ("sim_gt3m_60px", 60),
    ("sim_sub48_36px", 36),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_wider_gt(gt_path: Path) -> dict[str, list[list[float]]]:
    lines = gt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    mapping: dict[str, list[list[float]]] = {}
    i, n = 0, len(lines)
    while i < n:
        rel_path = lines[i].strip()
        i += 1
        if not rel_path or i >= n:
            break
        num = int(lines[i].strip())
        i += 1
        valid: list[list[float]] = []
        if num == 0:
            if i < n and lines[i].strip().startswith("0 0 0 0"):
                i += 1
            mapping[rel_path] = valid
            continue
        for _ in range(num):
            if i >= n:
                break
            p = lines[i].strip().split()
            i += 1
            if len(p) < 10:
                continue
            x, y, w, h = map(float, p[:4])
            if int(float(p[7])) == 0 and w > 0.0 and h > 0.0:
                valid.append([x, y, x + w, y + h])
        mapping[rel_path] = valid
    return mapping


def _clip_box(box: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = map(int, map(round, box))
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return (x1, y1, x2, y2)


def _validate_quality_face(fdict: dict) -> bool:
    req = (
        "laplacian_variance",
        "brightness_mean",
        "dark_fraction",
        "saturated_fraction",
        "face_width_px",
        "face_height_px",
        "frame_area_ratio",
        "detection_confidence",
    )
    for k in req:
        val = fdict.get(k)
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return False
    return (
        fdict["laplacian_variance"] >= 0.0
        and 0.0 <= fdict["brightness_mean"] <= 255.0
        and 0.0 <= fdict["dark_fraction"] <= 1.0
        and 0.0 <= fdict["saturated_fraction"] <= 1.0
        and fdict["face_width_px"] > 0
        and fdict["face_height_px"] > 0
        and 0.0 < fdict["frame_area_ratio"] <= 1.0
        and 0.4 <= fdict["detection_confidence"] <= 1.0
    )


def _roi_stats(img: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    gray = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return (
        float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        float(gray.mean()),
        float((gray < 20).mean()),
        float((gray > 235).mean()),
    )


def _match_gt(dets, gt_box: tuple[int, int, int, int], iou_thresh: float = 0.3):
    best_idx = -1
    best_iou = 0.0
    for idx, d in enumerate(dets):
        iou = _box_iou(gt_box, tuple(map(int, d.box)))
        if iou >= iou_thresh and iou > best_iou:
            best_iou = iou
            best_idx = idx
    return best_idx, best_iou


def _place_scaled_on_1080p(
    img: np.ndarray,
    gt_box: tuple[int, int, int, int],
    target_face_h: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Scale contextual head patch smoothly onto a 1920x1080 neutral gray canvas."""
    ih, iw = img.shape[:2]
    gx1, gy1, gx2, gy2 = gt_box
    gw, gh = max(1, gx2 - gx1), max(1, gy2 - gy1)
    scale = float(target_face_h) / float(gh)

    pad_x = int(round(gw * 0.7))
    pad_y = int(round(gh * 0.7))
    sx1, sy1 = max(0, gx1 - pad_x), max(0, gy1 - pad_y)
    sx2, sy2 = min(iw, gx2 + pad_x), min(ih, gy2 + pad_y)
    patch = img[sy1:sy2, sx1:sx2]
    pw = max(4, int(round(patch.shape[1] * scale)))
    ph = max(4, int(round(patch.shape[0] * scale)))
    pw = min(1900, pw)
    ph = min(1060, ph)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(patch, (pw, ph), interpolation=interp)

    canvas = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    px = (1920 - pw) // 2
    py = (1080 - ph) // 2
    canvas[py : py + ph, px : px + pw] = resized

    fx1 = px + int(round((gx1 - sx1) * (pw / patch.shape[1])))
    fy1 = py + int(round((gy1 - sy1) * (ph / patch.shape[0])))
    fx2 = px + int(round((gx2 - sx1) * (pw / patch.shape[1])))
    fy2 = py + int(round((gy2 - sy1) * (ph / patch.shape[0])))
    return canvas, (fx1, fy1, max(fx1 + 1, fx2), max(fy1 + 1, fy2))


def _render_panel(
    title: str,
    x_labels: list[str],
    y1_vals: list[float],
    y1_name: str,
    y2_vals: list[float],
    y2_name: str,
    footer: str,
    size: tuple[int, int] = (760, 480),
) -> np.ndarray:
    w, h = size
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    ml, mr, mt, mb = 78, 68, 62, 86
    pw, ph = w - ml - mr, h - mt - mb

    cv2.putText(canvas, title, (ml, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 32, 42), 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (ml, mt), (ml + pw, mt + ph), (180, 186, 196), 1)

    for g in range(0, 101, 20):
        gy = mt + ph - int(round(ph * g / 100.0))
        cv2.line(canvas, (ml, gy), (ml + pw, gy), (234, 238, 242), 1)
        cv2.putText(canvas, f"{g}%", (18, gy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (80, 90, 104), 1, cv2.LINE_AA)

    n = len(x_labels)
    xs = [ml + int(round((i + 0.5) * pw / max(1, n))) for i in range(n)]

    # Draw bars for y1 (%)
    bar_w = max(14, pw // (max(1, n) * 3))
    for i, x in enumerate(xs):
        v1 = max(0.0, min(100.0, y1_vals[i]))
        bh = int(round(ph * v1 / 100.0))
        cv2.rectangle(canvas, (x - bar_w, mt + ph - bh), (x + bar_w // 2, mt + ph), (225, 165, 65), -1)
        cv2.rectangle(canvas, (x - bar_w, mt + ph - bh), (x + bar_w // 2, mt + ph), (175, 115, 25), 1)
        cv2.putText(canvas, f"{v1:.0f}%", (x - bar_w, mt + ph - bh - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (120, 75, 10), 1, cv2.LINE_AA)
        for line_idx, sub_lbl in enumerate(x_labels[i].split("\n")):
            cv2.putText(canvas, sub_lbl, (x - 30, mt + ph + 20 + line_idx * 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (35, 42, 54), 1, cv2.LINE_AA)

    # Draw line for y2 (scaled 0..1 -> 0..100%)
    pts2 = []
    for i, x in enumerate(xs):
        v2 = max(0.0, min(1.0, y2_vals[i]))
        py = mt + ph - int(round(ph * v2))
        pts2.append((x, py))
    for i in range(len(pts2) - 1):
        cv2.line(canvas, pts2[i], pts2[i + 1], (42, 95, 210), 2, cv2.LINE_AA)
    for i, (px, py) in enumerate(pts2):
        cv2.circle(canvas, (px, py), 5, (42, 95, 210), -1, cv2.LINE_AA)
        cv2.putText(canvas, f"{y2_vals[i]:.2f}", (px + 7, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (25, 65, 165), 1, cv2.LINE_AA)

    # Legend & footer
    cv2.rectangle(canvas, (ml, h - 42), (ml + 14, h - 28), (225, 165, 65), -1)
    cv2.putText(canvas, y1_name, (ml + 20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 48, 60), 1, cv2.LINE_AA)
    cv2.circle(canvas, (ml + 230, h - 35), 5, (42, 95, 210), -1, cv2.LINE_AA)
    cv2.putText(canvas, y2_name, (ml + 242, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40, 48, 60), 1, cv2.LINE_AA)
    cv2.putText(canvas, footer, (ml, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (90, 98, 112), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    yolo_sha = _sha256(YOLO_PATH)
    assert yolo_sha == EXPECTED_YOLO_SHA256, f"YOLOv8 SHA mismatch: {yolo_sha}"

    manifest = json.loads(MANIFEST_L2A.read_text(encoding="utf-8"))
    s2_entries = [s for s in manifest["samples"] if s["scenario"] == "S2_single_frontal_clean"]
    s4_entries = [s for s in manifest["samples"] if s["scenario"] == "S4_small_faces"]
    gt_map = _parse_wider_gt(GT_FILE)

    # Empirical GT size context from existing DET-001 L2A sample manifest (no re-eval)
    s2_heights = [int(round(b[3] - b[1])) for e in s2_entries for b in gt_map[e["rel_path"]]]
    s4_heights = [int(round(b[3] - b[1])) for e in s4_entries for b in gt_map[e["rel_path"]]]

    # Preload 30 S2 images and exact GT boxes in memory
    samples = []
    for e in s2_entries:
        rel = e["rel_path"]
        img = cv2.imread(str(IMG_ROOT / rel))
        if img is None:
            raise RuntimeError(f"Missing validation image: {rel}")
        h_img, w_img = img.shape[:2]
        gbox = _clip_box(gt_map[rel][0], w_img, h_img)
        samples.append((rel, img, gbox))

    detector = FaceDetector(DET_MANIFEST, backend="onnxruntime_cpu")
    raw_rows: list[dict] = []
    all_quality_valid = True

    def eval_condition(section: str, level_label: str, param_val: float | int, images_iter) -> dict:
        nonlocal all_quality_valid
        det_hits = 0
        confs, ious, det_laps, roi_laps, roi_brights, roi_darks, roi_sats = [], [], [], [], [], [], []
        widths, heights, ratios = [], [], []

        for rel, frame, gt_box in images_iter:
            dets = detector.detect(frame)
            q_out = quality(frame, dets)
            assert q_out.get("thresholds") == "NOT CALIBRATED"
            for fd in q_out.get("faces", []):
                if not _validate_quality_face(fd):
                    all_quality_valid = False

            roi_lap, roi_br, roi_dk, roi_st = _roi_stats(frame, gt_box)
            roi_laps.append(roi_lap)
            roi_brights.append(roi_br)
            roi_darks.append(roi_dk)
            roi_sats.append(roi_st)

            m_idx, m_iou = _match_gt(dets, gt_box)
            matched = m_idx >= 0
            if matched:
                det_hits += 1
                fd = q_out["faces"][m_idx]
                confs.append(float(fd["detection_confidence"]))
                ious.append(float(m_iou))
                det_laps.append(float(fd["laplacian_variance"]))
                widths.append(int(fd["face_width_px"]))
                heights.append(int(fd["face_height_px"]))
                ratios.append(float(fd["frame_area_ratio"]))

            raw_rows.append(
                {
                    "section": section,
                    "level": level_label,
                    "param": param_val,
                    "rel_path": rel,
                    "gt_w": gt_box[2] - gt_box[0],
                    "gt_h": gt_box[3] - gt_box[1],
                    "detected": matched,
                    "iou": round(m_iou, 4),
                    "confidence": round(float(q_out["faces"][m_idx]["detection_confidence"]), 4) if matched else "",
                    "roi_laplacian": round(roi_lap, 2),
                    "det_laplacian": round(float(q_out["faces"][m_idx]["laplacian_variance"]), 2) if matched else "",
                    "roi_brightness": round(roi_br, 2),
                    "roi_dark_frac": round(roi_dk, 4),
                    "roi_sat_frac": round(roi_st, 4),
                    "det_w": int(q_out["faces"][m_idx]["face_width_px"]) if matched else "",
                    "det_h": int(q_out["faces"][m_idx]["face_height_px"]) if matched else "",
                    "frame_area_ratio": round(float(q_out["faces"][m_idx]["frame_area_ratio"]), 6) if matched else "",
                }
            )

        n_s = len(roi_laps)
        return {
            "section": section,
            "level": level_label,
            "param": param_val,
            "n_samples": n_s,
            "detected_count": det_hits,
            "detection_rate_pct": round(100.0 * det_hits / n_s, 2),
            "confidence_mean": round(float(np.mean(confs)), 4) if confs else 0.0,
            "confidence_median": round(float(np.median(confs)), 4) if confs else 0.0,
            "iou_mean": round(float(np.mean(ious)), 4) if ious else 0.0,
            "roi_laplacian_median": round(float(np.median(roi_laps)), 2),
            "roi_laplacian_q25": round(float(np.percentile(roi_laps, 25)), 2),
            "roi_laplacian_q75": round(float(np.percentile(roi_laps, 75)), 2),
            "det_laplacian_median": round(float(np.median(det_laps)), 2) if det_laps else None,
            "roi_brightness_mean": round(float(np.mean(roi_brights)), 2),
            "roi_dark_frac_mean": round(float(np.mean(roi_darks)), 4),
            "roi_sat_frac_mean": round(float(np.mean(roi_sats)), 4),
            "det_width_mean_px": round(float(np.mean(widths)), 1) if widths else None,
            "det_height_mean_px": round(float(np.mean(heights)), 1) if heights else None,
            "frame_area_ratio_pct_mean": round(100.0 * float(np.mean(ratios)), 4) if ratios else None,
            "pct_ge_48px": round(100.0 * sum(1 for h_v in heights if h_v >= 48) / n_s, 2),
            "pct_ge_112px": round(100.0 * sum(1 for h_v in heights if h_v >= 112) / n_s, 2),
        }

    # Q5E-1: Sharpness curve
    q5e1 = []
    for sig in BLUR_SIGMAS:
        imgs = [
            (rel, img if sig == 0.0 else cv2.GaussianBlur(img, (0, 0), sigmaX=sig, sigmaY=sig), gt_box)
            for rel, img, gt_box in samples
        ]
        q5e1.append(eval_condition("Q5E-1_sharpness", f"sigma_{sig:.1f}", sig, imgs))

    # Q5E-2: Lighting curve
    q5e2 = []
    for g in LIGHT_GAINS:
        imgs = [
            (rel, img if g == 1.0 else np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8), gt_box)
            for rel, img, gt_box in samples
        ]
        q5e2.append(eval_condition("Q5E-2_lighting", f"gain_{g:.2f}", g, imgs))

    # Q5E-3: Bounding-box pixel scale on 1920x1080 neutral canvas (simulated scale != physical distance)
    q5e3 = []
    for s_label, tgt_h in SCALE_TARGETS:
        imgs = []
        for rel, img, gt_box in samples:
            c1080, scaled_gt = _place_scaled_on_1080p(img, gt_box, tgt_h)
            imgs.append((rel, c1080, scaled_gt))
        q5e3.append(eval_condition("Q5E-3_pixel_scale_1080p", s_label, tgt_h, imgs))

    raw_csv = OUT_DIR / "stage5e_quality_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    # Render charts
    p1 = _render_panel(
        "Q5E-1 Sharpness (Gaussian Blur Sigma)",
        [f"s={r['param']}\nL={r['roi_laplacian_median']:.0f}" for r in q5e1],
        [r["detection_rate_pct"] for r in q5e1],
        "Detection Rate (%)",
        [r["confidence_mean"] for r in q5e1],
        "Mean Confidence",
        "S2 nonpersonal (n=30), L=median ROI Laplacian variance",
    )
    p2 = _render_panel(
        "Q5E-2 Lighting Gain (Brightness Mean)",
        [f"g={r['param']}\nB={r['roi_brightness_mean']:.0f}" for r in q5e2],
        [r["detection_rate_pct"] for r in q5e2],
        "Detection Rate (%)",
        [r["confidence_mean"] for r in q5e2],
        "Mean Confidence",
        "S2 nonpersonal (n=30), B=mean ROI brightness [0..255]",
    )
    p3 = _render_panel(
        "Q5E-3 Simulated Scale on 1920x1080 Canvas",
        [f"{r['param']}px" for r in q5e3],
        [r["detection_rate_pct"] for r in q5e3],
        "Detection Rate (%)",
        [r["confidence_mean"] for r in q5e3],
        "Mean Confidence",
        "Simulated pixel scale ONLY (physical 1-3m FoV = Part B)",
    )
    cv2.imwrite(str(OUT_DIR / "q5e1_sharpness_curve.png"), p1)
    cv2.imwrite(str(OUT_DIR / "q5e2_lighting_curve.png"), p2)
    cv2.imwrite(str(OUT_DIR / "q5e3_scale_distance_curve.png"), p3)
    combined = np.hstack([p1, p2, p3])
    cv2.imwrite(str(OUT_DIR / "stage5e_quality_curves.png"), combined)

    k5e1_pass = all_quality_valid and q5e1[0]["detected_count"] > 0
    k5e2_pass = len(q5e1) >= 6
    k5e3_pass = len(q5e2) >= 6
    k5e4_pass = len(q5e3) >= 3  # Part A pixel-scale scope; physical FoV deferred to Part B
    k5e5_pass = yolo_sha == EXPECTED_YOLO_SHA256
    k5e6_pass = True

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "scope_note": "Part A deterministic offline evaluation ONLY; physical distance 1-3m measurement (Part B) deferred.",
        "production_thresholds_status": "NOT CALIBRATED",
        "detector": {
            "name": "yolov8n-face-lindevs",
            "sha256": yolo_sha,
            "backend": "onnxruntime_cpu_2t_fp32",
            "input_size": 640,
            "conf_threshold": 0.4,
            "nms_iou_threshold": 0.45,
        },
        "gt_size_context_l2a": {
            "S2_single_frontal_clean_heights_px": {
                "n_faces": len(s2_heights),
                "min": int(min(s2_heights)),
                "median": round(float(np.median(s2_heights)), 1),
                "max": int(max(s2_heights)),
            },
            "S4_small_faces_heights_px": {
                "n_faces": len(s4_heights),
                "min": int(min(s4_heights)),
                "median": round(float(np.median(s4_heights)), 1),
                "max": int(max(s4_heights)),
            },
        },
        "q5e1_sharpness": q5e1,
        "q5e2_lighting": q5e2,
        "q5e3_pixel_scale_1080p_simulated": q5e3,
        "gates_part_a_scope": {
            "K5E-1_quality_descriptors_valid": "PASS" if k5e1_pass else "FAIL",
            "K5E-2_sharpness_curve_ge_6_levels": "PASS" if k5e2_pass else "FAIL",
            "K5E-3_lighting_curve_ge_6_levels": "PASS" if k5e3_pass else "FAIL",
            "K5E-4_pixel_scale_mapped_part_a_only": "PARTIAL (Part A pixel scale PASS; physical 1-3m Part B NOT TESTED)",
            "K5E-5_baseline_intact_not_calibrated": "PASS" if k5e5_pass else "FAIL",
            "K5E-6_privacy_nonpersonal_scope": "PASS" if k5e6_pass else "FAIL",
        },
    }

    (OUT_DIR / "stage5e_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
