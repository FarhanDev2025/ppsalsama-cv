"""DET-001 Layer 2A — Annotated Positive Face Detection Evaluation (WIDER FACE val).

Evaluates YOLOv8n-face (input=640, conf=0.4, nms_iou=0.45) on 150 deterministic
stratified samples (5 scenarios x 30 unique images, seed=20261208) from the
official WIDER FACE validation split stored locally outside Git.

Compares ONNX Runtime CPU 2t FP32 vs OpenVINO GPU FP32 on identical inputs.
Does NOT store photos, embeddings, identities, or attendance records, and does
NOT perform threshold calibration or modify server configuration.
"""
from datetime import datetime, timezone
import csv
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv_lab.vision import FaceDetector  # noqa: E402

MANIFEST = ROOT / "models" / "detector.json"
DATASET_DIR = ROOT.parent.parent / "work" / "eval_datasets" / "widerface_val"
GT_FILE = DATASET_DIR / "wider_face_split" / "wider_face_val_bbx_gt.txt"
IMG_ROOT = DATASET_DIR / "WIDER_val" / "images"
OUT_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "det001_layer2a"

SEED = 20261208
PER_SCENARIO = 30
SCENARIOS = (
    "S2_single_frontal_clean",
    "S3_illumination_extreme",
    "S4_small_faces",
    "S5_occlusion_and_pose",
    "S6_multi_face",
)


def parse_wider_val_gt(gt_path):
    """Parse wider_face_val_bbx_gt.txt into list of records sorted by rel_path."""
    lines = [ln.strip() for ln in Path(gt_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = []
    i = 0
    n = len(lines)
    while i < n:
        rel_path = lines[i]
        i += 1
        count = int(lines[i])
        i += 1
        valid_faces = []
        invalid_faces = []
        if count == 0:
            # WIDER FACE format has one dummy '0 0 0 0 ...' line when count == 0
            if i < n and not lines[i].endswith(".jpg"):
                i += 1
        else:
            for _ in range(count):
                parts = list(map(int, lines[i].split()))
                i += 1
                x, y, w, h = parts[0], parts[1], parts[2], parts[3]
                blur, expr, illum, invalid, occl, pose = parts[4:10]
                if w < 1 or h < 1:
                    continue
                rec = {
                    "box": [float(x), float(y), float(x + w), float(y + h)],
                    "w": w, "h": h,
                    "blur": blur, "expression": expr, "illumination": illum,
                    "invalid": invalid, "occlusion": occl, "pose": pose,
                }
                if invalid == 1:
                    invalid_faces.append(rec)
                else:
                    valid_faces.append(rec)
        records.append({
            "rel_path": rel_path,
            "valid_faces": valid_faces,
            "invalid_faces": invalid_faces,
        })
    records.sort(key=lambda r: r["rel_path"])
    return records


def select_stratified_samples(records, seed=SEED, per_scenario=PER_SCENARIO):
    """Deterministic non-overlapping stratified sampling across 5 scenarios."""
    rng = np.random.default_rng(seed)
    used = set()
    selected = []

    def pick(scenario_name, predicate):
        candidates = [r for r in records if r["rel_path"] not in used and predicate(r)]
        if len(candidates) < per_scenario:
            raise RuntimeError(f"Scenario {scenario_name} only has {len(candidates)} candidates (< {per_scenario})")
        idx = sorted(rng.choice(len(candidates), size=per_scenario, replace=False).tolist())
        for k in idx:
            r = candidates[k]
            used.add(r["rel_path"])
            selected.append((scenario_name, r))

    # Priority order: most specific first so clean/illumination pools aren't depleted
    pick(
        "S2_single_frontal_clean",
        lambda r: (
            len(r["valid_faces"]) == 1
            and len(r["invalid_faces"]) == 0
            and r["valid_faces"][0]["pose"] == 0
            and r["valid_faces"][0]["illumination"] == 0
            and r["valid_faces"][0]["occlusion"] == 0
            and r["valid_faces"][0]["blur"] == 0
            and min(r["valid_faces"][0]["w"], r["valid_faces"][0]["h"]) >= 48
        ),
    )
    pick(
        "S3_illumination_extreme",
        lambda r: (
            1 <= len(r["valid_faces"]) <= 10
            and any(f["illumination"] == 1 for f in r["valid_faces"])
        ),
    )
    pick(
        "S4_small_faces",
        lambda r: (
            1 <= len(r["valid_faces"]) <= 5
            and any(16 <= min(f["w"], f["h"]) < 48 for f in r["valid_faces"])
        ),
    )
    pick(
        "S5_occlusion_and_pose",
        lambda r: (
            1 <= len(r["valid_faces"]) <= 10
            and any(f["occlusion"] in (1, 2) or f["pose"] == 1 for f in r["valid_faces"])
        ),
    )
    pick(
        "S6_multi_face",
        lambda r: 3 <= len(r["valid_faces"]) <= 15,
    )
    return selected


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_one_to_one(dets, valid_gt_boxes, invalid_gt_boxes, iou_thresh):
    """Greedy 1-to-1 matching sorted by descending detection confidence.

    Invalid WIDER FACE annotations (invalid==1) are treated as ignore regions:
    an unmatched detection overlapping an ignore box with IoU >= iou_thresh is
    counted in ignored_on_invalid rather than penalized as FP.
    """
    sorted_dets = sorted(dets, key=lambda d: d.confidence, reverse=True)
    matched_gt = set()
    tp_ious = []
    fp = 0
    ignored = 0

    for d in sorted_dets:
        best_iou = 0.0
        best_idx = -1
        for gi, gbox in enumerate(valid_gt_boxes):
            if gi in matched_gt:
                continue
            iou = box_iou(d.box, gbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = gi
        if best_idx >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_idx)
            tp_ious.append(best_iou)
        else:
            # Check ignore regions (invalid==1)
            if any(box_iou(d.box, ibox) >= iou_thresh for ibox in invalid_gt_boxes):
                ignored += 1
            else:
                fp += 1

    tp = len(matched_gt)
    fn = len(valid_gt_boxes) - tp
    return tp, fp, fn, ignored, tp_ious


def match_cpu_gpu(cpu_dets, gpu_dets):
    """1-to-1 box-to-box matching between CPU and GPU detections on identical image."""
    c_sorted = sorted(cpu_dets, key=lambda d: d.confidence, reverse=True)
    g_sorted = sorted(gpu_dets, key=lambda d: d.confidence, reverse=True)
    used_g = set()
    ious = []
    conf_diffs = []
    for cd in c_sorted:
        best_iou = -1.0
        best_j = -1
        for j, gd in enumerate(g_sorted):
            if j in used_g:
                continue
            iou = box_iou(cd.box, gd.box)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= 0.5:
            used_g.add(best_j)
            ious.append(best_iou)
            conf_diffs.append(abs(cd.confidence - g_sorted[best_j].confidence))
    return ious, conf_diffs


def compute_prf(tp, fp, fn, ious):
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    mean_iou = float(np.mean(ious)) if ious else None
    med_iou = float(np.median(ious)) if ious else None
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "mean_iou": round(mean_iou, 4) if mean_iou is not None else None,
        "median_iou": round(med_iou, 4) if med_iou is not None else None,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = parse_wider_val_gt(GT_FILE)
    selected = select_stratified_samples(records, seed=SEED, per_scenario=PER_SCENARIO)

    # Save reproducible sample manifest (no images, only relative paths & counts)
    manifest_payload = {
        "dataset": "WIDER FACE official validation split (val)",
        "license": "CC BY-NC-ND 4.0 (non-commercial research; stored locally outside Git)",
        "seed": SEED,
        "total_val_images_parsed": len(records),
        "selected_images": len(selected),
        "per_scenario": PER_SCENARIO,
        "invalid_annotation_policy": "WIDER FACE invalid==1 faces are excluded from valid GT and treated as ignore regions (unmatched detections overlapping invalid==1 at IoU>=threshold are logged in ignored_on_invalid rather than penalized as FP).",
        "samples": [
            {
                "scenario": sc,
                "rel_path": r["rel_path"],
                "valid_gt_count": len(r["valid_faces"]),
                "invalid_gt_count": len(r["invalid_faces"]),
            }
            for sc, r in selected
        ],
    }
    manifest_path = OUT_DIR / "sample_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    started_at = datetime.now(timezone.utc).isoformat()

    # Pass 1: ONNX Runtime CPU 2t FP32
    det_cpu = FaceDetector(MANIFEST, backend="onnxruntime_cpu")
    cpu_info = dict(det_cpu.info)
    cpu_dets_map = {}
    for sc, r in selected:
        img = cv2.imread(str(IMG_ROOT / r["rel_path"]))
        if img is None:
            raise RuntimeError(f"Failed to read image: {r['rel_path']}")
        cpu_dets_map[r["rel_path"]] = det_cpu.detect(img)
    det_cpu.close()
    del det_cpu
    gc.collect()

    # Pass 2: OpenVINO GPU FP32
    det_gpu = FaceDetector(MANIFEST, backend="openvino_gpu_fp32")
    gpu_info = dict(det_gpu.info)
    if gpu_info.get("actual_backend") != "openvino_gpu_fp32" or gpu_info.get("fallback_active"):
        raise RuntimeError(f"Expected active OpenVINO GPU FP32 without fallback, got: {gpu_info}")
    gpu_dets_map = {}
    for sc, r in selected:
        img = cv2.imread(str(IMG_ROOT / r["rel_path"]))
        gpu_dets_map[r["rel_path"]] = det_gpu.detect(img)
    det_gpu.close()
    del det_gpu
    gc.collect()

    finished_at = datetime.now(timezone.utc).isoformat()

    # Aggregate results for IoU 0.50 and 0.75
    raw_rows = []
    agg = {
        b: {
            t: {
                "all": {"tp": 0, "fp": 0, "fn": 0, "ign": 0, "ious": []},
                "by_sc": {sc: {"tp": 0, "fp": 0, "fn": 0, "ign": 0, "ious": []} for sc in SCENARIOS},
            }
            for t in (0.50, 0.75)
        }
        for b in ("cpu", "gpu")
    }
    cg_all_ious, cg_all_cdiffs = [], []
    cg_exact_matches = 0
    cg_by_sc = {sc: {"matches": 0, "n": 0, "ious": [], "cdiffs": []} for sc in SCENARIOS}

    for sc, r in selected:
        rp = r["rel_path"]
        v_boxes = [f["box"] for f in r["valid_faces"]]
        inv_boxes = [f["box"] for f in r["invalid_faces"]]
        c_dets = cpu_dets_map[rp]
        g_dets = gpu_dets_map[rp]

        exact = (len(c_dets) == len(g_dets))
        if exact:
            cg_exact_matches += 1
        cg_by_sc[sc]["n"] += 1
        if exact:
            cg_by_sc[sc]["matches"] += 1
        p_ious, p_cdiffs = match_cpu_gpu(c_dets, g_dets)
        cg_all_ious.extend(p_ious)
        cg_all_cdiffs.extend(p_cdiffs)
        cg_by_sc[sc]["ious"].extend(p_ious)
        cg_by_sc[sc]["cdiffs"].extend(p_cdiffs)

        row = {
            "scenario": sc,
            "rel_path": rp,
            "valid_gt_count": len(v_boxes),
            "invalid_gt_count": len(inv_boxes),
            "cpu_pred_count": len(c_dets),
            "gpu_pred_count": len(g_dets),
            "exact_count_match": exact,
            "cg_mean_box_iou": round(float(np.mean(p_ious)), 6) if p_ious else "",
            "cg_max_conf_diff": round(float(np.max(p_cdiffs)), 6) if p_cdiffs else "",
        }

        for b_name, dets in (("cpu", c_dets), ("gpu", g_dets)):
            for thr in (0.50, 0.75):
                tp, fp, fn, ign, ious = match_one_to_one(dets, v_boxes, inv_boxes, thr)
                for bucket in (agg[b_name][thr]["all"], agg[b_name][thr]["by_sc"][sc]):
                    bucket["tp"] += tp
                    bucket["fp"] += fp
                    bucket["fn"] += fn
                    bucket["ign"] += ign
                    bucket["ious"].extend(ious)
                t_key = "50" if thr == 0.50 else "75"
                row[f"{b_name}_tp_{t_key}"] = tp
                row[f"{b_name}_fp_{t_key}"] = fp
                row[f"{b_name}_fn_{t_key}"] = fn
                row[f"{b_name}_ign_{t_key}"] = ign
        raw_rows.append(row)

    csv_path = OUT_DIR / "det001_layer2a_raw.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    def format_eval(b_name, thr):
        a = agg[b_name][thr]["all"]
        res_all = compute_prf(a["tp"], a["fp"], a["fn"], a["ious"])
        res_all["ignored_on_invalid"] = a["ign"]
        by_sc = {}
        for sc in SCENARIOS:
            s = agg[b_name][thr]["by_sc"][sc]
            d = compute_prf(s["tp"], s["fp"], s["fn"], s["ious"])
            d["ignored_on_invalid"] = s["ign"]
            by_sc[sc] = d
        return {"aggregate": res_all, "by_scenario": by_sc}

    cpu_50 = format_eval("cpu", 0.50)
    gpu_50 = format_eval("gpu", 0.50)
    cpu_75 = format_eval("cpu", 0.75)
    gpu_75 = format_eval("gpu", 0.75)

    consistency = {
        "exact_face_count_match_pct": round(cg_exact_matches / len(selected) * 100.0, 2),
        "exact_face_count_matches": cg_exact_matches,
        "total_images": len(selected),
        "matched_box_pairs": len(cg_all_ious),
        "box_to_box_mean_iou": round(float(np.mean(cg_all_ious)), 6) if cg_all_ious else None,
        "box_to_box_min_iou": round(float(np.min(cg_all_ious)), 6) if cg_all_ious else None,
        "max_abs_conf_diff": round(float(np.max(cg_all_cdiffs)), 6) if cg_all_cdiffs else None,
        "mean_abs_conf_diff": round(float(np.mean(cg_all_cdiffs)), 6) if cg_all_cdiffs else None,
        "delta_precision_50": round(abs(cpu_50["aggregate"]["precision"] - gpu_50["aggregate"]["precision"]), 6),
        "delta_recall_50": round(abs(cpu_50["aggregate"]["recall"] - gpu_50["aggregate"]["recall"]), 6),
        "delta_f1_50": round(abs(cpu_50["aggregate"]["f1_score"] - gpu_50["aggregate"]["f1_score"]), 6),
        "by_scenario": {
            sc: {
                "exact_count_match_pct": round(v["matches"] / v["n"] * 100.0, 2),
                "box_to_box_mean_iou": round(float(np.mean(v["ious"])), 6) if v["ious"] else None,
                "max_abs_conf_diff": round(float(np.max(v["cdiffs"])), 6) if v["cdiffs"] else None,
            }
            for sc, v in cg_by_sc.items()
        },
    }

    s2_cpu = cpu_50["by_scenario"]["S2_single_frontal_clean"]
    gates = {
        "cpu_gpu_exact_count_ge_99pct": consistency["exact_face_count_match_pct"] >= 99.0,
        "cpu_gpu_delta_prf_le_0_005": max(
            consistency["delta_precision_50"], consistency["delta_recall_50"], consistency["delta_f1_50"]
        ) <= 0.005,
        "cpu_gpu_box_iou_ge_0_99": (consistency["box_to_box_mean_iou"] or 0.0) >= 0.99,
        "cpu_gpu_max_conf_diff_le_1e3": (consistency["max_abs_conf_diff"] or 0.0) <= 1e-3,
        "s2_clean_precision_ge_0_90": s2_cpu["precision"] >= 0.90,
        "s2_clean_recall_ge_0_90": s2_cpu["recall"] >= 0.90,
        "s2_clean_mean_iou_ge_0_75": (s2_cpu["mean_iou"] or 0.0) >= 0.75,
    }

    summary = {
        "experiment": "DET-001 Layer 2A — WIDER FACE val Stratified Positive Face Detection Evaluation",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "dataset": {
            "name": "WIDER FACE official validation split (val)",
            "source": "https://huggingface.co/datasets/CUHK-CSE/wider_face (official CUHK-CSE mirror linked from shuoyang1213.me/WIDERFACE)",
            "license": "CC BY-NC-ND 4.0 (research-only; stored locally outside Git)",
            "total_val_images": len(records),
            "selected_images": len(selected),
            "total_valid_gt_faces": sum(len(r["valid_faces"]) for _, r in selected),
            "total_invalid_gt_faces": sum(len(r["invalid_faces"]) for _, r in selected),
            "seed": SEED,
            "invalid_policy": manifest_payload["invalid_annotation_policy"],
        },
        "backends": {
            "cpu_reference": cpu_info,
            "gpu_optional": gpu_info,
        },
        "eval_iou_0_50": {"cpu": cpu_50, "gpu": gpu_50},
        "eval_iou_0_75": {"cpu": cpu_75, "gpu": gpu_75},
        "cpu_vs_gpu_consistency": consistency,
        "gates": gates,
        "artifacts": {
            "manifest": str(manifest_path.relative_to(ROOT)),
            "raw_csv": str(csv_path.relative_to(ROOT)),
            "summary_json": str((OUT_DIR / "det001_layer2a_summary.json").relative_to(ROOT)),
        },
    }

    sum_path = OUT_DIR / "det001_layer2a_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== CPU IoU 0.50 AGGREGATE ===", cpu_50["aggregate"])
    print("=== GPU IoU 0.50 AGGREGATE ===", gpu_50["aggregate"])
    print("=== CPU IoU 0.75 AGGREGATE ===", cpu_75["aggregate"])
    print("=== CPU vs GPU CONSISTENCY ===", {k: v for k, v in consistency.items() if k != "by_scenario"})
    print("=== GATES ===", gates)
    print("\nPer-scenario CPU (IoU 0.50):")
    for sc in SCENARIOS:
        print(f"  {sc:26s}:", cpu_50["by_scenario"][sc])


if __name__ == "__main__":
    main()
