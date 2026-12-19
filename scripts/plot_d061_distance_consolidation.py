"""Generate D061 distance consolidation charts (CAM-004 1m, CAM-005 2m, CAM-006 3m) from raw CSV/JSONL."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "PROJECT_BRAIN" / "benchmarks" / "d061"
PLOT_DIR = DATA_DIR / "plots"


def _p95(values: list[float]) -> float:
    s = sorted(values)
    idx = 0.95 * (len(s) - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (idx - lo)


def load_distance_metrics() -> list[dict[str, Any]]:
    specs = [
        (1.0, "CAM-004 (1 m)", "d061_cam004_1m_session2_20261218_154553", (5.0, 35.0)),
        (2.0, "CAM-005 (2 m)", "d061_cam005_2m_20261218_155105", None),
        (3.0, "CAM-006 (3 m)", "d061_cam006_3m_20261218_155745", None),
    ]
    results: list[dict[str, Any]] = []
    for dist_m, label, stem, window in specs:
        csv_path = DATA_DIR / f"{stem}.csv"
        obs_path = DATA_DIR / f"{stem}_obs.jsonl"
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        t0 = datetime.fromisoformat(rows[0]["timestamp"]).timestamp()
        sel = (
            [r for r in rows if window[0] <= (datetime.fromisoformat(r["timestamp"]).timestamp() - t0) <= window[1]]
            if window is not None
            else rows
        )
        ts = [datetime.fromisoformat(r["timestamp"]).timestamp() for r in sel]
        dur = ts[-1] - ts[0]
        ai_counts = [int(r["ai_inference_count"]) for r in sel]
        seen: set[int] = set()
        det_vals, trk_vals, cpus, rams = [], [], [], []
        for r in sel:
            cpus.append(float(r["process_cpu_percent"]))
            rams.append(float(r["rss_mb"]))
            ai_c = int(r["ai_inference_count"])
            if ai_c not in seen:
                seen.add(ai_c)
                d = float(r["detection_ms"])
                t = float(r["tracking_ms"])
                if d > 0:
                    det_vals.append(d)
                if d > 0 or t > 0:
                    trk_vals.append(t)

        obs = [json.loads(line) for line in obs_path.open(encoding="utf-8") if line.strip()]
        obs_ts = [datetime.fromisoformat(o.get("recorded_at") or o.get("timestamp")).timestamp() for o in obs]
        obs_span = obs_ts[-1] - obs_ts[0] if len(obs_ts) > 1 else 0.0
        qf: list[dict[str, Any]] = []
        for o in obs:
            ob = o.get("observation") if isinstance(o.get("observation"), dict) else o
            qf.extend(ob.get("quality_faces") or (ob.get("quality") or {}).get("faces") or [])

        confs = [float(x["detection_confidence"]) for x in qf]
        widths = [float(x["face_width_px"]) for x in qf]
        heights = [float(x["face_height_px"]) for x in qf]
        areas = [float(x["frame_area_ratio"]) * 100.0 for x in qf]
        results.append(
            {
                "dist_m": dist_m,
                "label": label,
                "preview_fps": (len(sel) - 1) / dur,
                "ai_fps": (ai_counts[-1] - ai_counts[0]) / dur,
                "det_mean": statistics.mean(det_vals),
                "det_p95": _p95(det_vals),
                "trk_mean": statistics.mean(trk_vals),
                "trk_p95": _p95(trk_vals),
                "cpu_mean": statistics.mean(cpus),
                "ram_mean": statistics.mean(rams),
                "obs_n": len(qf),
                "obs_span_s": obs_span,
                "conf_mean": statistics.mean(confs),
                "conf_min": min(confs),
                "conf_max": max(confs),
                "width_mean": statistics.mean(widths),
                "height_mean": statistics.mean(heights),
                "area_pct_mean": statistics.mean(areas),
            }
        )
    return results


def _new_canvas(w: int = 1040, h: int = 560) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (220, 224, 230), 2)
    return img


def _draw_panel_axes(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
    y_ticks: int,
    y_fmt: str,
    title: str,
    y_label: str,
    x_labels: list[str],
) -> tuple[Any, Any]:
    x0, y0, x1, y1 = box
    cv2.putText(img, title, (x0, y0 - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (30, 35, 45), 2, cv2.LINE_AA)
    cv2.putText(img, y_label, (x0 - 52, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 96, 108), 1, cv2.LINE_AA)
    cv2.line(img, (x0, y0), (x0, y1), (90, 95, 105), 2)
    cv2.line(img, (x0, y1), (x1, y1), (90, 95, 105), 2)

    for i in range(y_ticks + 1):
        frac = i / y_ticks
        val = y_min + frac * (y_max - y_min)
        py = int(round(y1 - frac * (y1 - y0)))
        cv2.line(img, (x0, py), (x1, py), (234, 237, 242), 1)
        cv2.line(img, (x0 - 5, py), (x0, py), (90, 95, 105), 1)
        txt = y_fmt.format(val)
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(img, txt, (x0 - tw - 10, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (70, 76, 86), 1, cv2.LINE_AA)

    n = len(x_labels)
    xs = [int(round(x0 + (i + 0.5) * (x1 - x0) / n)) for i in range(n)]
    for px, lbl in zip(xs, x_labels):
        cv2.line(img, (px, y1), (px, y1 + 5), (90, 95, 105), 1)
        (lw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.putText(img, lbl, (px - lw // 2, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (40, 45, 55), 1, cv2.LINE_AA)

    def to_y(v: float) -> int:
        frac = (v - y_min) / (y_max - y_min) if y_max > y_min else 0.0
        return int(round(y1 - frac * (y1 - y0)))

    return xs, to_y


def _plot_series(
    img: np.ndarray,
    xs: list[int],
    vals: list[float],
    to_y: Any,
    color: tuple[int, int, int],
    val_fmt: str,
    dy_label: int = -12,
    dx_offset: int = 0,
) -> None:
    pts = [(x + dx_offset, to_y(v)) for x, v in zip(xs, vals)]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], color, 3, cv2.LINE_AA)
    for (px, py), v in zip(pts, vals):
        cv2.circle(img, (px, py), 6, color, -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
        lbl = val_fmt.format(v)
        (lw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 2)
        cv2.putText(img, lbl, (px - lw // 2, py + dy_label), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 2, cv2.LINE_AA)


def _draw_legend(img: np.ndarray, items: list[tuple[str, tuple[int, int, int]]], x: int, y: int) -> None:
    cx = x
    for text, color in items:
        cv2.rectangle(img, (cx, y - 10), (cx + 16, y + 2), color, -1)
        cv2.putText(img, text, (cx + 22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 45, 55), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cx += 26 + tw + 18


def save_chart(img: np.ndarray, name: str) -> dict[str, Any]:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOT_DIR / name
    cv2.imwrite(str(out_path), img)
    return {
        "name": name,
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    data = load_distance_metrics()
    wide_labels = ["1,0 m (CAM-004)", "2,0 m (CAM-005)", "3,0 m (CAM-006)"]
    compact_labels = ["1,0 m", "2,0 m", "3,0 m"]
    obs_labels = [f"{d['dist_m']:.0f} m (n={d['obs_n']})" for d in data]
    saved: list[dict[str, Any]] = []

    # 1. Distance vs Detection Confidence
    img = _new_canvas()
    cv2.putText(img, "D061: Jarak Fisik vs Confidence Deteksi (ONNX Runtime CPU 2t FP32)", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "Cakupan observasi 4 Hz: 1 m n=76 obs (~19,79s akhir sesi); 2 m & 3 m n=113 obs (~30s penuh)", (60, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 60, 20), 1, cv2.LINE_AA)
    xs, to_y = _draw_panel_axes(img, (110, 145, 975, 485), 0.76, 0.92, 4, "{:.2f}", "Mean & Rentang Min-Max Detection Confidence", "Conf", obs_labels)
    for x, d in zip(xs, data):
        y_lo, y_hi = to_y(d["conf_min"]), to_y(d["conf_max"])
        cv2.line(img, (x, y_lo), (x, y_hi), (140, 160, 190), 2)
        cv2.line(img, (x - 8, y_lo), (x + 8, y_lo), (140, 160, 190), 2)
        cv2.line(img, (x - 8, y_hi), (x + 8, y_hi), (140, 160, 190), 2)
    _plot_series(img, xs, [d["conf_mean"] for d in data], to_y, (180, 75, 25), "{:.4f}", dy_label=-14)
    _draw_legend(img, [("Mean confidence", (180, 75, 25)), ("Rentang min-max observasi", (140, 160, 190))], 110, 128)
    saved.append(save_chart(img, "d061_dist_vs_confidence.png"))

    # 2. Distance vs Bounding Box Size (two panels: px & area%)
    img = _new_canvas()
    cv2.putText(img, "D061: Jarak Fisik vs Ukuran Bounding Box (1920x1080, Tanpa Zoom/Crop)", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "Observasi 4 Hz: 1 m n=76 obs (~19,79s akhir sesi); 2 m & 3 m n=113 obs (~30s penuh)", (60, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 60, 20), 1, cv2.LINE_AA)
    xs1, to_y1 = _draw_panel_axes(img, (95, 145, 535, 485), 0, 360, 6, "{:.0f}", "Lebar & Tinggi Wajah (px)", "px", compact_labels)
    _plot_series(img, xs1, [d["height_mean"] for d in data], to_y1, (200, 60, 30), "{:.1f}", dy_label=-14)
    _plot_series(img, xs1, [d["width_mean"] for d in data], to_y1, (40, 135, 60), "{:.1f}", dy_label=22)
    _draw_legend(img, [("Tinggi (px)", (200, 60, 30)), ("Lebar (px)", (40, 135, 60))], 95, 128)
    xs2, to_y2 = _draw_panel_axes(img, (630, 145, 985, 485), 0.0, 5.0, 5, "{:.1f}%", "Rasio Area Frame (%)", "%", compact_labels)
    _plot_series(img, xs2, [d["area_pct_mean"] for d in data], to_y2, (165, 65, 145), "{:.2f}%", dy_label=-14)
    _draw_legend(img, [("Mean frame area (%)", (165, 65, 145))], 630, 128)
    saved.append(save_chart(img, "d061_dist_vs_bbox.png"))

    # 3. Distance vs Preview FPS & AI FPS (equal ~30s window)
    img = _new_canvas()
    cv2.putText(img, "D061: Preview FPS & AI FPS pada Jendela Setara ~30 Detik", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "Seluruh sesi menggunakan ONNX Runtime CPU 2t FP32 | Preview target = 20 FPS | 0 gap > 300 ms", (60, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (70, 76, 86), 1, cv2.LINE_AA)
    xs, to_y = _draw_panel_axes(img, (110, 145, 975, 485), 0.0, 20.0, 4, "{:.1f}", "Throughput Preview vs AI Inference (FPS)", "FPS", wide_labels)
    _plot_series(img, xs, [d["preview_fps"] for d in data], to_y, (190, 90, 20), "{:.2f}", dy_label=-14)
    _plot_series(img, xs, [d["ai_fps"] for d in data], to_y, (30, 130, 50), "{:.2f}", dy_label=-14)
    _draw_legend(img, [("Preview Backend FPS", (190, 90, 20)), ("AI Throughput FPS", (30, 130, 50))], 110, 128)
    saved.append(save_chart(img, "d061_dist_vs_fps.png"))

    # 4. Detection Latency vs Tracking Latency (two panels for distinct ms scales)
    img = _new_canvas()
    cv2.putText(img, "D061: Detection Latency & Tracking Latency (Jendela Setara ~30 Detik)", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "Deteksi diukur dari inferensi AI unik (n=153/160/158); tracking seluruhnya <= 10 ms", (60, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (70, 76, 86), 1, cv2.LINE_AA)
    xs1, to_y1 = _draw_panel_axes(img, (95, 145, 530, 485), 0, 300, 5, "{:.0f}", "YOLOv8n Detection Latency (ms)", "ms", compact_labels)
    _plot_series(img, xs1, [d["det_p95"] for d in data], to_y1, (35, 65, 205), "{:.1f}", dy_label=-14)
    _plot_series(img, xs1, [d["det_mean"] for d in data], to_y1, (190, 110, 20), "{:.1f}", dy_label=22)
    _draw_legend(img, [("Det P95", (35, 65, 205)), ("Det Mean", (190, 110, 20))], 95, 128)
    xs2, to_y2 = _draw_panel_axes(img, (625, 145, 985, 485), 0.0, 5.0, 5, "{:.1f}", "Tracking Latency (ms, batas <=10)", "ms", compact_labels)
    _plot_series(img, xs2, [d["trk_p95"] for d in data], to_y2, (150, 40, 160), "{:.2f}", dy_label=-14)
    _plot_series(img, xs2, [d["trk_mean"] for d in data], to_y2, (40, 145, 110), "{:.2f}", dy_label=22)
    _draw_legend(img, [("Trk P95", (150, 40, 160)), ("Trk Mean", (40, 145, 110))], 625, 128)
    saved.append(save_chart(img, "d061_dist_vs_latency.png"))

    # 5. CPU & RAM Usage (two panels)
    img = _new_canvas()
    cv2.putText(img, "D061: Penggunaan CPU & RAM Proses (Jendela Setara ~30 Detik)", (60, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "Diukur dari rss_mb (MiB binary) dan process_cpu_percent (% total sistem 8 logical core)", (60, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (70, 76, 86), 1, cv2.LINE_AA)
    xs1, to_y1 = _draw_panel_axes(img, (95, 145, 530, 485), 0, 350, 7, "{:.0f}%", "CPU Proses Mean (%)", "%", compact_labels)
    _plot_series(img, xs1, [d["cpu_mean"] for d in data], to_y1, (35, 85, 210), "{:.1f}%", dy_label=-14)
    _draw_legend(img, [("CPU proses mean (%)", (35, 85, 210))], 95, 128)
    xs2, to_y2 = _draw_panel_axes(img, (625, 145, 985, 485), 0, 240, 6, "{:.0f}", "RAM Proses Mean (MiB binary)", "MiB", compact_labels)
    _plot_series(img, xs2, [d["ram_mean"] for d in data], to_y2, (30, 135, 115), "{:.1f}", dy_label=-14)
    _draw_legend(img, [("RAM proses mean (MiB)", (30, 135, 115))], 625, 128)
    saved.append(save_chart(img, "d061_dist_vs_cpu_ram.png"))

    print(json.dumps({"metrics": data, "charts": saved}, indent=2))


if __name__ == "__main__":
    main()
