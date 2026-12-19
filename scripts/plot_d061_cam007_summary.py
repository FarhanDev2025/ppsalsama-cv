"""Generate D061 CAM-007 (R1-R3) summary charts directly from raw CSV and JSONL files."""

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


def load_cam007_rounds() -> tuple[list[dict[str, Any]], list[tuple[float, float]], list[tuple[float, float]]]:
    specs = [
        ("R1", "d061_cam007_r1_20261218_161046"),
        ("R2", "d061_cam007_r2_20261218_162053"),
        ("R3", "d061_cam007_r3_20261218_162838"),
    ]
    out: list[dict[str, Any]] = []
    r3_gap_series: list[tuple[float, float]] = []
    r3_ram_series: list[tuple[float, float]] = []

    for label, stem in specs:
        rows = list(csv.DictReader((DATA_DIR / f"{stem}.csv").open(encoding="utf-8")))
        ts = [datetime.fromisoformat(r["timestamp"]).timestamp() for r in rows]
        t0 = ts[0]
        dur = ts[-1] - ts[0]
        gaps = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
        ai_counts = [int(r["ai_inference_count"]) for r in rows]

        first_map: dict[int, tuple[float, float]] = {}
        last_map: dict[int, tuple[float, float]] = {}
        cpus, rams = [], []
        for idx, (r, tv) in enumerate(zip(rows, ts)):
            ai_c = int(r["ai_inference_count"])
            d, t = float(r["detection_ms"]), float(r["tracking_ms"])
            if ai_c not in first_map:
                first_map[ai_c] = (d, t)
            last_map[ai_c] = (d, t)
            cpus.append(float(r["process_cpu_percent"]))
            rss = float(r["rss_mb"])
            rams.append(rss)
            if label == "R3":
                r3_ram_series.append((tv - t0, rss))
                if idx > 0:
                    r3_gap_series.append((tv - t0, (tv - ts[idx - 1]) * 1000.0))

        l_det = [v[0] for v in last_map.values()]
        l_trk = [v[1] for v in last_map.values()]

        obs = [json.loads(line) for line in (DATA_DIR / f"{stem}_obs.jsonl").open(encoding="utf-8") if line.strip()]
        qf = [o["quality_faces"][0] for o in obs if len(o.get("quality_faces") or []) == 1]
        confs = [float(x["detection_confidence"]) for x in qf]
        c_mean = statistics.mean(confs)

        out.append(
            {
                "label": label,
                "preview_fps": (len(rows) - 1) / dur,
                "ai_fps": (ai_counts[-1] - ai_counts[0]) / dur,
                "det_mean": statistics.mean(l_det),
                "det_p95": _p95(l_det),
                "trk_p95": _p95(l_trk),
                "max_gap_ms": max(gaps),
                "cpu_mean": statistics.mean(cpus),
                "ram_mean": statistics.mean(rams),
                "ram_max": max(rams),
                "conf_mean": c_mean,
                "conf_min": min(confs),
                "conf_max": max(confs),
                "cv_round_pct": (statistics.stdev(confs) / c_mean) * 100.0,
                "br_mean": statistics.mean(float(x["brightness_mean"]) for x in qf),
                "sat_max_pct": max(float(x["saturated_fraction"]) for x in qf) * 100.0,
                "lap_mean": statistics.mean(float(x["laplacian_variance"]) for x in qf),
            }
        )
    return out, r3_gap_series, r3_ram_series


def _new_canvas(w: int = 1040, h: int = 560) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (220, 224, 230), 2)
    return img


def _draw_axes(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    y_min: float,
    y_max: float,
    y_ticks: int,
    y_fmt: str,
    title: str,
    y_label: str,
    x_labels: list[str],
) -> tuple[list[int], Any]:
    x0, y0, x1, y1 = box
    cv2.putText(img, title, (x0, y0 - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (30, 35, 45), 2, cv2.LINE_AA)
    cv2.putText(img, y_label, (x0 - 50, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 96, 108), 1, cv2.LINE_AA)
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


def _plot_line(
    img: np.ndarray,
    xs: list[int],
    vals: list[float],
    to_y: Any,
    color: tuple[int, int, int],
    val_fmt: str,
    dy: int = -14,
) -> None:
    pts = [(x, to_y(v)) for x, v in zip(xs, vals)]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], color, 3, cv2.LINE_AA)
    for (px, py), v in zip(pts, vals):
        cv2.circle(img, (px, py), 6, color, -1, cv2.LINE_AA)
        cv2.circle(img, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
        lbl = val_fmt.format(v)
        (lw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 2)
        cv2.putText(img, lbl, (px - lw // 2, py + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 2, cv2.LINE_AA)


def _legend(img: np.ndarray, items: list[tuple[str, tuple[int, int, int]]], x: int, y: int) -> None:
    cx = x
    for text, color in items:
        cv2.rectangle(img, (cx, y - 10), (cx + 15, y + 2), color, -1)
        cv2.putText(img, text, (cx + 21, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (40, 45, 55), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        cx += 25 + tw + 16


def _plot_timeseries(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    series: list[tuple[float, float]],
    y_min: float,
    y_max: float,
    y_ticks: int,
    y_fmt: str,
    title: str,
    y_label: str,
    color: tuple[int, int, int],
    threshold: tuple[float, str] | None = None,
) -> None:
    x0, y0, x1, y1 = box
    cv2.putText(img, title, (x0, y0 - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (30, 35, 45), 2, cv2.LINE_AA)
    cv2.putText(img, y_label, (x0 - 50, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 96, 108), 1, cv2.LINE_AA)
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

    for tv in (0, 20, 40, 60):
        px = int(round(x0 + tv / 60.5 * (x1 - x0)))
        lbl = f"{tv} s"
        cv2.line(img, (px, y1), (px, y1 + 5), (90, 95, 105), 1)
        (lw, _), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.putText(img, lbl, (px - lw // 2, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (40, 45, 55), 1, cv2.LINE_AA)

    def to_y(v: float) -> int:
        frac = (v - y_min) / (y_max - y_min) if y_max > y_min else 0.0
        return int(round(y1 - frac * (y1 - y0)))

    if threshold is not None:
        t_val, t_lbl = threshold
        ty = to_y(t_val)
        cv2.line(img, (x0, ty), (x1, ty), (40, 40, 210), 2)
        cv2.putText(img, t_lbl, (x1 - 150, ty - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (40, 40, 210), 1, cv2.LINE_AA)
    pts = [
        (int(round(x0 + min(max(t, 0.0), 60.5) / 60.5 * (x1 - x0))), to_y(min(max(v, y_min), y_max)))
        for t, v in series
    ]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], color, 2, cv2.LINE_AA)


def save_chart(img: np.ndarray, name: str) -> dict[str, Any]:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    p = PLOT_DIR / name
    cv2.imwrite(str(p), img)
    return {"name": name, "path": str(p), "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def main() -> None:
    rounds, r3_gaps, r3_rams = load_cam007_rounds()
    labels = [r["label"] for r in rounds]
    saved = []

    # 1. Performance Comparison (FPS + Latency)
    img = _new_canvas()
    cv2.putText(img, "CAM-007 (R1-R3): Perbandingan Performa Runtime (ONNX Runtime CPU 2t FP32)", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "DR_ai = 100,0% di seluruh putaran (953 inferensi AI unik) | Deteksi memakai last-seen per ai_count", (55, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (70, 76, 86), 1, cv2.LINE_AA)
    xs1, to_y1 = _draw_axes(img, (95, 145, 515, 485), 0.0, 20.0, 4, "{:.0f}", "Preview vs AI FPS", "FPS", labels)
    _plot_line(img, xs1, [r["preview_fps"] for r in rounds], to_y1, (185, 85, 25), "{:.2f}", dy=-14)
    _plot_line(img, xs1, [r["ai_fps"] for r in rounds], to_y1, (35, 130, 55), "{:.2f}", dy=-14)
    _legend(img, [("Preview FPS", (185, 85, 25)), ("AI FPS", (35, 130, 55))], 95, 128)
    xs2, to_y2 = _draw_axes(img, (615, 145, 985, 485), 0.0, 280.0, 7, "{:.0f}", "Detection Mean/P95 & Trk P95 (ms)", "ms", labels)
    _plot_line(img, xs2, [r["det_p95"] for r in rounds], to_y2, (35, 65, 205), "{:.1f}", dy=-14)
    _plot_line(img, xs2, [r["det_mean"] for r in rounds], to_y2, (190, 110, 20), "{:.1f}", dy=22)
    _plot_line(img, xs2, [r["trk_p95"] for r in rounds], to_y2, (150, 40, 160), "{:.2f}", dy=-12)
    _legend(img, [("Det P95", (35, 65, 205)), ("Det Mean", (190, 110, 20)), ("Trk P95", (150, 40, 160))], 615, 128)
    saved.append(save_chart(img, "d061_cam007_perf_comparison.png"))

    # 2. Confidence & Image Quality
    img = _new_canvas()
    cv2.putText(img, "CAM-007 (R1-R3): Confidence Deteksi & Kualitas Citra (4 Hz JSONL)", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "CV_inter_round = 1,0990% (<=3%) | R1 memiliki pantulan cahaya plastik (br=189,25, sat_max=6,83%)", (55, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 60, 20), 1, cv2.LINE_AA)
    xs1, to_y1 = _draw_axes(img, (95, 145, 515, 485), 0.78, 0.88, 5, "{:.2f}", "Detection Confidence (Mean & Min-Max)", "Conf", labels)
    for x, r in zip(xs1, rounds):
        cv2.line(img, (x, to_y1(r["conf_min"])), (x, to_y1(r["conf_max"])), (140, 160, 190), 2)
    _plot_line(img, xs1, [r["conf_mean"] for r in rounds], to_y1, (180, 75, 25), "{:.4f}", dy=-14)
    _legend(img, [("Conf mean", (180, 75, 25)), ("Min-Max obs", (140, 160, 190))], 95, 128)
    xs2, to_y2 = _draw_axes(img, (615, 145, 985, 485), 0.0, 220.0, 5, "{:.0f}", "Brightness & Laplacian Mean", "Nilai", labels)
    _plot_line(img, xs2, [r["br_mean"] for r in rounds], to_y2, (35, 110, 210), "{:.1f}", dy=-14)
    _plot_line(img, xs2, [r["lap_mean"] for r in rounds], to_y2, (40, 140, 95), "{:.1f}", dy=-14)
    _legend(img, [("Brightness mean", (35, 110, 210)), ("Laplacian mean", (40, 140, 95))], 615, 128)
    saved.append(save_chart(img, "d061_cam007_confidence_quality.png"))

    # 3. CPU & RAM + R3 RAM Trace
    img = _new_canvas()
    cv2.putText(img, "CAM-007 (R1-R3): Penggunaan CPU & RAM serta Trace Memori R3", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "R3 mencatat kenaikan RSS +38,95 MiB (172,13 -> 211,08 MiB) pada t_rel = 1,102 s bersamaan stall preview", (55, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 60, 20), 1, cv2.LINE_AA)
    xs1, to_y1 = _draw_axes(img, (95, 145, 485, 485), 140, 320, 6, "{:.0f}", "CPU Mean (%) & RAM Mean (MiB)", "Nilai", labels)
    _plot_line(img, xs1, [r["cpu_mean"] for r in rounds], to_y1, (35, 85, 210), "{:.1f}%", dy=-14)
    _plot_line(img, xs1, [r["ram_mean"] for r in rounds], to_y1, (30, 135, 115), "{:.1f}", dy=22)
    _legend(img, [("CPU Mean %", (35, 85, 210)), ("RAM Mean MiB", (30, 135, 115))], 95, 128)
    _plot_timeseries(img, (595, 145, 985, 485), r3_rams, 160.0, 230.0, 7, "{:.0f}", "Trace RSS Proses R3 (0-60 dtk)", "MiB", (30, 135, 115))
    cv2.putText(img, "+38,95 MiB @ 1,102s", (615, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 40, 200), 2, cv2.LINE_AA)
    saved.append(save_chart(img, "d061_cam007_cpu_ram.png"))

    # 4. Preview Gaps (R1-R3 Max + R3 Trace)
    img = _new_canvas()
    cv2.putText(img, "CAM-007 (R1-R3): Evaluasi Jeda Preview (Batas Terkunci K7-4 <= 300 ms)", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (20, 24, 32), 2, cv2.LINE_AA)
    cv2.putText(img, "R1 (87,17 ms) & R2 (98,53 ms) PASS | R3 gagal syarat 0 gap >300 ms (615,644 ms @ t=1,102 s) -> PARTIAL", (55, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (35, 35, 195), 1, cv2.LINE_AA)
    xs1, to_y1 = _draw_axes(img, (95, 145, 485, 485), 0.0, 700.0, 7, "{:.0f}", "Max Preview Gap per Putaran (ms)", "ms", labels)
    ty1 = to_y1(300.0)
    cv2.line(img, (95, ty1), (485, ty1), (40, 40, 210), 2)
    cv2.putText(img, "Batas K7-4 (300 ms)", (335, ty1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (40, 40, 210), 1, cv2.LINE_AA)
    _plot_line(img, xs1, [r["max_gap_ms"] for r in rounds], to_y1, (190, 90, 25), "{:.1f}", dy=-14)
    _plot_timeseries(img, (595, 145, 985, 485), r3_gaps, 0.0, 700.0, 7, "{:.0f}", "Trace Jeda Preview R3 (0-60 dtk)", "ms", (180, 90, 25), threshold=(300.0, "Batas 300 ms"))
    cv2.putText(img, "615,6 ms @ 1,102s", (630, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (40, 40, 200), 2, cv2.LINE_AA)
    saved.append(save_chart(img, "d061_cam007_preview_gaps.png"))

    print(json.dumps({"rounds": rounds, "charts": saved}, indent=2))


if __name__ == "__main__":
    main()
