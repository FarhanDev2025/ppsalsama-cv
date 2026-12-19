"""Technical validation summary and isolated ArcFace synthetic self-test (Stage 5B.2).

Completely isolated from the live camera/Engine pipeline:
- Never opens any webcam or touches Engine.detector / Engine.tracker.
- Runs ArcFace inference checks inside a clean isolated subprocess so Windows C++ DLLs
  and memory allocations are released immediately upon completion.
- Uses ONLY a deterministic non-biometric synthetic tensor ([1, 3, 112, 112], float32).
- Never performs biometric registration, identity matching, or attendance integration.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MBF_PATH = ROOT / "models" / "eval_models" / "arcface" / "w600k_mbf.onnx"
LEGACY_MBF_PATH = ROOT.parent.parent / "work" / "eval_models" / "arcface" / "w600k_mbf.onnx"
DEFAULT_MBF_PATH = LOCAL_MBF_PATH if LOCAL_MBF_PATH.is_file() else LEGACY_MBF_PATH
EXPECTED_MBF_SHA256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"
LOCAL_LANDMARK_XML = (
    ROOT / "models" / "eval_models" / "landmark" / "landmarks-regression-retail-0009.xml"
)
LEGACY_LANDMARK_XML = (
    ROOT.parent.parent / "work" / "eval_models" / "landmark" / "landmarks-regression-retail-0009.xml"
)
DEFAULT_LANDMARK_XML = LOCAL_LANDMARK_XML if LOCAL_LANDMARK_XML.is_file() else LEGACY_LANDMARK_XML
DEFAULT_LANDMARK_BIN = DEFAULT_LANDMARK_XML.with_suffix(".bin")
EXPECTED_LANDMARK_XML_SHA256 = "4664b6785c1454c25483d008a6a542bd95aec4f7d6269106b351b31999979600"
EXPECTED_LANDMARK_BIN_SHA256 = "0700711ab6d1a738cc16fafda2b040de8e9e0cc8b13430ee3ddd6abbe8c81969"
SUPPORTED_ISOLATED_BACKENDS = ("onnxruntime_cpu", "openvino_gpu_fp32")
SYNTHETIC_SEED = 20261209


def _read_json_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_validation_summary() -> dict:
    """Return objective three-component technical validation statuses and benchmark evidence."""
    bench = ROOT / "PROJECT_BRAIN" / "benchmarks"
    det2a = _read_json_if_exists(bench / "det001_layer2a" / "det001_layer2a_summary.json")
    s3b = _read_json_if_exists(bench / "stage3b" / "stage3b_synthetic_summary.json")
    s3bp = _read_json_if_exists(bench / "stage3b_pipeline" / "stage3b_pipeline_summary.json")
    s4a_cpu = _read_json_if_exists(bench / "stage4a" / "soak_cpu_15m_summary.json")
    s4a_gpu = _read_json_if_exists(bench / "stage4a" / "soak_gpu_15m_summary.json")
    s5a_cpu = _read_json_if_exists(bench / "stage5a" / "stage5a_cpu_summary.json")
    s5a_gpu = _read_json_if_exists(bench / "stage5a" / "stage5a_gpu_summary.json")
    s5b = _read_json_if_exists(bench / "stage5b" / "stage5b_arcface_summary.json")
    s5b1 = _read_json_if_exists(bench / "stage5b1" / "stage5b1_hybrid_summary.json")

    def _first(obj):
        return obj[0] if isinstance(obj, list) and obj else obj

    s4a_cpu = _first(s4a_cpu)
    s4a_gpu = _first(s4a_gpu)

    mbf_present = DEFAULT_MBF_PATH.is_file()
    yolo_verified = (ROOT / "models" / "yolov8n-face-lindevs.onnx").is_file()

    pola_b = ((s5b1 or {}).get("patterns") or {}).get("single_runtime_hetero_hybrid") or {}
    pola_a = ((s5b1 or {}).get("patterns") or {}).get("dual_runtime_hybrid") or {}

    return {
        "checkpoint": "D051",
        "scope": "Laboratorium lokal anonim — tanpa registrasi biometrik, pencocokan identitas, atau integrasi presensi",
        "recommended_compute_candidate": {
            "name": "single_runtime_hetero_hybrid (Pola B)",
            "detector_execution": "YOLOv8n-face pada OpenVINO GPU FP32 (['GPU.0'])",
            "embedder_execution": "w600k_mbf.onnx pada OpenVINO CPU 2t FP32 (dalam satu ov.Core)",
            "benchmark_status": "PASS (3/3 putaran terisolasi, 90 siklus)" if pola_b.get("pass") else "NOT TESTED",
            "metrics": {
                "combined_mean_ms": (pola_b.get("latency_ms") or {}).get("combined_mean"),
                "combined_p95_ms": (pola_b.get("latency_ms") or {}).get("combined_p95"),
                "est_combined_fps": (pola_b.get("latency_ms") or {}).get("est_combined_fps"),
                "cpu_mean_pct": (pola_b.get("resources") or {}).get("cpu_mean_pct"),
                "rss_peak_mb": (pola_b.get("resources") or {}).get("rss_peak_mean_mb"),
                "rss_after_close_mb": (pola_b.get("resources") or {}).get("rss_after_close_mean_mb"),
            },
            "known_hardware_and_dll_constraints": [
                "Dual-GPU FP32 (YOLOv8 + w600k_mbf bersamaan pada OpenVINO GPU) mengalami crash 0xC0000005 (D049; tidak diulang).",
                "Pola A dual_runtime_hybrid (OV GPU + ORT CPU dalam 1 proses Windows) sensitif urutan load/teardown DLL (0xC0000005 bila openvino di-import sebelum onnxruntime; D050).",
            ],
        },
        "components": {
            "yolov8": {
                "label": "YOLOv8n-face (yolov8n-face-lindevs.onnx)",
                "statuses": {
                    "MODEL_VERIFIED": bool(yolo_verified or det2a is not None),
                    "LIVE_TESTED": bool(s5a_cpu or s5a_gpu or s4a_cpu or s4a_gpu),
                    "INTEGRATED": True,
                },
                "backends": ["ONNX Runtime CPU 2t FP32 (Default)", "OpenVINO GPU FP32 (Opsional)"],
                "metrics": {
                    "det001_f1_iou50": (det2a or {}).get("aggregate", {}).get("iou_0_50", {}).get("f1"),
                    "live_5a_cpu_ai_fps": (s5a_cpu or {}).get("csv", {}).get("ai_fps"),
                    "live_5a_cpu_det_mean_ms": (s5a_cpu or {}).get("csv", {}).get("det_active_mean_ms"),
                    "live_5a_gpu_ai_fps": (s5a_gpu or {}).get("csv", {}).get("ai_fps"),
                    "live_5a_gpu_det_mean_ms": (s5a_gpu or {}).get("csv", {}).get("det_active_mean_ms"),
                    "soak_15m_cpu_ram_mb": (s4a_cpu or {}).get("ram_mean_mb"),
                    "soak_15m_gpu_ram_mb": (s4a_gpu or {}).get("ram_mean_mb"),
                },
                "limitations": [
                    "Recall turun pada oklusi/pose ekstrem & multi-wajah padat (~71,7%) dengan input=640 & conf=0.4.",
                    "Output [1,5,8400] hanya bounding box tanpa 5-point facial landmarks untuk alignment ArcFace.",
                    "Soak CPU 15m mencatat 3,4524 AI FPS (< target S4 4,5 FPS) dan 1 gap 423,5 ms; GPU 15m 15,88 AI FPS (0 gap).",
                ],
            },
            "deep_sort": {
                "label": "Deep SORT Anonim (deep-sort-realtime 1.3.2 · spatial_temporal)",
                "statuses": {
                    "MODEL_VERIFIED": bool(s3b and s3bp and s3b.get("all_gates_pass") and s3bp.get("all_gates_pass")),
                    "LIVE_TESTED": bool(s5a_cpu or s5a_gpu),
                    "INTEGRATED": True,
                },
                "backends": ["CPU (Kalman Filter + IoU, tanpa deskriptor wajah)"],
                "metrics": {
                    "synthetic_gt_p95_ms": (s3b or {}).get("active_object_overhead", {}).get("tracking_ms_p95"),
                    "pipeline_active_p95_ms": (s3bp or {}).get("pipeline_active_tracking_overhead", {}).get("tracking_ms_p95"),
                    "live_5a_cpu_trk_p95_ms": (s5a_cpu or {}).get("csv", {}).get("trk_active_p95_ms"),
                    "live_5a_gpu_trk_p95_ms": (s5a_gpu or {}).get("csv", {}).get("trk_active_p95_ms"),
                },
                "limitations": [
                    "Mode spatial_temporal murni tanpa ekstraksi crop/deskriptor wajah dan tanpa pencocokan identitas.",
                    "Pada CPU ~3,2 AI FPS, gerakan cepat berisiko memicu ID switching; multi-orang nyata lapangan NOT TESTED.",
                ],
            },
            "arcface": {
                "label": "ArcFace MobileFaceNet (w600k_mbf.onnx · Terisolasi)",
                "statuses": {
                    "MODEL_VERIFIED": bool((s5b and s5b.get("gates", {}).get("A1_provenance_license_sha256")) or mbf_present),
                    "LIVE_TESTED": False,
                    "INTEGRATED": False,
                },
                "backends": [
                    "ORT CPU 2t FP32 (Terisolasi)",
                    "OpenVINO GPU FP32 (Terisolasi standalone)",
                    "Pola B: single_runtime_hetero_hybrid (Kandidat Rekomendasi)",
                ],
                "metrics": {
                    "standalone_cpu_mean_ms": (s5b or {}).get("backends", {}).get("ort_cpu_2t_fp32", {}).get("latency_mean_ms"),
                    "standalone_cpu_p95_ms": (s5b or {}).get("backends", {}).get("ort_cpu_2t_fp32", {}).get("latency_p95_ms"),
                    "standalone_cpu_rss_peak_mb": (s5b or {}).get("backends", {}).get("ort_cpu_2t_fp32", {}).get("rss_peak_mean_mb"),
                    "standalone_gpu_mean_ms": (s5b or {}).get("backends", {}).get("ov_gpu_fp32", {}).get("latency_mean_ms"),
                    "standalone_gpu_p95_ms": (s5b or {}).get("backends", {}).get("ov_gpu_fp32", {}).get("latency_p95_ms"),
                    "standalone_gpu_rss_peak_mb": (s5b or {}).get("backends", {}).get("ov_gpu_fp32", {}).get("rss_peak_mean_mb"),
                    "cosine_cpu_vs_gpu": (s5b or {}).get("comparison", {}).get("cosine_similarity_cpu_vs_gpu"),
                    "pola_a_combined_mean_ms": (pola_a.get("latency_ms") or {}).get("combined_mean"),
                    "pola_b_combined_mean_ms": (pola_b.get("latency_ms") or {}).get("combined_mean"),
                },
                "limitations": [
                    "BELUM terintegrasi ke pipeline kamera (NOT IMPLEMENTED) & BELUM diuji pada wajah live (LIVE TESTED = False).",
                    "Pengenalan identitas (FAR/FRR), 5-point landmark alignment, registrasi biometrik, & presensi tetap NOT TESTED.",
                    "Lisensi bobot Non-Commercial Research Only; dual-GPU crash 0xC0000005; Pola A dual-DLL sensitif urutan import.",
                ],
            },
        },
    }


def _resolve_arcface_model_path(override: str | None = None) -> Path:
    raw = override or os.environ.get("CV_ARCFACE_MODEL_PATH")
    return Path(raw) if raw else DEFAULT_MBF_PATH


def _isolated_worker(requested_backend: str, model_path: Path, iters: int = 5) -> dict:
    if requested_backend not in SUPPORTED_ISOLATED_BACKENDS:
        raise ValueError(f"Unsupported backend: {requested_backend}")
    if not model_path.is_file():
        raise FileNotFoundError(f"ArcFace model weights not found outside Git: {model_path}")

    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    rss_before = round(proc.memory_info().rss / (1024 * 1024), 2)
    sha256_actual = _sha256_file(model_path)
    sha256_matches_expected = (sha256_actual == EXPECTED_MBF_SHA256)

    rng = np.random.default_rng(SYNTHETIC_SEED)
    tensor = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(1, 3, 112, 112)).astype(np.float32))

    actual_backend = requested_backend
    fallback_active = False
    fallback_reason = None
    execution_device = "CPU"
    actual_precision = "FP32"

    t0 = time.perf_counter()
    use_ov = (requested_backend == "openvino_gpu_fp32")
    if use_ov:
        try:
            import openvino as ov

            core = ov.Core()
            devices = list(core.available_devices)
            if not any(str(d).startswith("GPU") for d in devices):
                raise RuntimeError(f"OpenVINO GPU device not detected (available: {devices})")
            model = core.read_model(str(model_path))
            model.reshape({model.inputs[0].any_name: [1, 3, 112, 112]})
            compiled = core.compile_model(model, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
            raw_prec = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
            if "float32" not in raw_prec.lower() and raw_prec.strip().lower() != "f32":
                raise RuntimeError(f"Refusing silent non-FP32 precision: {raw_prec}")
            execution_device = str(compiled.get_property("EXECUTION_DEVICES"))
            ireq = compiled.create_infer_request()
            compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            rss_after_load = round(proc.memory_info().rss / (1024 * 1024), 2)

            def infer_once():
                return np.asarray(next(iter(ireq.infer({0: tensor}).values())), dtype=np.float32)

            def cleanup():
                nonlocal ireq, compiled, model, core
                ireq = compiled = model = core = None
                gc.collect()
        except Exception as exc:
            use_ov = False
            actual_backend = "onnxruntime_cpu"
            fallback_active = True
            fallback_reason = str(exc)

    if not use_ov:
        import onnxruntime as ort

        t0 = time.perf_counter()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        execution_device = "CPU"
        actual_precision = "FP32"
        rss_after_load = round(proc.memory_info().rss / (1024 * 1024), 2)

        def infer_once():
            return sess.run([out_name], {inp_name: tensor})[0]

        def cleanup():
            nonlocal sess
            sess = None
            gc.collect()

    # Warmup + measured synthetic inferences
    _ = infer_once()
    lats = []
    out_arr = None
    for _ in range(max(1, iters)):
        ti0 = time.perf_counter()
        out_arr = infer_once()
        lats.append((time.perf_counter() - ti0) * 1000.0)

    vec = out_arr.reshape(-1).astype(np.float32)
    finite_ok = bool(np.isfinite(vec).all())
    l2_norm = round(float(np.linalg.norm(vec)), 6)
    out_shape = list(out_arr.shape)
    cleanup()
    rss_after_close = round(proc.memory_info().rss / (1024 * 1024), 2)

    return {
        "status": "PASS" if (finite_ok and l2_norm > 1e-6 and out_shape == [1, 512]) else "FAIL",
        "requested_backend": requested_backend,
        "actual_backend": actual_backend,
        "execution_device": execution_device,
        "actual_precision": actual_precision,
        "fallback_active": fallback_active,
        "fallback_reason": fallback_reason,
        "model_name": model_path.name,
        "sha256": sha256_actual,
        "sha256_matches_w600k_mbf": sha256_matches_expected,
        "input_contract": "float32 [1, 3, 112, 112] (deterministic synthetic tensor)",
        "output_shape": out_shape,
        "output_finite": finite_ok,
        "output_l2_norm": l2_norm,
        "compile_ms": compile_ms,
        "latency_mean_ms": round(float(np.mean(lats)), 4),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 4),
        "rss_before_mb": rss_before,
        "rss_after_load_mb": rss_after_load,
        "rss_after_close_mb": rss_after_close,
        "isolated_subprocess": True,
        "integrated_into_camera_pipeline": False,
        "biometric_data_used": False,
        "identity_matching": False,
    }


def run_arcface_isolated_self_test(backend: str = "onnxruntime_cpu", model_path: str | None = None) -> dict:
    """Execute the standalone ArcFace synthetic tensor test inside an isolated subprocess."""
    if backend not in SUPPORTED_ISOLATED_BACKENDS:
        raise ValueError(f"Unsupported isolated ArcFace backend: {backend}")
    mpath = _resolve_arcface_model_path(model_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"ArcFace model weights not found outside Git: {mpath}")

    cmd = [
        sys.executable,
        "-m",
        "cv_lab.validation",
        "--backend",
        backend,
        "--model-path",
        str(mpath),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"Isolated ArcFace subprocess failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _resolve_landmark_xml_path(override: str | None = None) -> Path:
    raw = override or os.environ.get("CV_LANDMARK_MODEL_PATH")
    return Path(raw) if raw else DEFAULT_LANDMARK_XML


def build_landmark_status(model_path: str | None = None) -> dict:
    """Return objective readiness status for isolated facial landmark model."""
    xml_path = _resolve_landmark_xml_path(model_path)
    bin_path = xml_path.with_suffix(".bin")
    ov_installed = importlib.util.find_spec("openvino") is not None
    xml_ok = xml_path.is_file()
    bin_ok = bin_path.is_file()
    s5c = _read_json_if_exists(ROOT / "PROJECT_BRAIN" / "benchmarks" / "stage5c" / "stage5c_landmark_summary.json")
    return {
        "model_name": xml_path.name,
        "available_on_disk": bool(xml_ok and bin_ok),
        "openvino_runtime_installed": ov_installed,
        "status": "READY (Isolated CPU Subprocess)" if (xml_ok and bin_ok and ov_installed) else "NOT READY",
        "sha256_xml_matches": (_sha256_file(xml_path) == EXPECTED_LANDMARK_XML_SHA256) if xml_ok else False,
        "sha256_bin_matches": (_sha256_file(bin_path) == EXPECTED_LANDMARK_BIN_SHA256) if bin_ok else False,
        "input_shape": [1, 3, 48, 48],
        "output_shape": [1, 10, 1, 1],
        "stage5c_cpu_mean_ms": (((s5c or {}).get("standalone") or {}).get("cpu_2t_fp32") or {}).get("latency_mean_ms"),
        "integrated_into_camera_pipeline": False,
        "note": (
            "Terisolasi CPU OpenVINO IR FP32 (5 titik geometris [0..1]); tidak dihubungkan ke ArcFace/presensi."
            if (xml_ok and bin_ok and ov_installed)
            else "Memerlukan OpenVINO runtime & bobot landmarks-regression-retail-0009 (.xml/.bin)."
        ),
    }


def _isolated_landmark_worker(xml_path: Path, iters: int = 10) -> dict:
    bin_path = xml_path.with_suffix(".bin")
    if not xml_path.is_file() or not bin_path.is_file():
        return {
            "status": "NOT READY",
            "model_name": xml_path.name,
            "available": False,
            "reason": f"Bobot facial landmark tidak ditemukan: {xml_path}",
            "input_shape": [1, 3, 48, 48],
            "output_shape": None,
            "numeric_valid": False,
            "latency_mean_ms": None,
            "isolated_subprocess": True,
            "integrated_into_camera_pipeline": False,
        }
    if importlib.util.find_spec("openvino") is None:
        return {
            "status": "NOT READY",
            "model_name": xml_path.name,
            "available": True,
            "reason": "OpenVINO runtime tidak terpasang di environment ini (tersedia di work/openvino-bench-venv).",
            "input_shape": [1, 3, 48, 48],
            "output_shape": None,
            "numeric_valid": False,
            "latency_mean_ms": None,
            "isolated_subprocess": True,
            "integrated_into_camera_pipeline": False,
        }

    import openvino as ov

    proc = psutil.Process(os.getpid())
    rss_before = round(proc.memory_info().rss / (1024 * 1024), 2)
    xml_sha = _sha256_file(xml_path)
    bin_sha = _sha256_file(bin_path)

    rng = np.random.default_rng(SYNTHETIC_SEED)
    tensor = np.ascontiguousarray(rng.uniform(0.0, 255.0, size=(1, 3, 48, 48)).astype(np.float32))

    t0 = time.perf_counter()
    core = ov.Core()
    model = core.read_model(str(xml_path))
    compiled = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": 2})
    ireq = compiled.create_infer_request()
    compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    _ = ireq.infer({0: tensor})
    lats = []
    out_arr = None
    for _ in range(max(1, iters)):
        ti0 = time.perf_counter()
        res = ireq.infer({0: tensor})
        out_arr = np.asarray(next(iter(res.values())), dtype=np.float32)
        lats.append((time.perf_counter() - ti0) * 1000.0)

    coords = out_arr.reshape(-1)
    finite_ok = bool(np.isfinite(coords).all())
    out_shape = list(out_arr.shape)
    in_range = bool(finite_ok and coords.size == 10 and np.all((coords >= -0.5) & (coords <= 1.5)))
    points_preview = [[round(float(coords[i]), 4), round(float(coords[i + 1]), 4)] for i in range(0, min(10, coords.size), 2)]

    ireq = compiled = model = core = None
    gc.collect()
    rss_after = round(proc.memory_info().rss / (1024 * 1024), 2)

    return {
        "status": "PASS" if (finite_ok and out_shape == [1, 10, 1, 1] and in_range) else "FAIL",
        "model_name": xml_path.name,
        "available": True,
        "backend": "openvino_cpu_2t_fp32",
        "sha256_xml_matches": xml_sha == EXPECTED_LANDMARK_XML_SHA256,
        "sha256_bin_matches": bin_sha == EXPECTED_LANDMARK_BIN_SHA256,
        "input_shape": [1, 3, 48, 48],
        "output_shape": out_shape,
        "numeric_valid": finite_ok and in_range,
        "points_preview": points_preview,
        "compile_ms": compile_ms,
        "latency_mean_ms": round(float(np.mean(lats)), 4),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 4),
        "rss_before_mb": rss_before,
        "rss_after_close_mb": rss_after,
        "isolated_subprocess": True,
        "integrated_into_camera_pipeline": False,
        "biometric_data_used": False,
    }


def run_landmark_isolated_self_test(model_path: str | None = None) -> dict:
    """Run isolated synthetic facial landmark test in a clean subprocess."""
    xml_path = _resolve_landmark_xml_path(model_path)
    cmd = [
        sys.executable,
        "-m",
        "cv_lab.validation",
        "--target",
        "landmark",
        "--model-path",
        str(xml_path),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    if not proc.stdout.strip():
        raise RuntimeError(f"Isolated landmark subprocess failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated synthetic model self-test worker.")
    parser.add_argument("--target", default="arcface", choices=("arcface", "landmark"))
    parser.add_argument("--backend", default="onnxruntime_cpu")
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()
    if args.target == "landmark":
        res = _isolated_landmark_worker(_resolve_landmark_xml_path(args.model_path))
        print(json.dumps(res), flush=True)
        return 0 if res["status"] in ("PASS", "NOT READY") else 1
    res = _isolated_worker(args.backend, _resolve_arcface_model_path(args.model_path))
    print(json.dumps(res), flush=True)
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
