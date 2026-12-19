"""Local CPU-only ArcFace + 5-point facial landmark recognizer (no GPU co-residency).

Hard runtime constraints honored:
- Never executes w600k_mbf.onnx on OpenVINO GPU (avoids dual-GPU crash 0xC0000005, D049).
- Runs landmarks-regression-retail-0009 and w600k_mbf.onnx on CPU 2 threads FP32
  (single ov.Core when OpenVINO is available; safe onnxruntime CPU fallback).
- Extracts and matches L2-normalized 512-dim float32 vectors only; never saves raw face images.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOCAL_ARCFACE_PATH = ROOT / "models" / "eval_models" / "arcface" / "w600k_mbf.onnx"
LEGACY_ARCFACE_PATH = ROOT.parent.parent / "work" / "eval_models" / "arcface" / "w600k_mbf.onnx"
DEFAULT_ARCFACE_PATH = LOCAL_ARCFACE_PATH if LOCAL_ARCFACE_PATH.is_file() else LEGACY_ARCFACE_PATH
LOCAL_LANDMARK_XML_PATH = (
    ROOT / "models" / "eval_models" / "landmark" / "landmarks-regression-retail-0009.xml"
)
LEGACY_LANDMARK_XML_PATH = (
    ROOT.parent.parent / "work" / "eval_models" / "landmark" / "landmarks-regression-retail-0009.xml"
)
DEFAULT_LANDMARK_XML_PATH = (
    LOCAL_LANDMARK_XML_PATH if LOCAL_LANDMARK_XML_PATH.is_file() else LEGACY_LANDMARK_XML_PATH
)

# Canonical 5-point ArcFace 112x112 destination coordinates (left eye, right eye, nose, left mouth, right mouth)
ARCFACE_DST_5PT = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size != 512 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


class FaceRecognizer:
    """Thread-safe local 5-point landmark alignment + ArcFace MobileFaceNet CPU 2t FP32 recognizer."""

    def __init__(
        self,
        arcface_path: str | Path | None = None,
        landmark_xml_path: str | Path | None = None,
        threads: int = 2,
    ):
        self._lock = threading.Lock()
        self.threads = int(threads)
        self.arcface_path = Path(
            arcface_path or os.environ.get("CV_ARCFACE_MODEL_PATH") or DEFAULT_ARCFACE_PATH
        )
        self.landmark_xml_path = Path(
            landmark_xml_path or os.environ.get("CV_LANDMARK_MODEL_PATH") or DEFAULT_LANDMARK_XML_PATH
        )
        self.landmark_bin_path = self.landmark_xml_path.with_suffix(".bin")

        self._ov_core = None
        self._ov_arc_req = None
        self._ov_arc_compiled = None
        self._ov_lm_req = None
        self._ov_lm_compiled = None
        self._ort_session = None
        self._ort_input_name = None
        self._ort_output_name = None

        self.backend = "unavailable"
        self.landmark_available = False
        self.available = False
        self.last_alignment_used = "none"
        self.load_error = None

        self._load_models()

    def _load_models(self) -> None:
        if not self.arcface_path.is_file():
            self.load_error = f"ArcFace weights not found: {self.arcface_path}"
            return

        ov_available = importlib.util.find_spec("openvino") is not None
        if ov_available:
            try:
                import openvino as ov

                # Single ov.Core strictly on CPU 2 threads FP32 (never GPU)
                core = ov.Core()
                arc_model = core.read_model(str(self.arcface_path))
                arc_model.reshape({arc_model.inputs[0].any_name: [1, 3, 112, 112]})
                arc_compiled = core.compile_model(
                    arc_model,
                    "CPU",
                    {"INFERENCE_NUM_THREADS": self.threads, "INFERENCE_PRECISION_HINT": "f32"},
                )
                self._ov_arc_compiled = arc_compiled
                self._ov_arc_req = arc_compiled.create_infer_request()
                self._ov_core = core
                self.backend = "openvino_cpu_2t_fp32"
                self.available = True

                if self.landmark_xml_path.is_file() and self.landmark_bin_path.is_file():
                    try:
                        lm_model = core.read_model(str(self.landmark_xml_path))
                        lm_compiled = core.compile_model(
                            lm_model,
                            "CPU",
                            {"INFERENCE_NUM_THREADS": self.threads},
                        )
                        self._ov_lm_compiled = lm_compiled
                        self._ov_lm_req = lm_compiled.create_infer_request()
                        self.landmark_available = True
                    except Exception:
                        self._ov_lm_compiled = None
                        self._ov_lm_req = None
                        self.landmark_available = False
                return
            except Exception as exc:
                self.load_error = f"OpenVINO CPU load failed, trying ONNX Runtime CPU: {exc}"
                self._ov_core = self._ov_arc_compiled = self._ov_arc_req = None
                self._ov_lm_compiled = self._ov_lm_req = None

        # Safe fallback: ONNX Runtime CPU 2 threads FP32 (e.g., inside .venv without openvino)
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(self.arcface_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._ort_session = sess
            self._ort_input_name = sess.get_inputs()[0].name
            self._ort_output_name = sess.get_outputs()[0].name
            self.backend = "onnxruntime_cpu_2t_fp32"
            self.available = True
            self.load_error = None
        except Exception as exc:
            self.available = False
            self.backend = "unavailable"
            self.load_error = f"Failed to initialize FaceRecognizer: {exc}"

    def _estimate_5pt_landmarks(self, frame: np.ndarray, bbox_xyxy) -> np.ndarray | None:
        if not self.landmark_available or self._ov_lm_req is None:
            return None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox_xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None

        crop = frame[y1:y2, x1:x2]
        resized = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_LINEAR)
        tensor = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32)
        res = self._ov_lm_req.infer({0: tensor})
        out = np.asarray(next(iter(res.values())), dtype=np.float32).reshape(-1)
        if out.size != 10 or not np.isfinite(out).all():
            return None

        # Normalized coords in bbox crop; filter wildly out-of-bounds estimates
        if np.any((out < -0.25) | (out > 1.25)):
            return None

        cw = float(x2 - x1)
        ch = float(y2 - y1)
        pts = np.empty((5, 2), dtype=np.float32)
        pts[:, 0] = x1 + out[0::2] * cw
        pts[:, 1] = y1 + out[1::2] * ch
        return pts

    def _align_face_112(self, frame: np.ndarray, bbox_xyxy) -> tuple[np.ndarray | None, str]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        if x2 <= x1 or y2 <= y1:
            return None, "invalid_bbox"

        src_pts = self._estimate_5pt_landmarks(frame, (x1, y1, x2, y2))
        if src_pts is not None:
            matrix, _ = cv2.estimateAffinePartial2D(src_pts, ARCFACE_DST_5PT, method=cv2.LMEDS)
            if matrix is not None and np.isfinite(matrix).all():
                aligned = cv2.warpAffine(
                    frame,
                    matrix,
                    (112, 112),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )
                return aligned, "landmark_5pt_affine"

        # Fallback: padded square crop around bbox resized to 112x112
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(bw, bh) * 1.15
        sx1 = max(0, int(round(cx - side * 0.5)))
        sy1 = max(0, int(round(cy - side * 0.5)))
        sx2 = min(w, int(round(cx + side * 0.5)))
        sy2 = min(h, int(round(cy + side * 0.5)))
        if sx2 - sx1 < 4 or sy2 - sy1 < 4:
            return None, "invalid_crop"
        crop = frame[sy1:sy2, sx1:sx2]
        resized = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_LINEAR)
        return resized, "bbox_padded_fallback"

    def extract_embedding(self, frame: np.ndarray, bbox_xyxy) -> np.ndarray | None:
        if not self.available or frame is None or getattr(frame, "ndim", 0) != 3:
            return None
        with self._lock:
            aligned, align_mode = self._align_face_112(frame, bbox_xyxy)
            if aligned is None:
                return None
            self.last_alignment_used = align_mode

            # RGB NCHW float32 normalized as (pixel - 127.5) / 127.5
            rgb = aligned[:, :, ::-1].astype(np.float32)
            normed = (rgb - 127.5) / 127.5
            tensor = np.ascontiguousarray(normed.transpose(2, 0, 1)[None], dtype=np.float32)

            if self._ov_arc_req is not None:
                res = self._ov_arc_req.infer({0: tensor})
                raw_vec = next(iter(res.values()))
            elif self._ort_session is not None:
                raw_vec = self._ort_session.run([self._ort_output_name], {self._ort_input_name: tensor})[0]
            else:
                return None

            return _l2_normalize(raw_vec)

    @staticmethod
    def match(
        embedding: np.ndarray | None,
        gallery: dict[str, np.ndarray | list[float]],
        threshold: float = 0.45,
    ) -> tuple[str, float]:
        if embedding is None or not gallery:
            return "Unknown", 0.0
        q = _l2_normalize(embedding)
        if q is None:
            return "Unknown", 0.0

        best_id = "Unknown"
        best_score = -1.0
        for pid, raw_ref in gallery.items():
            ref = _l2_normalize(np.asarray(raw_ref, dtype=np.float32))
            if ref is None:
                continue
            score = float(np.dot(q, ref))
            if score > best_score:
                best_score = score
                best_id = pid

        if best_score < 0.0 and best_id == "Unknown":
            return "Unknown", 0.0
        if best_score >= float(threshold):
            return best_id, round(best_score, 4)
        return "Unknown", round(best_score, 4)

    def info(self) -> dict:
        return {
            "available": self.available,
            "backend": self.backend,
            "threads": self.threads,
            "landmark_available": self.landmark_available,
            "model_name": self.arcface_path.name if self.arcface_path else None,
            "last_alignment_used": self.last_alignment_used,
            "load_error": self.load_error,
        }

    def close(self) -> None:
        with self._lock:
            self._ov_arc_req = None
            self._ov_arc_compiled = None
            self._ov_lm_req = None
            self._ov_lm_compiled = None
            self._ov_core = None
            self._ort_session = None
            self.available = False
            gc.collect()
