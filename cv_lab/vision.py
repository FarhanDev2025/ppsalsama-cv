"""Anonymous detection only. No identity gallery, ArcFace, or persistent descriptors."""
from dataclasses import dataclass
from pathlib import Path
import ast
import gc
import hashlib
import json
import time
import cv2
import numpy as np
import psutil

@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float

def quality(frame, detections):
    """Descriptive measurements, never an uncalibrated acceptance decision."""
    result = {"face_count": len(detections), "issues": [], "faces": [],
              "pose": "NOT IMPLEMENTED", "occlusion": "NOT IMPLEMENTED",
              "distance_meters": None, "thresholds": "NOT CALIBRATED"}
    if not detections:
        result["issues"].append("Tidak ada wajah terdeteksi.")
    if len(detections) > 1:
        result["issues"].append("Lebih dari satu wajah; uji kualitas individual memerlukan satu wajah.")
    h, w = frame.shape[:2]
    for d in detections:
        x1, y1, x2, y2 = map(int, d.box)
        x1, y1, x2, y2 = max(0,x1), max(0,y1), min(w,x2), min(h,y2)
        if x2 <= x1 or y2 <= y1:
            continue
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        result["faces"].append({
            "laplacian_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "brightness_mean": float(gray.mean()),
            "dark_fraction": float((gray < 20).mean()),
            "saturated_fraction": float((gray > 235).mean()),
            "face_width_px": x2-x1, "face_height_px": y2-y1,
            "frame_area_ratio": (x2-x1)*(y2-y1)/(w*h),
            "detection_confidence": d.confidence})
    return result

def checked_model(manifest_path, expected_family):
    p = Path(manifest_path).resolve()
    manifest = json.loads(p.read_text(encoding="utf-8"))
    if manifest.get("family") != expected_family:
        raise ValueError("Model family mismatch")
    for key in ("source_url", "license", "sha256", "file"):
        if not manifest.get(key):
            raise ValueError(f"Missing model provenance: {key}")
    if manifest.get("license_reviewed") is not True:
        raise ValueError("Model license has not been reviewed")
    model = (p.parent / manifest["file"]).resolve()
    if not model.is_relative_to(p.parent) or model.suffix.lower() != ".onnx":
        raise ValueError("Model must be a local ONNX file inside manifest directory")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != manifest["sha256"]:
        raise ValueError("Model checksum mismatch")
    return model, manifest

def letterbox(frame, size):
    h, w = frame.shape[:2]
    ratio = min(size/w, size/h)
    nw, nh = round(w*ratio), round(h*ratio)
    dx, dy = (size-nw)//2, (size-nh)//2
    canvas = np.full((size,size,3), 114, np.uint8)
    canvas[dy:dy+nh,dx:dx+nw] = cv2.resize(frame, (nw,nh))
    tensor = np.ascontiguousarray(canvas[:,:,::-1].transpose(2,0,1)[None], dtype=np.float32)/255
    return tensor, ratio, dx, dy

def decode(raw, shape, ratio, dx, dy, confidence=.4, iou=.45):
    """Explicit contract: one face class, [1,5,N], xywh plus probability, no objectness."""
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 5:
        raise ValueError("Unsupported YOLO output: expected [1,5,N]")
    rows = raw[0].T
    rows = rows[np.isfinite(rows).all(axis=1)]
    rows = rows[(rows[:,4] >= confidence) & (rows[:,4] <= 1)]
    h,w = shape[:2]
    boxes, scores = [], []
    for cx,cy,bw,bh,score in rows:
        x1 = max(0., min(float(w), (float(cx-bw/2)-dx)/ratio))
        y1 = max(0., min(float(h), (float(cy-bh/2)-dy)/ratio))
        x2 = max(0., min(float(w), (float(cx+bw/2)-dx)/ratio))
        y2 = max(0., min(float(h), (float(cy+bh/2)-dy)/ratio))
        if x2-x1 >= 1 and y2-y1 >= 1:
            boxes.append([x1,y1,x2-x1,y2-y1]); scores.append(float(score))
    if not boxes:
        return []
    indices = np.asarray(cv2.dnn.NMSBoxes(boxes,scores,confidence,iou)).reshape(-1)
    return [Detection((boxes[i][0], boxes[i][1], boxes[i][0]+boxes[i][2],
                       boxes[i][1]+boxes[i][3]), scores[i]) for i in indices]

SUPPORTED_BACKENDS = ("onnxruntime_cpu", "openvino_gpu_fp32")
MIN_GPU_AVAIL_RAM_MB = 350.0


class FaceDetector:
    def __init__(self, manifest_path, backend="onnxruntime_cpu", min_gpu_avail_ram_mb=MIN_GPU_AVAIL_RAM_MB):
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported detector backend: {backend}")
        path, meta = checked_model(manifest_path, "YOLOv8-face")
        if meta.get("output_contract") != "1x5xN_xywh_face_probability":
            raise ValueError("Unsupported detector contract")
        self.size = int(meta["input_size"])
        if self.size < 160 or self.size > 1280 or self.size % 32:
            raise ValueError("Input size must be a multiple of 32 from 160 to 1280")
        self.confidence = float(meta.get('confidence_threshold', .4))
        self.iou = float(meta.get('nms_iou_threshold', .45))
        if not (0 < self.confidence < 1 and 0 < self.iou < 1):
            raise ValueError('Confidence and IoU thresholds must be between zero and one')

        self.manifest_path = str(manifest_path)
        self.requested_backend = backend
        self.actual_backend = None
        self.session = None
        self._ov_core = None
        self._ov_compiled = None
        self._ov_req = None
        self.input = None
        self.threads = 2
        expected_shape = (1, 5, 21*(self.size//32)**2)
        fallback_active = False
        fallback_reason = None

        if backend == "openvino_gpu_fp32":
            ok, err = self._init_openvino_gpu_fp32(path, meta, expected_shape, min_gpu_avail_ram_mb)
            if not ok:
                self.close()
                fallback_active = True
                fallback_reason = err
                self._init_onnxruntime_cpu(path, meta, expected_shape, fallback_active=True, fallback_reason=fallback_reason)
        else:
            self._init_onnxruntime_cpu(path, meta, expected_shape, fallback_active=False, fallback_reason=None)

    def _init_onnxruntime_cpu(self, path, meta, expected_shape, fallback_active=False, fallback_reason=None):
        import onnxruntime as ort
        t0 = time.perf_counter()
        self.threads = 2
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        spec = self.session.get_inputs()[0]
        if spec.type != "tensor(float)" or spec.shape != [1,3,self.size,self.size]:
            raise ValueError("Expected static float32 NCHW detector input")
        self.input = spec.name
        outputs = self.session.get_outputs()
        if len(outputs) != 1 or outputs[0].type != 'tensor(float)' or tuple(outputs[0].shape) != expected_shape:
            raise ValueError(f'Expected YOLOv8-face output float32 {expected_shape}')
        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get('task') != 'detect' or ast.literal_eval(metadata.get('names','{}')) != {0:'face'}:
            raise ValueError('ONNX metadata must declare detection with one face class')
        compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        warmup = self.session.run(None, {self.input: np.zeros((1,3,self.size,self.size),np.float32)})[0]
        if warmup.shape != expected_shape or not np.isfinite(warmup).all():
            raise ValueError('Model startup inference returned an invalid tensor')
        self.actual_backend = "onnxruntime_cpu"
        self.info = {
            'name': path.stem, 'sha256': meta['sha256'],
            'provider': self.session.get_providers()[0], 'input_size': self.size,
            'threads': self.threads, 'confidence_threshold': self.confidence,
            'nms_iou_threshold': self.iou, 'threshold_validation': 'NOT CALIBRATED',
            'model_license': metadata.get('license'),
            'startup_smoke_test': 'PASS — blank tensor; not an accuracy test',
            'requested_backend': self.requested_backend,
            'actual_backend': self.actual_backend,
            'execution_device': 'CPU',
            'actual_precision': 'FP32',
            'fallback_active': bool(fallback_active),
            'fallback_reason': fallback_reason,
            'compile_ms': compile_ms,
        }

    def _init_openvino_gpu_fp32(self, path, meta, expected_shape, min_gpu_avail_ram_mb):
        try:
            avail_mb = psutil.virtual_memory().available / (1024 ** 2)
            if avail_mb < float(min_gpu_avail_ram_mb):
                return False, f"Insufficient available RAM for OpenVINO GPU ({avail_mb:.1f} MiB < {float(min_gpu_avail_ram_mb):.0f} MiB)"
            try:
                import openvino as ov
            except Exception as exc:
                return False, f"OpenVINO package unavailable: {type(exc).__name__}: {exc}"
            t0 = time.perf_counter()
            core = ov.Core()
            if "GPU" not in core.available_devices:
                return False, f"OpenVINO GPU device not detected (available: {list(core.available_devices)})"
            compiled = core.compile_model(
                str(path),
                "GPU",
                {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"},
            )
            inp = compiled.input(0)
            out = compiled.output(0)
            if list(inp.shape) != [1, 3, self.size, self.size] or tuple(out.shape) != expected_shape:
                return False, f"OpenVINO tensor contract mismatch: in={list(inp.shape)} out={tuple(out.shape)}"
            try:
                prec_prop = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
            except Exception as exc:
                return False, f"Cannot verify OpenVINO precision property: {exc}"
            if "float32" not in prec_prop.lower() and "f32" not in prec_prop.lower():
                return False, f"OpenVINO GPU precision fell back to non-FP32 ({prec_prop}); silent FP16 disallowed"
            try:
                exec_dev = str(compiled.get_property("EXECUTION_DEVICES"))
            except Exception as exc:
                return False, f"Cannot verify OpenVINO execution device: {exc}"
            if "gpu" not in exec_dev.lower():
                return False, f"OpenVINO did not execute on GPU (device={exec_dev})"
            req = compiled.create_infer_request()
            compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            res = req.infer({0: np.zeros((1, 3, self.size, self.size), np.float32)})
            warmup = next(iter(res.values()))
            if warmup.shape != expected_shape or not np.isfinite(warmup).all():
                return False, "OpenVINO GPU startup inference returned an invalid tensor"
            self._ov_core = core
            self._ov_compiled = compiled
            self._ov_req = req
            self.threads = None
            self.actual_backend = "openvino_gpu_fp32"
            self.info = {
                'name': path.stem, 'sha256': meta['sha256'],
                'provider': 'OpenVINO_GPU_FP32', 'input_size': self.size,
                'threads': None, 'confidence_threshold': self.confidence,
                'nms_iou_threshold': self.iou, 'threshold_validation': 'NOT CALIBRATED',
                'model_license': meta.get('license'),
                'startup_smoke_test': 'PASS — blank tensor; not an accuracy test',
                'requested_backend': self.requested_backend,
                'actual_backend': self.actual_backend,
                'execution_device': exec_dev,
                'actual_precision': 'FP32',
                'fallback_active': False,
                'fallback_reason': None,
                'compile_ms': compile_ms,
            }
            return True, None
        except Exception as exc:
            return False, f"OpenVINO GPU initialization failed: {type(exc).__name__}: {exc}"

    def detect(self, frame):
        tensor, ratio, dx, dy = letterbox(frame, self.size)
        if self.actual_backend == "openvino_gpu_fp32":
            res = self._ov_req.infer({0: tensor})
            raw = next(iter(res.values()))
        else:
            raw = self.session.run(None, {self.input: tensor})[0]
        return decode(raw, frame.shape, ratio, dx, dy, self.confidence, self.iou)

    def close(self):
        self.session = None
        self._ov_req = None
        self._ov_compiled = None
        self._ov_core = None
        gc.collect()

class AnonymousTracker:
    """Session-ephemeral anonymous Deep SORT tracker.

    Default (manifest_path=None): spatial-temporal Kalman/IoU association only.
    No face crops, no face appearance descriptors, and no identity matching.

    Manifest-gated (manifest_path!=None): generic non-biometric appearance ONNX
    descriptor only; explicitly rejects ImageNet 1000-class classification heads.
    """

    _NEUTRAL_EMBED = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def __init__(self, manifest_path=None, max_age=15, n_init=3, nn_budget=30, max_iou_distance=0.7):
        from deep_sort_realtime.deepsort_tracker import DeepSort
        self.session = None
        self.input = None
        self.mode = "spatial_temporal" if manifest_path is None else "generic_appearance"
        self.max_age = int(max_age)
        self.n_init = int(n_init)
        self.nn_budget = int(nn_budget)
        self.max_iou_distance = float(max_iou_distance)
        self.tracker = DeepSort(
            max_age=self.max_age,
            n_init=self.n_init,
            nn_budget=self.nn_budget,
            max_iou_distance=self.max_iou_distance,
            max_cosine_distance=0.2,
            embedder=None,
        )

        if manifest_path is not None:
            import onnxruntime as ort
            path, meta = checked_model(manifest_path, "MobileNetV2-ImageNet-features")
            if meta.get("input_contract") != "RGB_NCHW_224_IMAGENET":
                raise ValueError("Unsupported appearance model preprocessing")
            if meta.get("output_contract") != "feature_descriptor_vector":
                raise ValueError("Appearance model must declare output_contract='feature_descriptor_vector' (not classification logits)")
            if meta.get("non_biometric_only") is not True:
                raise ValueError("Generic appearance model must declare non_biometric_only=true")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            spec = self.session.get_inputs()[0]
            if spec.type != "tensor(float)" or spec.shape != [1, 3, 224, 224]:
                raise ValueError("Expected static float32 [1,3,224,224] appearance input")
            outputs = self.session.get_outputs()
            if len(outputs) != 1 or outputs[0].type != "tensor(float)":
                raise ValueError("Expected single float32 feature output tensor")
            out_shape = outputs[0].shape
            if isinstance(out_shape[-1], int) and out_shape[-1] == 1000:
                raise ValueError("Rejected 1000-class classification output; not a validated feature descriptor")
            self.input = spec.name
            warmup = self.session.run(None, {self.input: np.zeros((1, 3, 224, 224), np.float32)})[0].reshape(-1)
            if warmup.size < 16 or warmup.size == 1000 or not np.isfinite(warmup).all():
                raise ValueError("Appearance model startup inference returned invalid features")
            self.info = {
                "mode": self.mode,
                "library": "deep-sort-realtime 1.3.2",
                "appearance_model": path.stem,
                "sha256": meta["sha256"],
                "provider": self.session.get_providers()[0],
                "input_contract": meta["input_contract"],
                "output_contract": meta["output_contract"],
                "face_descriptors_used": False,
                "non_biometric_only": True,
                "identity_matching": False,
                "max_age": self.max_age,
                "n_init": self.n_init,
                "nn_budget": self.nn_budget,
                "max_iou_distance": self.max_iou_distance,
                "startup_smoke_test": "PASS — blank tensor & synthetic motion warmup; field tracking NOT TESTED",
            }
        else:
            # Deterministic synthetic motion warmup for spatial-temporal tracker
            for step in range(self.n_init):
                self.tracker.update_tracks(
                    [([100 + step * 2, 100, 60, 60], 0.9, "object")],
                    embeds=[self._NEUTRAL_EMBED],
                )
            self.tracker.delete_all_tracks()
            self.info = {
                "mode": self.mode,
                "library": "deep-sort-realtime 1.3.2",
                "appearance_model": "NONE — spatial-temporal Kalman/IoU only",
                "sha256": None,
                "provider": "CPU (Kalman/IoU)",
                "face_descriptors_used": False,
                "identity_matching": False,
                "max_age": self.max_age,
                "n_init": self.n_init,
                "nn_budget": self.nn_budget,
                "max_iou_distance": self.max_iou_distance,
                "startup_smoke_test": "PASS — synthetic motion warmup; field tracking NOT TESTED",
            }

    def update(self, frame, detections):
        if self.tracker is None:
            raise RuntimeError("Tracker has been closed")
        raw, embeddings = [], []
        h, w = frame.shape[:2]
        for d in detections:
            x1, y1, x2, y2 = map(int, d.box)
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            if x2 <= x1 or y2 <= y1:
                continue
            if self.session is not None:
                crop = cv2.resize(frame[y1:y2, x1:x2], (224, 224))[:, :, ::-1].astype(np.float32) / 255
                crop = (crop - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
                tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None])
                embedding = self.session.run(None, {self.input: tensor})[0].reshape(-1)
                norm = np.linalg.norm(embedding)
                if embedding.size < 16 or not np.isfinite(embedding).all() or norm < 1e-8:
                    raise ValueError("Invalid appearance features")
                embeddings.append(embedding / norm)
            else:
                embeddings.append(self._NEUTRAL_EMBED)
            raw.append(([x1, y1, x2 - x1, y2 - y1], d.confidence, "face"))
        tracks = self.tracker.update_tracks(raw, embeds=embeddings)
        return [{"track_id": str(t.track_id), "box": t.to_ltrb().tolist(),
                 "detection_confidence": t.get_det_conf()}
                for t in tracks if t.is_confirmed() and t.time_since_update == 0]

    def reset(self):
        if self.tracker is not None:
            self.tracker.delete_all_tracks()

    def close(self):
        self.reset()
        self.session = None
        self.tracker = None
        gc.collect()

