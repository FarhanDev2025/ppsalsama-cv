from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import threading
import time
import uuid
import cv2
import numpy as np
import psutil
from .vision import SUPPORTED_BACKENDS, quality

V1_METRIC_FIELDS = (
    "timestamp", "mode", "read_ms", "detection_ms", "tracking_ms",
    "processing_ms", "loop_ms", "rss_mb", "process_cpu_percent",
    "frame_width", "frame_height", "face_count", "detector_name",
    "detector_provider", "detector_input_size", "detector_threads",
    "detector_confidence_threshold", "detector_nms_iou_threshold",
)
V2_EXTRA_FIELDS = (
    "requested_backend", "actual_backend", "execution_device",
    "actual_precision", "fallback_active", "fallback_reason",
    "ai_inference_count", "runtime_compile_ms",
)

@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1920
    height: int = 1080
    fps: int = 30

class Engine:
    def __init__(self, capture_factory=None, preview_target_fps=20.0):
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.ai_event = threading.Event()
        self.frame_cond = threading.Condition(self.lock)
        self.thread = None
        self.ai_thread = None
        self.capture_factory = capture_factory or (lambda i: cv2.VideoCapture(i, cv2.CAP_DSHOW))
        self.preview_target_fps = float(preview_target_fps)
        self.config = CameraConfig()
        self.mode = "monitoring"
        self.detector = self.tracker = None
        self.detector_manifest = None
        self.tracker_manifest = None
        self.requested_backend = "onnxruntime_cpu"
        self.model_status = {"yolov8": "NOT LOADED", "deep_sort": "NOT LOADED",
                             "arcface": "NOT IMPLEMENTED — outside delivered scope"}
        self.state = "stopped"
        self.error = None
        self.jpeg = None
        self.frame_seq = 0
        self.observation = None
        self._ai_pending = None
        self._ai_result = None
        self.metrics = deque(maxlen=1800)
        self.events = deque(maxlen=100)
        self.process = psutil.Process()
        self.process.cpu_percent(None)
        self.started = None
        self.ended = None
        self.total_frames = 0
        self.ai_frames = 0
        self.ai_started = None
        self.ai_ended = None
        self.generation = 0
        self.session = None
        self.negotiated = None
        self.face_recognizer = None
        self.face_gallery = {}
        self.identity_threshold = 0.45
        self.identity_reverify_interval = 8
        self._track_identity_cache = {}
        self._latest_raw_frame = None

    def log(self, message):
        self.events.append({"at": datetime.now(timezone.utc).isoformat(), "message": message})

    def start(self, config):
        with self.lock:
            if (self.thread and self.thread.is_alive()) or (self.ai_thread and self.ai_thread.is_alive()):
                raise RuntimeError("Camera worker is still running")
            self.config = config
            self.stop_event.clear()
            self.ai_event.clear()
            self.metrics.clear()
            self.total_frames = 0
            self.ai_frames = 0
            self.started = time.perf_counter()
            self.ended = None
            self.ai_started = time.perf_counter() if self.mode == "lab_active" else None
            self.ai_ended = None
            self.session = uuid.uuid4().hex
            self.jpeg = self.observation = self.error = self.negotiated = None
            self._ai_pending = self._ai_result = None
            self._latest_raw_frame = None
            self._track_identity_cache.clear()
            self.state = "opening"
            self.ai_thread = threading.Thread(target=self._run_ai, daemon=True, name="cv-ai")
            self.ai_thread.start()
            self.thread = threading.Thread(target=self._run, daemon=True, name="cv-camera")
            self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.ai_event.set()
        with self.frame_cond:
            self.frame_cond.notify_all()
        thread = self.thread
        ai_thread = self.ai_thread
        if thread:
            thread.join(timeout=3)
        if ai_thread:
            ai_thread.join(timeout=3)
        with self.lock:
            if (thread and thread.is_alive()) or (ai_thread and ai_thread.is_alive()):
                self.state = "stop_pending"
                raise RuntimeError("Driver is blocked; stop pending. Do not start another worker.")
            if self.tracker is not None:
                self.tracker.reset()
            self.state = "stopped"
            self.jpeg = self.observation = None
            self._ai_pending = self._ai_result = None
            self._latest_raw_frame = None
            self._track_identity_cache.clear()
            self.frame_cond.notify_all()

    def set_mode(self, mode):
        if mode not in ("monitoring", "lab_active"):
            raise ValueError("Unknown mode")
        with self.lock:
            if mode == "lab_active" and self.detector is None:
                raise RuntimeError("Load a verified YOLOv8 face model first")
            now = time.perf_counter()
            if self.mode == "lab_active" and mode != "lab_active" and self.ai_started is not None:
                self.ai_ended = now
            self.mode = mode
            self.generation += 1
            self.session = uuid.uuid4().hex
            self.observation = None
            self._ai_pending = None
            self._ai_result = None
            self._track_identity_cache.clear()
            if self.tracker is not None:
                self.tracker.reset()
            if mode == "lab_active":
                self.ai_frames = 0
                self.ai_started = now if (self.thread and self.thread.is_alive()) else None
                self.ai_ended = None

    def load_models(self, detector_manifest, tracker_manifest=None, backend=None):
        from .vision import FaceDetector, AnonymousTracker
        req_backend = backend or self.requested_backend or "onnxruntime_cpu"
        if req_backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported detector backend: {req_backend}")
        with self.lock:
            if (self.thread and self.thread.is_alive()) or (self.ai_thread and self.ai_thread.is_alive()):
                raise RuntimeError("Stop camera before loading models")
            if self.detector is not None and hasattr(self.detector, "close"):
                self.detector.close()
            if self.tracker is not None and hasattr(self.tracker, "close"):
                self.tracker.close()
            self.detector = None
            self.tracker = None
            gc.collect()
            detector = FaceDetector(detector_manifest, backend=req_backend)
            tracker = AnonymousTracker(tracker_manifest)
            self.detector, self.tracker = detector, tracker
            self.detector_manifest = str(detector_manifest)
            self.tracker_manifest = str(tracker_manifest) if tracker_manifest else None
            self.requested_backend = req_backend
            self.generation += 1
            self.session = uuid.uuid4().hex
            self.observation = None
            self._ai_pending = self._ai_result = None
            self.model_status["yolov8"] = "READY — startup inference passed; accuracy NOT TESTED"
            t_info = getattr(tracker, "info", {}) or {}
            if t_info.get("mode") == "spatial_temporal":
                self.model_status["deep_sort"] = "READY — spatial-temporal Kalman/IoU; no face descriptors; field tracking NOT TESTED"
            else:
                self.model_status["deep_sort"] = "READY — generic appearance ONNX; non-biometric only; field tracking NOT TESTED"
            info = getattr(detector, "info", {}) or {}
            if info.get("fallback_active"):
                self.log(
                    f"Backend fallback: requested {info.get('requested_backend')} -> "
                    f"active {info.get('actual_backend')} ({info.get('fallback_reason')})"
                )
            else:
                self.log(
                    f"Detector loaded: backend={info.get('actual_backend')}, "
                    f"device={info.get('execution_device')}, precision={info.get('actual_precision')}; "
                    f"tracker={t_info.get('mode')}"
                )

    def close(self):
        try:
            self.stop()
        except RuntimeError:
            pass
        with self.lock:
            if self.detector is not None and hasattr(self.detector, "close"):
                self.detector.close()
            if self.tracker is not None and hasattr(self.tracker, "close"):
                self.tracker.close()
            if self.face_recognizer is not None and hasattr(self.face_recognizer, "close"):
                self.face_recognizer.close()
            self.detector = None
            self.tracker = None
            self.face_recognizer = None
            gc.collect()

    def load_face_recognizer(self, arcface_path=None, landmark_xml_path=None):
        from .face_recognition import FaceRecognizer

        rec = FaceRecognizer(arcface_path=arcface_path, landmark_xml_path=landmark_xml_path)
        with self.lock:
            old = self.face_recognizer
            self.face_recognizer = rec
            self._track_identity_cache.clear()
        if old is not None and hasattr(old, "close"):
            old.close()
        self.log(
            f"FaceRecognizer initialized: available={rec.available}, backend={rec.backend}, landmark={rec.landmark_available}"
        )
        return rec

    def set_gallery(self, gallery: dict[str, list[float]] | None) -> None:
        normalized: dict[str, np.ndarray] = {}
        for pid, raw in (gallery or {}).items():
            arr = np.asarray(raw, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr)) if arr.size == 512 and np.isfinite(arr).all() else 0.0
            if norm > 1e-8:
                normalized[str(pid)] = (arr / norm).astype(np.float32)
        with self.lock:
            self.face_gallery = normalized
            self._track_identity_cache.clear()

    def get_latest_raw_frame(self):
        with self.lock:
            return self._latest_raw_frame.copy() if self._latest_raw_frame is not None else None

    def set_backend(self, backend):
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported detector backend: {backend}")
        with self.lock:
            if (self.thread and self.thread.is_alive()) or (self.ai_thread and self.ai_thread.is_alive()):
                raise RuntimeError("Stop camera before changing backend")
            if not self.detector_manifest:
                raise RuntimeError("No detector manifest loaded")
            self.load_models(self.detector_manifest, self.tracker_manifest, backend=backend)
            return getattr(self.detector, "info", None)

    def wait_for_frame(self, last_seq, timeout=0.5):
        """Wait until a newer JPEG frame is available or camera stops."""
        with self.frame_cond:
            if self.frame_seq == last_seq and not self.stop_event.is_set() and self.state in ("opening", "running", "reconnecting"):
                self.frame_cond.wait(timeout=timeout)
            return self.frame_seq, self.jpeg, self.state

    def _run_ai(self):
        """Asynchronous latest-frame AI worker. Never queues stale frames."""
        last_generation = -1
        try:
            while not self.stop_event.is_set():
                self.ai_event.wait(timeout=0.2)
                self.ai_event.clear()
                if self.stop_event.is_set():
                    break
                with self.lock:
                    pending = self._ai_pending
                    self._ai_pending = None
                    mode = self.mode
                    generation = self.generation
                    session = self.session
                if pending is None or mode != "lab_active":
                    continue
                item_gen, item_session, frame = pending
                if item_gen != generation or item_session != session:
                    continue
                if generation != last_generation:
                    if self.tracker:
                        self.tracker.reset()
                    last_generation = generation
                t = time.perf_counter()
                detections = self.detector.detect(frame)
                detection_ms = (time.perf_counter() - t) * 1000
                tracks = []
                tracking_ms = 0.0
                if self.tracker:
                    t = time.perf_counter()
                    tracks = self.tracker.update(frame, detections)
                    tracking_ms = (time.perf_counter() - t) * 1000
                with self.lock:
                    rec = self.face_recognizer
                    gallery = dict(self.face_gallery)
                    cur_step = self.ai_frames + 1
                    reverify_every = max(1, int(self.identity_reverify_interval))
                    id_threshold = float(self.identity_threshold)
                if rec is not None and rec.available and gallery and tracks:
                    for track in tracks:
                        tid = str(track["track_id"])
                        with self.lock:
                            cached = self._track_identity_cache.get(tid)
                        if cached is not None and (cur_step - cached["last_ai_frame"]) < reverify_every:
                            label = cached["label"]
                            score = cached["score"]
                        else:
                            emb = rec.extract_embedding(frame, track["box"])
                            label, score = rec.match(emb, gallery, threshold=id_threshold)
                            with self.lock:
                                self._track_identity_cache[tid] = {
                                    "label": label,
                                    "score": score,
                                    "last_ai_frame": cur_step,
                                }
                        track["identity_label"] = label
                        track["similarity"] = round(float(score), 4)
                det_info = getattr(self.detector, "info", None) or {}
                observation = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "session": item_session,
                    "faces": [
                        {"box": list(d.box), "detection_confidence": d.confidence}
                        for d in detections
                    ],
                    "tracks": tracks,
                    "quality": quality(frame, detections),
                }
                result = {
                    "generation": item_gen,
                    "session": item_session,
                    "detection_ms": detection_ms,
                    "tracking_ms": tracking_ms,
                    "face_count": len(detections),
                    "detections": detections,
                    "tracks": tracks,
                    "observation": observation,
                    "det_info": det_info,
                }
                with self.lock:
                    if (
                        item_gen == self.generation
                        and item_session == self.session
                        and self.mode == "lab_active"
                        and not self.stop_event.is_set()
                    ):
                        self._ai_result = result
                        self.ai_frames += 1
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            with self.lock:
                self.error = err_msg
                self.state = "error"
                self.jpeg = None
                self.observation = None
                self._ai_pending = None
                self._ai_result = None
                self.log(self.error)
                self.frame_cond.notify_all()
                cur_det = self.detector
                manifest = self.detector_manifest
                was_ov_gpu = getattr(cur_det, "actual_backend", None) == "openvino_gpu_fp32"
            self.stop_event.set()
            if was_ov_gpu and manifest:
                try:
                    from .vision import FaceDetector
                    if hasattr(cur_det, "close"):
                        cur_det.close()
                    gc.collect()
                    fb = FaceDetector(manifest, backend="onnxruntime_cpu")
                    fb.requested_backend = "openvino_gpu_fp32"
                    fb.info["requested_backend"] = "openvino_gpu_fp32"
                    fb.info["fallback_active"] = True
                    fb.info["fallback_reason"] = f"Runtime inference error on OpenVINO GPU: {err_msg}"
                    with self.lock:
                        self.detector = fb
                        self.log(f"Backend fallback after runtime error: openvino_gpu_fp32 -> onnxruntime_cpu ({err_msg})")
                except Exception as fb_exc:
                    with self.lock:
                        self.log(f"Fallback to onnxruntime_cpu also failed: {fb_exc}")
        finally:
            if self.tracker:
                self.tracker.reset()
            with self.lock:
                if self.ai_started is not None and self.ai_ended is None:
                    self.ai_ended = time.perf_counter()

    def _run(self):
        cap = None
        target_interval = 1.0 / self.preview_target_fps if self.preview_target_fps > 0 else 0.0
        try:
            while not self.stop_event.is_set():
                if cap is None:
                    cap = self.capture_factory(self.config.index)
                    if not cap.isOpened():
                        cap.release(); cap = None
                        with self.lock:
                            self.state = "reconnecting"; self.jpeg = self.observation = None
                            self._ai_pending = self._ai_result = None
                            self.error = "Kamera tidak dapat dibuka; mencoba kembali."
                            self.frame_cond.notify_all()
                        self.stop_event.wait(1)
                        continue
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,self.config.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,self.config.height)
                    cap.set(cv2.CAP_PROP_FPS,self.config.fps)
                    with self.lock:
                        self.negotiated = {"reported_width": cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                            "reported_height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
                            "reported_fps": cap.get(cv2.CAP_PROP_FPS)}
                        self.session = uuid.uuid4().hex
                        self.generation += 1
                        self._ai_pending = self._ai_result = None
                        if self.mode == "lab_active" and self.ai_started is None:
                            self.ai_started = time.perf_counter()
                        self.state = "running"; self.error = None
                        self.log("Camera opened; anonymous track namespace reset")
                begin = time.perf_counter()
                ok, frame = cap.read()
                captured = time.perf_counter()
                if not ok or frame is None:
                    cap.release(); cap = None
                    with self.lock:
                        self.state = "reconnecting"; self.jpeg = self.observation = None
                        self._ai_pending = self._ai_result = None
                        self.error = "Pembacaan kamera gagal; mencoba kembali."
                        self.frame_cond.notify_all()
                    self.stop_event.wait(1)
                    continue
                with self.lock:
                    self._latest_raw_frame = frame
                    mode, generation, session = self.mode, self.generation, self.session
                    ai_res = (
                        self._ai_result
                        if (
                            mode == "lab_active"
                            and self._ai_result
                            and self._ai_result["generation"] == generation
                            and self._ai_result.get("session") == session
                        )
                        else None
                    )
                    if mode == "lab_active":
                        # Latest-frame slot: overwrites any unconsumed older frame (no stale queue).
                        self._ai_pending = (generation, session, frame)
                        self.ai_event.set()

                height, width = frame.shape[:2]
                if width > 960:
                    preview_w = 960
                    preview_h = round(height * 960 / width)
                    preview = cv2.resize(frame, (preview_w, preview_h))
                    sx, sy = preview_w / width, preview_h / height
                else:
                    preview = frame.copy() if mode == "lab_active" else frame
                    sx = sy = 1.0

                if ai_res is not None:
                    for d in ai_res["detections"]:
                        x1, y1, x2, y2 = d.box
                        cv2.rectangle(preview, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (80, 220, 100), 2)
                    for track in ai_res["tracks"]:
                        x, y = track["box"][:2]
                        id_lbl = track.get("identity_label")
                        sim = track.get("similarity")
                        if id_lbl is not None:
                            sim_txt = f" ({sim:.2f})" if isinstance(sim, (int, float)) else ""
                            label_text = f"track {track['track_id']} | {id_lbl}{sim_txt}"
                            color = (80, 220, 100) if id_lbl != "Unknown" else (70, 70, 240)
                        else:
                            label_text = "track " + track["track_id"]
                            color = (255, 200, 50)
                        cv2.putText(preview, label_text, (int(x * sx), max(int(y * sy) - 8, 20)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)

                ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    raise RuntimeError("JPEG encode failed")
                end = time.perf_counter()

                if mode == "lab_active" and ai_res is not None:
                    det_info = ai_res["det_info"]
                    detection_ms = ai_res["detection_ms"]
                    tracking_ms = ai_res["tracking_ms"]
                    face_count = ai_res["face_count"]
                else:
                    det_info = {}
                    detection_ms = 0.0
                    tracking_ms = 0.0
                    face_count = None

                record_metric = (mode == "monitoring") or (ai_res is not None)
                sample = {"timestamp": datetime.now(timezone.utc).isoformat(), "mode": mode,
                    "read_ms": (captured-begin)*1000, "detection_ms": detection_ms,
                    "tracking_ms": tracking_ms, "processing_ms": (end-captured)*1000,
                    "loop_ms": (end-begin)*1000, "rss_mb": self.process.memory_info().rss/2**20,
                    "process_cpu_percent": self.process.cpu_percent(None),
                    "frame_width": width, "frame_height": height,
                    "face_count": face_count,
                    "detector_name": det_info.get("name") if mode == "lab_active" else None,
                    "detector_provider": det_info.get("provider") if mode == "lab_active" else None,
                    "detector_input_size": det_info.get("input_size") if mode == "lab_active" else None,
                    "detector_threads": det_info.get("threads") if mode == "lab_active" else None,
                    "detector_confidence_threshold": det_info.get("confidence_threshold") if mode == "lab_active" else None,
                    "detector_nms_iou_threshold": det_info.get("nms_iou_threshold") if mode == "lab_active" else None,
                    "requested_backend": det_info.get("requested_backend") if mode == "lab_active" else None,
                    "actual_backend": det_info.get("actual_backend") if mode == "lab_active" else None,
                    "execution_device": det_info.get("execution_device") if mode == "lab_active" else None,
                    "actual_precision": det_info.get("actual_precision") if mode == "lab_active" else None,
                    "fallback_active": det_info.get("fallback_active") if mode == "lab_active" else None,
                    "fallback_reason": det_info.get("fallback_reason") if mode == "lab_active" else None,
                    "ai_inference_count": self.ai_frames if mode == "lab_active" else None,
                    "runtime_compile_ms": det_info.get("compile_ms") if mode == "lab_active" else None}
                with self.lock:
                    if generation == self.generation and not self.stop_event.is_set():
                        self.jpeg = encoded.tobytes()
                        self.frame_seq += 1
                        if record_metric:
                            self.observation = ai_res["observation"] if (mode == "lab_active" and ai_res is not None) else None
                            self.metrics.append(sample)
                        self.total_frames += 1
                        self.frame_cond.notify_all()
                if target_interval > 0:
                    self.stop_event.wait(max(0.0, target_interval - (time.perf_counter() - begin)))
        except Exception as exc:
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.state = "error"
                self.log(self.error)
            self.stop_event.set()
            self.ai_event.set()
        finally:
            self.ai_event.set()
            if cap is not None:
                cap.release()
            with self.lock:
                self.ended = time.perf_counter()
                self.jpeg = self.observation = None
                self._latest_raw_frame = None
                self._ai_pending = self._ai_result = None
                self._track_identity_cache.clear()
                if self.state != "error":
                    self.state = "stopped"
                self.frame_cond.notify_all()

    def status(self):
        with self.lock:
            elapsed = (self.ended or time.perf_counter())-self.started if self.started else 0
            ai_elapsed = ((self.ai_ended or self.ended or time.perf_counter()) - self.ai_started) if self.ai_started else 0
            samples = list(self.metrics)
            return {"state": self.state, "mode": self.mode, "error": self.error,
                    "models": dict(self.model_status), "camera": self.negotiated,
                    "face_recognition": {
                        **(self.face_recognizer.info() if self.face_recognizer else {"available": False, "backend": "not_loaded"}),
                        "enrolled_count": len(self.face_gallery),
                        "threshold": self.identity_threshold,
                    },
                    "detector_details": getattr(self.detector, 'info', None),
                    "tracker_details": getattr(self.tracker, 'info', None),
                    "processed_frames": self.total_frames,
                    "session_throughput_fps": self.total_frames/elapsed if elapsed else None,
                    "ai_processed_frames": self.ai_frames,
                    "ai_throughput_fps": self.ai_frames/ai_elapsed if (self.ai_frames and ai_elapsed > 0) else None,
                    "preview_target_fps": self.preview_target_fps,
                    "latest": samples[-1] if samples else None,
                    "processing_p95_ms": float(np.percentile([s["processing_ms"] for s in samples],95)) if samples else None,
                    "observation": self.observation, "events": list(self.events),
                    "scope": "anonymous laboratory; no attendance or identity",
                    "benchmark_status": "OBSERVED TELEMETRY ONLY" if samples else "NOT TESTED"}

