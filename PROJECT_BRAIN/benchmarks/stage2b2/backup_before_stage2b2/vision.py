"""Anonymous detection only. No identity gallery, ArcFace, or persistent descriptors."""
from dataclasses import dataclass
from pathlib import Path
import ast
import hashlib
import json
import cv2
import numpy as np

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

class FaceDetector:
    def __init__(self, manifest_path):
        import onnxruntime as ort
        path, meta = checked_model(manifest_path, "YOLOv8-face")
        if meta.get("output_contract") != "1x5xN_xywh_face_probability":
            raise ValueError("Unsupported detector contract")
        self.size = int(meta["input_size"])
        if self.size < 160 or self.size > 1280 or self.size % 32:
            raise ValueError("Input size must be a multiple of 32 from 160 to 1280")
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
        expected_shape = (1, 5, 21*(self.size//32)**2)
        if len(outputs) != 1 or outputs[0].type != 'tensor(float)' or tuple(outputs[0].shape) != expected_shape:
            raise ValueError(f'Expected YOLOv8-face output float32 {expected_shape}')
        metadata = self.session.get_modelmeta().custom_metadata_map
        if metadata.get('task') != 'detect' or ast.literal_eval(metadata.get('names','{}')) != {0:'face'}:
            raise ValueError('ONNX metadata must declare detection with one face class')
        self.confidence = float(meta.get('confidence_threshold', .4))
        self.iou = float(meta.get('nms_iou_threshold', .45))
        if not (0 < self.confidence < 1 and 0 < self.iou < 1):
            raise ValueError('Confidence and IoU thresholds must be between zero and one')
        self.info = {'name': path.stem, 'sha256': meta['sha256'],
                     'provider': self.session.get_providers()[0], 'input_size': self.size,
                     'threads': self.threads, 'confidence_threshold': self.confidence,
                     'nms_iou_threshold': self.iou, 'threshold_validation': 'NOT CALIBRATED',
                     'model_license': metadata.get('license'), 'startup_smoke_test': 'NOT TESTED'}
        warmup = self.session.run(None, {self.input: np.zeros((1,3,self.size,self.size),np.float32)})[0]
        if warmup.shape != expected_shape or not np.isfinite(warmup).all():
            raise ValueError('Model startup inference returned an invalid tensor')
        self.info['startup_smoke_test'] = 'PASS — blank tensor; not an accuracy test'

    def detect(self, frame):
        tensor, ratio, dx, dy = letterbox(frame, self.size)
        raw = self.session.run(None, {self.input: tensor})[0]
        return decode(raw, frame.shape, ratio, dx, dy, self.confidence, self.iou)

class AnonymousTracker:
    """Deep SORT with generic MobileNet descriptors, retained only in session memory."""
    def __init__(self, manifest_path):
        import onnxruntime as ort
        from deep_sort_realtime.deepsort_tracker import DeepSort
        path, meta = checked_model(manifest_path, "MobileNetV2-ImageNet-features")
        if meta.get("input_contract") != "RGB_NCHW_224_IMAGENET":
            raise ValueError("Unsupported appearance model preprocessing")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        spec = self.session.get_inputs()[0]
        if spec.type != "tensor(float)" or spec.shape != [1,3,224,224]:
            raise ValueError("Expected static float32 [1,3,224,224] appearance input")
        self.input = spec.name
        self.tracker = DeepSort(max_age=15, n_init=3, nn_budget=30, embedder=None)

    def update(self, frame, detections):
        raw, embeddings = [], []
        h,w = frame.shape[:2]
        for d in detections:
            x1,y1,x2,y2 = map(int,d.box)
            x1,y1,x2,y2 = max(x1,0),max(y1,0),min(x2,w),min(y2,h)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = cv2.resize(frame[y1:y2,x1:x2], (224,224))[:,:,::-1].astype(np.float32)/255
            crop = (crop - np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            tensor = np.ascontiguousarray(crop.transpose(2,0,1)[None])
            embedding = self.session.run(None,{self.input:tensor})[0].reshape(-1)
            norm = np.linalg.norm(embedding)
            if embedding.size < 16 or not np.isfinite(embedding).all() or norm < 1e-8:
                raise ValueError("Invalid appearance features")
            raw.append(([x1,y1,x2-x1,y2-y1],d.confidence,"face"))
            embeddings.append(embedding/norm)
        tracks = self.tracker.update_tracks(raw, embeds=embeddings)
        return [{"track_id": str(t.track_id), "box": t.to_ltrb().tolist(),
                 "detection_confidence": t.get_det_conf()}
                for t in tracks if t.is_confirmed() and t.time_since_update == 0]

    def reset(self):
        self.tracker.delete_all_tracks()

