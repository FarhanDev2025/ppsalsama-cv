"""Synthetic unit/integration tests. These do not certify a webcam or model accuracy."""
import csv
import hashlib
import io
import json
import time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from cv_lab.api import create_app
from cv_lab.engine import CameraConfig, Engine
from cv_lab.vision import Detection, checked_model, decode, letterbox, quality

def until(predicate, timeout=4):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(.01)
    raise AssertionError("Worker condition timed out")

class FakeCapture:
    def __init__(self, fail=False):
        self.released=False; self.fail=fail
    def isOpened(self): return True
    def set(self,*args): return True
    def get(self,*args): return 30.
    def read(self):
        if self.fail: return False,None
        time.sleep(.005)
        return True,np.full((120,160,3),100,np.uint8)
    def release(self): self.released=True

class FakeDetector:
    def __init__(self): self.calls=0
    def detect(self,frame):
        self.calls+=1
        return [Detection((10,10,50,50),.9)]

def test_letterbox_round_trip_and_nms():
    frame=np.zeros((1080,1920,3),np.uint8)
    tensor,r,dx,dy=letterbox(frame,640)
    assert tensor.shape==(1,3,640,640)
    box=[600*r+dx,400*r+dy,200*r,100*r,.9]
    raw=np.array([[box,box]],np.float32).transpose(0,2,1)
    detections=decode(raw,frame.shape,r,dx,dy)
    assert len(detections)==1
    assert detections[0].box==pytest.approx((500,350,700,450),abs=.01)

def test_decode_rejects_other_contracts_and_nonfinite():
    with pytest.raises(ValueError):
        decode(np.zeros((1,84,10)),(100,100,3),1,0,0)
    raw=np.array([[[50,50,10,10,float("nan")],[50,50,-10,10,.9]]],np.float32).transpose(0,2,1)
    assert decode(raw,(100,100,3),1,0,0)==[]

def test_quality_never_claims_calibrated_distance_or_pose():
    frame=np.full((100,100,3),80,np.uint8)
    q=quality(frame,[Detection((10,10,60,60),.8)])
    assert q["faces"][0]["laplacian_variance"]==0
    assert q["faces"][0]["brightness_mean"]==80
    assert q["distance_meters"] is None
    assert q["thresholds"]=="NOT CALIBRATED"
    assert quality(frame,[])["issues"]

def test_manifest_checksum_and_license(tmp_path):
    model=tmp_path/"model.onnx"; model.write_bytes(b"synthetic fixture; not ONNX")
    meta={"family":"YOLOv8-face","file":"model.onnx","source_url":"https://example.test/model",
          "license":"test-only","license_reviewed":True,"sha256":hashlib.sha256(model.read_bytes()).hexdigest()}
    manifest=tmp_path/"manifest.json"; manifest.write_text(json.dumps(meta))
    assert checked_model(manifest,"YOLOv8-face")[0]==model
    model.write_bytes(b"changed")
    with pytest.raises(ValueError,match="checksum"):
        checked_model(manifest,"YOLOv8-face")
    meta["license_reviewed"]=False;manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="license"):
        checked_model(manifest,"YOLOv8-face")

def test_monitoring_no_inference_and_stop_releases():
    cap=FakeCapture();engine=Engine(lambda i:cap);engine.detector=FakeDetector()
    try:
        engine.start(CameraConfig())
        until(lambda:engine.total_frames>=2)
        assert engine.detector.calls==0
        assert engine.observation is None
        assert engine.jpeg is not None
        with pytest.raises(RuntimeError):engine.start(CameraConfig())
    finally:engine.stop()
    assert cap.released and engine.jpeg is None
    fps=engine.status()["session_throughput_fps"]
    time.sleep(.02)
    assert engine.status()["session_throughput_fps"]==fps

def test_active_then_monitoring_clears_observations():
    engine=Engine(lambda i:FakeCapture());engine.detector=FakeDetector()
    engine.set_mode("lab_active")
    try:
        engine.start(CameraConfig())
        until(lambda:engine.observation is not None)
        assert engine.observation["faces"][0]["detection_confidence"]==.9
        engine.set_mode("monitoring")
        until(lambda:engine.metrics[-1]["mode"]=="monitoring")
        count=engine.detector.calls;time.sleep(.25)
        assert engine.detector.calls==count and engine.observation is None
    finally:engine.stop()

def test_disconnect_recovery_releases_failed_camera():
    failed=FakeCapture(fail=True);good=FakeCapture();queue=[failed,good]
    engine=Engine(lambda i:queue.pop(0))
    try:
        engine.start(CameraConfig())
        until(lambda:engine.total_frames>0)
        assert failed.released and engine.state=="running"
    finally:engine.stop()
    assert good.released

def test_model_error_releases_camera_and_is_visible():
    class Broken:
        def detect(self,frame):raise ValueError("synthetic failure")
    cap=FakeCapture();engine=Engine(lambda i:cap);engine.detector=Broken()
    engine.set_mode("lab_active");engine.start(CameraConfig())
    until(lambda:engine.state=="error")
    until(lambda:cap.released)
    assert "synthetic failure" in engine.error and engine.jpeg is None

def test_api_guards_and_missing_models():
    engine=Engine(lambda i:FakeCapture())
    with TestClient(create_app(engine)) as client:
        assert client.get("/api/status").json()["benchmark_status"]=="NOT TESTED"
        assert client.get("/api/preview.jpg").status_code==503
        assert client.get("/api/benchmark.csv").status_code==409
        assert client.post("/api/camera/start",json={}).status_code==403
        token=client.get("/api/session").json()["token"]
        headers={"X-Lab-Token":token}
        assert client.post("/api/mode",json={"mode":"lab_active"},headers=headers).status_code==409
        assert client.post("/api/mode",json={"mode":"unknown"},headers=headers).status_code==422
        assert client.post("/api/camera/start",json={"index":-1},headers=headers).status_code==422
        assert client.post("/api/camera/start",json={},headers={**headers,"Origin":"https://other.example"}).status_code==403
        assert client.get("/api/status",headers={"Host":"evil.example"}).status_code==400
        assert client.post("/api/camera/start",json={},headers=headers).status_code==200
        until(lambda:engine.total_frames>0)
        assert client.get("/api/preview.jpg").headers["content-type"]=="image/jpeg"
        assert "process_cpu_percent" in client.get("/api/benchmark.csv").text
    assert engine.state=="stopped"

def test_real_deepsort_on_synthetic_features():
    from deep_sort_realtime.deepsort_tracker import DeepSort
    tracker=DeepSort(embedder=None,n_init=2,max_age=2)
    ids=[]
    for x in (10,11,12,13):
        tracks=tracker.update_tracks([([x,10,20,20],.9,"face")],embeds=[np.ones(32,np.float32)])
        ids.append(tracks[0].track_id)
    assert len(set(ids))==1 and tracks[0].is_confirmed()
    for _ in range(3):tracks=tracker.update_tracks([],embeds=[])
    assert tracks==[]

def test_telemetry_face_count_and_detector_params_csv():
    class ConfigurableDetector:
        def __init__(self):
            self.detections=[]
            self.info={"name":"synthetic-yolo","provider":"CPUExecutionProvider",
                       "input_size":640,"threads":2,"confidence_threshold":.4,
                       "nms_iou_threshold":.45}
        def detect(self,frame):
            return list(self.detections)

    detector=ConfigurableDetector()
    engine=Engine(lambda i:FakeCapture())
    engine.detector=detector
    with TestClient(create_app(engine)) as client:
        token=client.get("/api/session").json()["token"]
        headers={"X-Lab-Token":token}
        assert client.post("/api/camera/start",json={},headers=headers).status_code==200
        until(lambda:len(engine.metrics)>=1 and engine.metrics[-1]["mode"]=="monitoring")
        mon_sample=engine.status()["latest"]
        assert mon_sample["face_count"] is None
        assert mon_sample["detector_name"] is None
        assert mon_sample["detector_input_size"] is None

        assert client.post("/api/mode",json={"mode":"lab_active"},headers=headers).status_code==200
        until(lambda:engine.metrics[-1]["mode"]=="lab_active" and engine.metrics[-1]["face_count"]==0)
        st_zero=engine.status()
        assert st_zero["latest"]["face_count"]==0
        assert len(st_zero["observation"]["faces"])==0
        assert st_zero["latest"]["detector_name"]=="synthetic-yolo"
        assert st_zero["latest"]["detector_input_size"]==640
        assert st_zero["latest"]["detector_threads"]==2
        assert st_zero["latest"]["detector_confidence_threshold"]==.4
        assert st_zero["latest"]["detector_nms_iou_threshold"]==.45

        detector.detections=[Detection((10,10,40,40),.85),Detection((60,10,90,40),.75)]
        until(lambda:engine.metrics[-1]["face_count"]==2)
        st_two=engine.status()
        assert st_two["latest"]["face_count"]==len(st_two["observation"]["faces"])==2

        csv_resp=client.get("/api/benchmark.csv")
        assert csv_resp.status_code==200
        reader=csv.DictReader(io.StringIO(csv_resp.text))
        expected_fields=[
            "timestamp","mode","read_ms","detection_ms","tracking_ms","processing_ms",
            "loop_ms","rss_mb","process_cpu_percent","frame_width","frame_height",
            "face_count","detector_name","detector_provider","detector_input_size",
            "detector_threads","detector_confidence_threshold","detector_nms_iou_threshold",
        ]
        assert reader.fieldnames==expected_fields
        rows=list(reader)
        mon_rows=[r for r in rows if r["mode"]=="monitoring"]
        zero_rows=[r for r in rows if r["mode"]=="lab_active" and r["face_count"]=="0"]
        two_rows=[r for r in rows if r["mode"]=="lab_active" and r["face_count"]=="2"]
        assert mon_rows and zero_rows and two_rows
        assert all(r["face_count"]=="" and r["detector_name"]=="" for r in mon_rows)
        assert all(r["detector_name"]=="synthetic-yolo" and r["detector_input_size"]=="640" for r in zero_rows+two_rows)
    assert engine.state=="stopped"

def test_decoupled_preview_not_blocked_by_slow_ai():
    class SlowDetector:
        def __init__(self):
            self.calls=0
            self.info={"name":"slow-synthetic","provider":"CPUExecutionProvider",
                       "input_size":640,"threads":2,"confidence_threshold":.4,
                       "nms_iou_threshold":.45}
        def detect(self,frame):
            self.calls+=1
            time.sleep(.25)
            return [Detection((10,10,50,50),.88)]

    cap=FakeCapture()
    detector=SlowDetector()
    engine=Engine(lambda i:cap, preview_target_fps=20.0)
    engine.detector=detector
    engine.set_mode("lab_active")
    try:
        engine.start(CameraConfig())
        until(lambda:engine.ai_frames>=1, timeout=4)
        time.sleep(.35)
        st=engine.status()
        assert st["processed_frames"] >= 5
        assert st["ai_processed_frames"] >= 1
        assert st["processed_frames"] > st["ai_processed_frames"]
        assert st["ai_throughput_fps"] is not None and st["ai_throughput_fps"] > 0
    finally:
        engine.stop()
    assert cap.released and engine.state=="stopped"
    assert not engine.thread.is_alive() and not engine.ai_thread.is_alive()

def test_mjpeg_stream_endpoint_and_503_when_stopped():
    engine=Engine(lambda i:FakeCapture(), preview_target_fps=20.0)
    with TestClient(create_app(engine)) as client:
        assert client.get("/api/preview.mjpg").status_code==503
        token=client.get("/api/session").json()["token"]
        headers={"X-Lab-Token":token}
        assert client.post("/api/camera/start",json={},headers=headers).status_code==200
        until(lambda:engine.total_frames>=1)
        resp=client.get("/api/preview.mjpg?max_frames=2")
        assert resp.status_code==200
        assert "multipart/x-mixed-replace" in resp.headers["content-type"]
        body=resp.content
        assert body.count(b"--frame\r\n") == 2
        assert b"Content-Length: " in body
        assert b"\xff\xd8" in body and b"\xff\xd9" in body
        assert client.post("/api/camera/stop",headers=headers).status_code==200
    assert engine.state=="stopped"


