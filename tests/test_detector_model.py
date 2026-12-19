"""Real-weight runtime smoke tests; no webcam and no human images."""
from pathlib import Path
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from cv_lab.api import create_app
from cv_lab.engine import Engine
from cv_lab.vision import FaceDetector

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/'models/detector.json'
WEIGHTS = ROOT/'models/yolov8n-face-lindevs.onnx'

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_real_model_contract_and_blank_inference():
    detector = FaceDetector(MANIFEST)
    assert detector.info['provider'] == 'CPUExecutionProvider'
    assert detector.info['startup_smoke_test'].startswith('PASS')
    for shape in ((1080,1920,3),(720,1280,3),(640,640,3)):
        assert detector.detect(np.zeros(shape,np.uint8)) == []

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_startup_model_ready_without_opening_camera(monkeypatch):
    monkeypatch.setenv('CV_DETECTOR_MANIFEST',str(MANIFEST))
    monkeypatch.delenv('CV_TRACKER_MANIFEST',raising=False)
    def forbidden_camera(index):
        raise AssertionError('A model load must not open the webcam')
    engine = Engine(capture_factory=forbidden_camera)
    with TestClient(create_app(engine)) as client:
        status = client.get('/api/status').json()
        assert status['models']['yolov8'].startswith('READY')
        assert status['state'] == 'stopped'
        token = client.get('/api/session').json()['token']
        response = client.post('/api/mode',json={'mode':'lab_active'},headers={'X-Lab-Token':token})
        assert response.status_code == 200
        assert engine.thread is None

def test_model_load_failure_remains_visible(monkeypatch,tmp_path):
    monkeypatch.setenv('CV_DETECTOR_MANIFEST',str(tmp_path/'missing.json'))
    with TestClient(create_app(Engine())) as client:
        status = client.get('/api/status').json()
        assert status['models']['yolov8'] == 'NOT LOADED'
        assert 'Model load failed' in status['error']

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_invalid_threshold_fails_closed(tmp_path):
    # Use a manifest beside the same model, with an invalid threshold; no weight modifications.
    from unittest.mock import patch
    metadata = json.loads(MANIFEST.read_text(encoding='utf-8'))
    metadata['confidence_threshold'] = 1.5
    with patch('cv_lab.vision.checked_model',return_value=(WEIGHTS,metadata)):
        with pytest.raises(ValueError,match='thresholds'):
            FaceDetector(MANIFEST)

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_real_model_telemetry_zero_faces_and_params():
    import time
    from cv_lab.engine import CameraConfig
    class BlankCapture:
        def isOpened(self): return True
        def set(self,*args): return True
        def get(self,*args): return 30.
        def read(self): return True, np.zeros((480,640,3),np.uint8)
        def release(self): pass
    engine = Engine(capture_factory=lambda i: BlankCapture())
    engine.load_models(MANIFEST)
    engine.set_mode('lab_active')
    try:
        engine.start(CameraConfig(width=640,height=480))
        end = time.monotonic() + 5
        while time.monotonic() < end and len(engine.metrics) < 1:
            time.sleep(.02)
        assert len(engine.metrics) >= 1
        sample = engine.status()['latest']
        assert sample['mode'] == 'lab_active'
        assert sample['face_count'] == 0
        assert sample['detector_name'] == 'yolov8n-face-lindevs'
        assert sample['detector_provider'] == 'CPUExecutionProvider'
        assert sample['detector_input_size'] == 640
        assert sample['detector_threads'] == 2
        assert sample['detector_confidence_threshold'] == 0.4
        assert sample['detector_nms_iou_threshold'] == 0.45
    finally:
        engine.stop()

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_default_backend_is_onnxruntime_cpu_and_invalid_rejected():
    det = FaceDetector(MANIFEST)
    try:
        assert det.info['requested_backend'] == 'onnxruntime_cpu'
        assert det.info['actual_backend'] == 'onnxruntime_cpu'
        assert det.info['execution_device'] == 'CPU'
        assert det.info['actual_precision'] == 'FP32'
        assert det.info['fallback_active'] is False
        assert det.info['threads'] == 2
    finally:
        det.close()
    assert det.session is None
    with pytest.raises(ValueError, match='Unsupported detector backend'):
        FaceDetector(MANIFEST, backend='invalid_backend')

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_openvino_fallback_all_failure_modes(monkeypatch):
    import builtins, types
    # 1. OpenVINO package missing
    real_import = builtins.__import__
    def no_openvino(name, *args, **kwargs):
        if name == 'openvino':
            raise ModuleNotFoundError("No module named 'openvino'")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_openvino)
    det_missing = FaceDetector(MANIFEST, backend='openvino_gpu_fp32')
    try:
        assert det_missing.info['requested_backend'] == 'openvino_gpu_fp32'
        assert det_missing.info['actual_backend'] == 'onnxruntime_cpu'
        assert det_missing.info['execution_device'] == 'CPU'
        assert det_missing.info['fallback_active'] is True
        assert 'unavailable' in det_missing.info['fallback_reason'].lower()
    finally:
        det_missing.close()
    monkeypatch.setattr(builtins, '__import__', real_import)

    # 2. RAM pressure guard
    det_ram = FaceDetector(MANIFEST, backend='openvino_gpu_fp32', min_gpu_avail_ram_mb=9999999.0)
    try:
        assert det_ram.info['actual_backend'] == 'onnxruntime_cpu'
        assert det_ram.info['fallback_active'] is True
        assert 'ram' in det_ram.info['fallback_reason'].lower()
    finally:
        det_ram.close()

    # 3. GPU not detected
    fake_ov = types.ModuleType('openvino')
    class CoreNoGPU:
        available_devices = ['CPU']
    fake_ov.Core = CoreNoGPU
    monkeypatch.setitem(__import__('sys').modules, 'openvino', fake_ov)
    det_nogpu = FaceDetector(MANIFEST, backend='openvino_gpu_fp32', min_gpu_avail_ram_mb=1.0)
    try:
        assert det_nogpu.info['actual_backend'] == 'onnxruntime_cpu'
        assert det_nogpu.info['fallback_active'] is True
        assert 'gpu device not detected' in det_nogpu.info['fallback_reason'].lower()
    finally:
        det_nogpu.close()

    # 4. Compile failure
    class CoreCompileFail:
        available_devices = ['CPU', 'GPU']
        def compile_model(self, *args, **kwargs):
            raise RuntimeError('synthetic GPU compile error')
    fake_ov.Core = CoreCompileFail
    det_cfail = FaceDetector(MANIFEST, backend='openvino_gpu_fp32', min_gpu_avail_ram_mb=1.0)
    try:
        assert det_cfail.info['actual_backend'] == 'onnxruntime_cpu'
        assert det_cfail.info['fallback_active'] is True
        assert 'synthetic gpu compile error' in det_cfail.info['fallback_reason'].lower()
    finally:
        det_cfail.close()

    # 5. Silent FP16 fallback disallowed
    class FakeTensor:
        def __init__(self, shape): self.shape = shape
    class CompiledFP16:
        def input(self, i): return FakeTensor([1, 3, 640, 640])
        def output(self, i): return FakeTensor([1, 5, 8400])
        def get_property(self, key):
            return "<Type: 'float16'>" if key == 'INFERENCE_PRECISION_HINT' else "['GPU.0']"
    class CoreSilentFP16:
        available_devices = ['CPU', 'GPU']
        def compile_model(self, *args, **kwargs):
            return CompiledFP16()
    fake_ov.Core = CoreSilentFP16
    det_fp16 = FaceDetector(MANIFEST, backend='openvino_gpu_fp32', min_gpu_avail_ram_mb=1.0)
    try:
        assert det_fp16.info['actual_backend'] == 'onnxruntime_cpu'
        assert det_fp16.info['fallback_active'] is True
        assert 'non-fp32' in det_fp16.info['fallback_reason'].lower()
    finally:
        det_fp16.close()

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_api_backend_switch_and_versioned_csv_v2(monkeypatch):
    import csv, io, time
    from cv_lab.engine import CameraConfig, V1_METRIC_FIELDS, V2_EXTRA_FIELDS
    class BlankCapture:
        def isOpened(self): return True
        def set(self,*args): return True
        def get(self,*args): return 30.
        def read(self): time.sleep(.01); return True, np.zeros((480,640,3),np.uint8)
        def release(self): pass
    monkeypatch.setenv('CV_DETECTOR_MANIFEST', str(MANIFEST))
    monkeypatch.delenv('CV_TRACKER_MANIFEST', raising=False)
    engine = Engine(capture_factory=lambda i: BlankCapture())
    with TestClient(create_app(engine)) as client:
        assert client.post('/api/backend', json={'backend': 'onnxruntime_cpu'}).status_code == 403
        token = client.get('/api/session').json()['token']
        headers = {'X-Lab-Token': token}
        assert client.post('/api/backend', json={'backend': 'bad'}, headers=headers).status_code == 422
        # Request experimental backend: real GPU FP32 if OpenVINO+GPU available, else explicit fallback
        r_fb = client.post('/api/backend', json={'backend': 'openvino_gpu_fp32'}, headers=headers)
        assert r_fb.status_code == 200
        det_info = r_fb.json()['detector_details']
        assert det_info['requested_backend'] == 'openvino_gpu_fp32'
        assert det_info['actual_precision'] == 'FP32'
        if det_info['fallback_active']:
            assert det_info['actual_backend'] == 'onnxruntime_cpu'
            assert det_info['execution_device'] == 'CPU'
            assert det_info['fallback_reason']
        else:
            assert det_info['actual_backend'] == 'openvino_gpu_fp32'
            assert 'gpu' in det_info['execution_device'].lower()
        # Switch back to baseline and run lab_active to verify v1 vs v2 CSV
        assert client.post('/api/backend', json={'backend': 'onnxruntime_cpu'}, headers=headers).status_code == 200
        assert client.post('/api/mode', json={'mode': 'lab_active'}, headers=headers).status_code == 200
        assert client.post('/api/camera/start', json={'width': 640, 'height': 480}, headers=headers).status_code == 200
        # Reject backend switch while camera running
        assert client.post('/api/backend', json={'backend': 'openvino_gpu_fp32'}, headers=headers).status_code == 409
        end = time.monotonic() + 5
        while time.monotonic() < end and len(engine.metrics) < 1:
            time.sleep(.02)
        assert len(engine.metrics) >= 1
        csv_v1 = list(csv.DictReader(io.StringIO(client.get('/api/benchmark.csv').text)))
        csv_v2_reader = csv.DictReader(io.StringIO(client.get('/api/benchmark.csv?schema=v2').text))
        assert list(csv_v1[0].keys()) == list(V1_METRIC_FIELDS)
        assert csv_v2_reader.fieldnames == list(V1_METRIC_FIELDS + V2_EXTRA_FIELDS)
        v2_rows = list(csv_v2_reader)
        assert v2_rows[-1]['actual_backend'] == 'onnxruntime_cpu'
        assert v2_rows[-1]['actual_precision'] == 'FP32'
        assert int(v2_rows[-1]['ai_inference_count']) >= 1
        assert client.post('/api/camera/stop', headers=headers).status_code == 200
    assert engine.state == 'stopped'

@pytest.mark.skipif(not WEIGHTS.exists(),reason='Real detection weights not installed')
def test_runtime_gpu_inference_error_releases_camera_and_falls_back():
    import time
    from cv_lab.engine import CameraConfig
    class TrackingCapture:
        def __init__(self): self.released = False
        def isOpened(self): return True
        def set(self,*args): return True
        def get(self,*args): return 30.
        def read(self): time.sleep(.01); return True, np.zeros((480,640,3),np.uint8)
        def release(self): self.released = True
    class BrokenGPUDetector:
        actual_backend = 'openvino_gpu_fp32'
        info = {'actual_backend': 'openvino_gpu_fp32'}
        def __init__(self): self.closed = False
        def detect(self, frame): raise RuntimeError('synthetic GPU device lost')
        def close(self): self.closed = True
    cap = TrackingCapture()
    broken = BrokenGPUDetector()
    engine = Engine(capture_factory=lambda i: cap)
    engine.detector = broken
    engine.detector_manifest = str(MANIFEST)
    engine.set_mode('lab_active')
    engine.start(CameraConfig(width=640, height=480))
    end = time.monotonic() + 5
    while time.monotonic() < end and not (cap.released and engine.detector.info.get('actual_backend') == 'onnxruntime_cpu'):
        time.sleep(.02)
    assert engine.state == 'error'
    assert cap.released and broken.closed
    assert engine.detector.info['actual_backend'] == 'onnxruntime_cpu'
    assert engine.detector.info['fallback_active'] is True
    assert 'synthetic GPU device lost' in engine.detector.info['fallback_reason']
    engine.detector.close()
