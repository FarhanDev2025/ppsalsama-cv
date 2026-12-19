"""Download the audited detection model only. Never downloads images or identity models."""
from pathlib import Path
import hashlib
import json
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.onnx'
SHA256 = '8d0bfb0c3383c5bd7a78dd24ef79a21e2aa456619b6ab5e53867092d1c7dc414'

def install():
    manifest = json.loads((ROOT/'models/detector.json').read_text(encoding='utf-8'))
    if manifest['source_url'] != URL or manifest['sha256'] != SHA256:
        raise ValueError('Manifest differs from audited release; review before downloading')
    target = ROOT/'models/yolov8n-face-lindevs.onnx'
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Existing model differs; will not overwrite it')
        print('Model already present; SHA-256 verified.')
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent,suffix='.download',delete=False) as out:
            temporary = Path(out.name)
            request = urllib.request.Request(URL,headers={'User-Agent':'Pesantren-CV-Lab/0.2'})
            with urllib.request.urlopen(request,timeout=60) as response:
                total = 0
                while chunk := response.read(1024*1024):
                    total += len(chunk)
                    if total > 20*1024*1024:
                        raise ValueError('Unexpected model size')
                    out.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Model SHA-256 does not match publisher')
        if target.exists():
            raise FileExistsError('Target appeared during download; refusing overwrite')
        temporary.rename(target)
        print('YOLOv8n-face installed. SHA-256 verified. See THIRD_PARTY_NOTICES.md for license provenance.')
    finally:
        if temporary and temporary.exists():
            temporary.unlink()

if __name__ == '__main__':
    install()
