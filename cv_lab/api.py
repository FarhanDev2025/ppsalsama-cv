from contextlib import asynccontextmanager
from pathlib import Path
import asyncio
import csv
import io
import os
import secrets
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from .engine import CameraConfig, Engine, V1_METRIC_FIELDS, V2_EXTRA_FIELDS
from .lab_routes import create_lab_router
from .lab_store import LabStore
from .main_app_bridge import MainAppAttendanceBridge
from .validation import build_validation_summary, run_arcface_isolated_self_test

class StartRequest(BaseModel):
    index: int = Field(default=0, ge=0, le=20)
    width: int = Field(default=1920, ge=320, le=3840)
    height: int = Field(default=1080, ge=240, le=2160)
    fps: int = Field(default=30, ge=1, le=60)

class ModeRequest(BaseModel):
    mode: str

class BackendRequest(BaseModel):
    backend: str

def create_app(engine=None, lab_store=None):
    use_default_models = engine is None
    engine = engine or Engine()
    lab_store = lab_store or LabStore()
    bridge = MainAppAttendanceBridge()
    token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(app):
        detector = os.environ.get("CV_DETECTOR_MANIFEST")
        default_manifest = Path(__file__).resolve().parent.parent / 'models' / 'detector.json'
        if detector is None and use_default_models and default_manifest.is_file():
            detector = str(default_manifest)
        if detector:
            try:
                req_backend = os.environ.get("CV_DETECTOR_BACKEND", "onnxruntime_cpu")
                engine.load_models(detector, os.environ.get("CV_TRACKER_MANIFEST"), backend=req_backend)
            except Exception as exc:
                engine.error = f"Model load failed: {exc}"
                engine.log(engine.error)
        if use_default_models:
            try:
                engine.load_face_recognizer()
                engine.set_gallery(lab_store.get_all_participant_embeddings())
                sync_res = bridge.sync_from_main_backend(engine, lab_store)
                engine.log(f"Main backend PostgreSQL gallery initial sync: {sync_res}")
                bridge.start_worker(engine, lab_store)
            except Exception as rec_exc:
                engine.log(f"FaceRecognizer optional init skipped: {rec_exc}")
        yield
        bridge.stop_worker()
        engine.close()

    app = FastAPI(title="Pesantren CV — Anonymous Lab", version="0.2.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.lab_store = lab_store
    app.state.bridge = bridge
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1","localhost","testserver"])
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    app.include_router(create_lab_router(engine, lab_store, bridge=bridge))

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.client and request.client.host not in ("127.0.0.1","::1","testclient"):
            return JSONResponse({"detail":"Local access only"},status_code=403)
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail":"Cross-origin access denied"},status_code=403)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail":"Cross-site access denied"},status_code=403)
        if request.method not in ("GET","HEAD","OPTIONS"):
            if not secrets.compare_digest(request.headers.get("x-lab-token",""),token):
                return JSONResponse({"detail":"Missing local session token"},status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).parent/"static"/"index.html")

    @app.get("/api/session")
    def session():
        return {"token": token}

    @app.get("/api/status")
    def status():
        return engine.status()

    @app.get("/api/validation-summary")
    def validation_summary():
        return build_validation_summary()

    @app.post("/api/arcface/isolated-test")
    def arcface_isolated_test(body: BackendRequest):
        try:
            return run_arcface_isolated_self_test(body.backend)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/camera/start")
    def start(body: StartRequest):
        try:
            engine.start(CameraConfig(**body.model_dump()))
        except RuntimeError as exc:
            raise HTTPException(409,str(exc)) from exc
        return {"state":"opening"}

    @app.post("/api/camera/stop")
    def stop():
        try:
            engine.stop()
        except RuntimeError as exc:
            raise HTTPException(409,str(exc)) from exc
        return {"state":"stopped"}

    @app.post("/api/mode")
    def mode(body: ModeRequest):
        try:
            engine.set_mode(body.mode)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409,str(exc)) from exc
        return {"mode":engine.mode}

    @app.post("/api/backend")
    def backend(body: BackendRequest):
        try:
            details = engine.set_backend(body.backend)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"detector_details": details}

    @app.get("/api/preview.jpg")
    def preview():
        with engine.lock:
            data = engine.jpeg
        if data is None:
            raise HTTPException(503,"No live frame")
        return Response(data,media_type="image/jpeg")

    @app.get("/api/preview.mjpg")
    async def preview_stream(request: Request, max_frames: int | None = Query(default=None, ge=1, le=10000)):
        with engine.lock:
            has_frame = engine.jpeg is not None
            state = engine.state
        if not has_frame and state != "running":
            raise HTTPException(503, "No live frame")

        async def generate():
            last_seq = -1
            sent = 0
            while not engine.stop_event.is_set():
                if await request.is_disconnected():
                    break
                seq, data, cur_state = await asyncio.to_thread(engine.wait_for_frame, last_seq, 0.5)
                if cur_state not in ("opening", "running", "reconnecting"):
                    break
                if data is not None and seq != last_seq:
                    last_seq = seq
                    sent += 1
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(data)).encode("ascii")
                        + b"\r\n\r\n"
                        + data
                        + b"\r\n"
                    )
                    if max_frames is not None and sent >= max_frames:
                        break

        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/benchmark.csv")
    def benchmark(schema: str = Query(default="v1", pattern="^(v1|v2)$")):
        with engine.lock:
            rows = list(engine.metrics)
        if not rows:
            raise HTTPException(409,"No measured samples; benchmark NOT TESTED")
        fields = list(V1_METRIC_FIELDS) if schema == "v1" else list(V1_METRIC_FIELDS + V2_EXTRA_FIELDS)
        out = io.StringIO(newline="")
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
        fname = "lab-telemetry.csv" if schema == "v1" else "lab-telemetry-v2.csv"
        return Response(out.getvalue(),media_type="text/csv",
                        headers={"Content-Disposition":f'attachment; filename="{fname}"'})
    return app

app = create_app()

