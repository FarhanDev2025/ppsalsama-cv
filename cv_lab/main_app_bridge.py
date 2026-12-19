"""Lightweight attendance & gallery bridge between CV Lab (port 8765) and Main Backend (port 8000).

Menyatukan 1 pintu sumber kebenaran dari PostgreSQL aplikasi utama:
- Sinkronisasi galeri wajah aktif dari ``GET http://127.0.0.1:8000/api/v1/face-enrollment/gallery-sync``
  maupun push langsung via ``POST /api/lab/gallery/upsert`` dan ``POST /api/lab/gallery/remove``.
- Saat wajah santri PostgreSQL (``SANTRI-<id>`` / ``santri_id`` numerik) terdeteksi pada kamera CV Lab,
  presensi otomatis diteruskan ke ``POST http://127.0.0.1:8000/api/v1/presensi-santri/``
  tanpa perlu set ``CV_MAIN_SANTRI_ID_MAP`` manual (namun env var tersebut tetap didukung untuk uji lab).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_PRESENSI_URL = "http://127.0.0.1:8000/api/v1/presensi-santri/"
DEFAULT_GALLERY_SYNC_URL = "http://127.0.0.1:8000/api/v1/face-enrollment/gallery-sync"
DEFAULT_MAP_FILE = Path(__file__).resolve().parent.parent / "local_lab_data" / "santri_id_map.json"
_SANTRI_PREFIX_RE = re.compile(r"^SANTRI-(\d+)\b", re.IGNORECASE)


def _parse_id_map(raw_obj: Any) -> dict[str, int]:
    if not isinstance(raw_obj, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw_obj.items():
        if isinstance(v, int) or (isinstance(v, str) and str(v).isdigit()):
            out[str(k)] = int(v)
    return out


def _load_configured_id_map() -> dict[str, int]:
    merged: dict[str, int] = {}
    map_file = Path(os.environ.get("CV_MAIN_SANTRI_ID_MAP_FILE") or DEFAULT_MAP_FILE)
    if map_file.is_file():
        try:
            merged.update(_parse_id_map(json.loads(map_file.read_text(encoding="utf-8"))))
        except Exception:
            pass

    raw = os.environ.get("CV_MAIN_SANTRI_ID_MAP", "").strip()
    if raw:
        try:
            merged.update(_parse_id_map(json.loads(raw)))
        except Exception:
            pass
    return merged


def _normalize_vec_512(raw_vec: Any) -> list[float] | None:
    if not isinstance(raw_vec, (list, tuple)) or len(raw_vec) != 512:
        return None
    try:
        vals = [float(x) for x in raw_vec]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in vals):
        return None
    norm = math.sqrt(sum(x * x for x in vals))
    if norm <= 1e-8:
        return None
    return [x / norm for x in vals]


def make_canonical_gallery_label(santri_id: int, nama: str = "", nis: str = "") -> str:
    clean_name = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in (nama or ""))
    clean_name = " ".join(clean_name.split())[:28]
    if clean_name:
        return f"SANTRI-{int(santri_id)} ({clean_name})"
    clean_nis = "".join(ch if 32 <= ord(ch) < 127 else "" for ch in (nis or "")).strip()[:20]
    if clean_nis:
        return f"SANTRI-{int(santri_id)} ({clean_nis})"
    return f"SANTRI-{int(santri_id)}"


class MainAppAttendanceBridge:
    """Bridges PostgreSQL face gallery -> CV Lab and live face matches -> POST /api/v1/presensi-santri/."""

    def __init__(
        self,
        endpoint_url: str | None = None,
        gallery_sync_url: str | None = None,
        cooldown_seconds: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._cooldowns: dict[str, float] = {}
        self._pg_entries: dict[int, tuple[str, list[float]]] = {}
        self._pg_label_to_id: dict[str, int] = {}
        self._initial_pg_synced = False
        self._last_sync_at: float | None = None
        self._last_sync_error: str | None = None

        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self.endpoint_url = (
            endpoint_url
            or os.environ.get("CV_MAIN_BACKEND_PRESENSI_URL")
            or DEFAULT_PRESENSI_URL
        ).strip()
        self.gallery_sync_url = (
            gallery_sync_url
            or os.environ.get("CV_MAIN_BACKEND_GALLERY_URL")
            or DEFAULT_GALLERY_SYNC_URL
        ).strip()
        self.cooldown_seconds = float(
            cooldown_seconds
            if cooldown_seconds is not None
            else os.environ.get("CV_MAIN_BRIDGE_COOLDOWN_SEC", "120")
        )
        self.kamera_id = int(os.environ.get("CV_MAIN_BRIDGE_KAMERA_ID", "1"))
        self.lokasi_kamera = os.environ.get("CV_MAIN_BRIDGE_LOKASI", "CV Lab (Port 8765)")

    def resolve_santri_id(
        self,
        participant_id: str,
        santri_id_map: dict[str, int] | None = None,
    ) -> int | None:
        pid = str(participant_id or "").strip()
        if not pid or pid == "Unknown":
            return None

        merged = _load_configured_id_map()
        if santri_id_map:
            merged.update(_parse_id_map(santri_id_map))
        if pid in merged:
            return merged[pid]

        with self._lock:
            if pid in self._pg_label_to_id:
                return self._pg_label_to_id[pid]

        m = _SANTRI_PREFIX_RE.match(pid)
        if m:
            return int(m.group(1))
        if pid.isdigit():
            return int(pid)
        return None

    def _apply_gallery_to_engine(self, engine, store=None) -> dict[str, list[float]]:
        merged: dict[str, list[float]] = {}
        if store is not None:
            for k, v in (store.get_all_participant_embeddings() or {}).items():
                merged[str(k)] = v
        with self._lock:
            for _sid, (lbl, vec) in sorted(self._pg_entries.items()):
                merged[lbl] = vec
        if engine is not None:
            engine.set_gallery(merged)
        return merged

    def upsert_santri_embedding(
        self,
        engine,
        store,
        *,
        santri_id: int,
        embedding: list[float],
        nama: str = "",
        nis: str = "",
    ) -> dict[str, Any]:
        norm_vec = _normalize_vec_512(embedding)
        if norm_vec is None:
            raise ValueError("Embedding wajib berupa vektor float 512-dimensi yang valid dan tidak nol.")
        sid = int(santri_id)
        label = make_canonical_gallery_label(sid, nama=nama, nis=nis)

        with self._lock:
            prev = self._pg_entries.get(sid)
            if prev is not None:
                self._pg_label_to_id.pop(prev[0], None)
            self._pg_entries[sid] = (label, norm_vec)
            self._pg_label_to_id[label] = sid
            self._last_sync_at = time.time()
            self._last_sync_error = None

        merged = self._apply_gallery_to_engine(engine, store)
        return {
            "santri_id": sid,
            "label": label,
            "enrolled_count": len(merged),
            "pg_gallery_count": len(self._pg_entries),
        }

    def remove_santri_embedding(
        self,
        engine,
        store,
        santri_id: int,
    ) -> dict[str, Any]:
        sid = int(santri_id)
        with self._lock:
            prev = self._pg_entries.pop(sid, None)
            if prev is not None:
                self._pg_label_to_id.pop(prev[0], None)
                self._cooldowns.pop(prev[0], None)
            self._cooldowns.pop(str(sid), None)

        merged = self._apply_gallery_to_engine(engine, store)
        return {
            "removed_santri_id": sid,
            "was_present": prev is not None,
            "enrolled_count": len(merged),
            "pg_gallery_count": len(self._pg_entries),
        }

    def sync_from_main_backend(
        self,
        engine,
        store=None,
        *,
        get_fn=None,
    ) -> dict[str, Any]:
        fetcher = get_fn or (lambda url: httpx.get(url, timeout=3.0))
        try:
            resp = fetcher(self.gallery_sync_url)
            status_code = getattr(resp, "status_code", None)
            if status_code != 200:
                err = f"HTTP {status_code}"
                with self._lock:
                    self._last_sync_error = err
                return {"synced": False, "error": err, "pg_gallery_count": len(self._pg_entries)}
            payload = resp.json() if hasattr(resp, "json") else {}
            items = payload.get("items") or []
            new_entries: dict[int, tuple[str, list[float]]] = {}
            new_map: dict[str, int] = {}
            for item in items:
                if not isinstance(item, dict) or item.get("santri_id") is None:
                    continue
                sid = int(item["santri_id"])
                vec = _normalize_vec_512(item.get("embedding"))
                if vec is None:
                    continue
                lbl = make_canonical_gallery_label(
                    sid,
                    nama=str(item.get("nama_lengkap") or item.get("nama") or ""),
                    nis=str(item.get("nis") or ""),
                )
                new_entries[sid] = (lbl, vec)
                new_map[lbl] = sid

            with self._lock:
                self._pg_entries = new_entries
                self._pg_label_to_id = new_map
                self._initial_pg_synced = True
                self._last_sync_at = time.time()
                self._last_sync_error = None

            merged = self._apply_gallery_to_engine(engine, store)
            return {
                "synced": True,
                "pg_gallery_count": len(new_entries),
                "enrolled_count": len(merged),
                "labels": [v[0] for v in new_entries.values()],
            }
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._last_sync_error = err
            return {"synced": False, "error": err, "pg_gallery_count": len(self._pg_entries)}

    def forward_face_match(
        self,
        participant_id: str,
        *,
        similarity: float | None = None,
        confidence: float | None = None,
        track_id: str | None = None,
        santri_id_map: dict[str, int] | None = None,
        kamera_id: int | None = None,
        lokasi_kamera: str | None = None,
        force: bool = False,
        post_fn=None,
    ) -> dict[str, Any]:
        sid = self.resolve_santri_id(participant_id, santri_id_map=santri_id_map)
        if sid is None:
            return {
                "participant_id": participant_id,
                "forwarded": False,
                "reason": "participant_id bukan santri PostgreSQL dan tidak ada di CV_MAIN_SANTRI_ID_MAP",
            }

        now = time.monotonic()
        cooldown_key = str(sid)
        with self._lock:
            last = self._cooldowns.get(cooldown_key)
            if not force and last is not None and (now - last) < self.cooldown_seconds:
                return {
                    "participant_id": participant_id,
                    "santri_id": sid,
                    "forwarded": False,
                    "reason": "cooldown_active",
                }

        payload = {
            "santri_id": sid,
            "track_id": str(track_id) if track_id else None,
            "kamera_id": int(kamera_id if kamera_id is not None else self.kamera_id),
            "confidence_score": round(float(confidence), 4) if confidence is not None else None,
            "similarity_score": round(float(similarity), 4) if similarity is not None else None,
            "lokasi_kamera": lokasi_kamera or self.lokasi_kamera,
        }
        sender = post_fn or (lambda url, json: httpx.post(url, json=json, timeout=2.5))
        try:
            resp = sender(self.endpoint_url, json=payload)
            status_code = getattr(resp, "status_code", None)
            ok = status_code is not None and 200 <= int(status_code) < 300
            if ok:
                with self._lock:
                    self._cooldowns[cooldown_key] = now
            return {
                "participant_id": participant_id,
                "santri_id": sid,
                "forwarded": ok,
                "status_code": status_code,
                "endpoint": self.endpoint_url,
                "reason": "ok" if ok else f"http_{status_code}",
            }
        except Exception as exc:
            return {
                "participant_id": participant_id,
                "santri_id": sid,
                "forwarded": False,
                "endpoint": self.endpoint_url,
                "reason": f"unreachable: {type(exc).__name__}: {exc}",
            }

    def start_worker(self, engine, store=None) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()

            def _loop() -> None:
                last_retry = 0.0
                while not self._stop_event.is_set():
                    try:
                        if not self._initial_pg_synced and (time.monotonic() - last_retry) >= 10.0:
                            last_retry = time.monotonic()
                            self.sync_from_main_backend(engine, store)

                        live = engine.status()
                        if live.get("state") == "running" and live.get("mode") == "lab_active":
                            obs = live.get("observation") or {}
                            tracks = obs.get("tracks") or []
                            faces = obs.get("faces") or []
                            top_conf = (
                                max((float(f.get("detection_confidence") or 0.0) for f in faces), default=None)
                                if faces
                                else None
                            )
                            thresh = float(getattr(engine, "identity_threshold", 0.45))
                            for trk in tracks:
                                lbl = trk.get("identity_label")
                                sim = trk.get("similarity")
                                if (
                                    lbl
                                    and lbl != "Unknown"
                                    and isinstance(sim, (int, float))
                                    and float(sim) >= thresh
                                ):
                                    self.forward_face_match(
                                        str(lbl),
                                        similarity=float(sim),
                                        confidence=top_conf,
                                        track_id=str(trk.get("track_id", "")),
                                    )
                    except Exception:
                        pass
                    self._stop_event.wait(0.5)

            self._worker_thread = threading.Thread(
                target=_loop,
                name="cv-main-attendance-bridge",
                daemon=True,
            )
            self._worker_thread.start()

    def stop_worker(self) -> None:
        self._stop_event.set()
        t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._worker_thread = None

    def active_gallery_summary(self) -> dict[str, Any]:
        with self._lock:
            items = [
                {"santri_id": sid, "label": lbl}
                for sid, (lbl, _vec) in sorted(self._pg_entries.items())
            ]
            return {
                "pg_gallery_count": len(items),
                "items": items,
                "initial_pg_synced": self._initial_pg_synced,
                "last_sync_error": self._last_sync_error,
            }

    def status(self) -> dict[str, Any]:
        configured_map = _load_configured_id_map()
        with self._lock:
            cooldown_keys = list(self._cooldowns.keys())
            pg_items = [
                {"santri_id": sid, "label": lbl}
                for sid, (lbl, _vec) in sorted(self._pg_entries.items())
            ]
            synced = self._initial_pg_synced
            last_err = self._last_sync_error
        return {
            "endpoint_url": self.endpoint_url,
            "gallery_sync_url": self.gallery_sync_url,
            "kamera_id": self.kamera_id,
            "lokasi_kamera": self.lokasi_kamera,
            "cooldown_seconds": self.cooldown_seconds,
            "tracked_cooldowns": len(cooldown_keys),
            "pg_gallery_count": len(pg_items),
            "pg_gallery_items": pg_items,
            "initial_pg_synced": synced,
            "last_sync_error": last_err,
            "env_santri_map_count": len(configured_map),
            "santri_id_map": configured_map,
            "mapping_hint": (
                "Santri dari PostgreSQL otomatis terpetakan via SANTRI-<id>; "
                "untuk lab uji gunakan CV_MAIN_SANTRI_ID_MAP='{\"SIM-001\": 1}'."
            ),
        }
