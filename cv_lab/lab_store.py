"""Isolated local SQLite store for Standalone Computer Vision Laboratory.

Stores laboratory test participants (non-biometric IDs + numeric quality checks only),
local KBM simulation sessions, simulated attendance drafts/final records, audit logs,
and mode transition events. Strictly separated from PostgreSQL and external main apps;
never stores face images, biometric embeddings, or anonymous Track IDs linked to people.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import re
import sqlite3
import threading

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_LAB_DB_PATH = ROOT_DIR / "local_lab_data" / "lab_local_store.sqlite3"

POSE_KEYS = ("front", "right", "left", "up", "down")
POSE_COLUMNS = {
    "front": "pose_front_ok",
    "right": "pose_right_ok",
    "left": "pose_left_ok",
    "up": "pose_up_ok",
    "down": "pose_down_ok",
}
_FORBIDDEN_KEYS = ("image", "photo", "foto", "embedding", "biometric", "descriptor", "track_id")
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,39}$")

SESSION_STATUSES = ("SCHEDULED", "ACTIVE", "REVIEW", "FINALIZED", "CANCELLED")
ATTENDANCE_STATUSES = ("Hadir", "Izin", "Sakit", "Alpa")
ALLOWED_SESSION_TRANSITIONS = {
    "SCHEDULED": ("ACTIVE", "CANCELLED"),
    "ACTIVE": ("REVIEW", "CANCELLED"),
    "REVIEW": ("ACTIVE", "FINALIZED", "CANCELLED"),
    "FINALIZED": (),
    "CANCELLED": (),
}

KBM_SCHEDULES = {
    "research": [
        {
            "key": "research_sesi_1",
            "label": "Sesi 1 · 08.00–09.30 (Jadwal Penelitian)",
            "start_time": "08:00",
            "end_time": "09:30",
            "schedule_type": "research",
            "is_break": False,
        },
        {
            "key": "research_break",
            "label": "Istirahat · 09.30–10.00 (Non-Sesi)",
            "start_time": "09:30",
            "end_time": "10:00",
            "schedule_type": "research",
            "is_break": True,
        },
        {
            "key": "research_sesi_2",
            "label": "Sesi 2 · 10.00–11.30 (Jadwal Penelitian)",
            "start_time": "10:00",
            "end_time": "11:30",
            "schedule_type": "research",
            "is_break": False,
        },
    ],
    "demo": [
        {
            "key": "demo_uas_short",
            "label": "Mode Demonstrasi UAS · Durasi Singkat 5 Menit (SIMULASI)",
            "start_time": "08:00",
            "end_time": "08:05",
            "duration_minutes": 5,
            "reference_research_slot": "08.00–09.30 (Sesi 1) / 10.00–11.30 (Sesi 2)",
            "schedule_type": "demo",
            "is_break": False,
        },
    ],
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lab_participants (
    participant_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    test_class TEXT NOT NULL DEFAULT 'Uji-Lab',
    is_active INTEGER NOT NULL DEFAULT 1,
    pose_front_ok INTEGER NOT NULL DEFAULT 0,
    pose_right_ok INTEGER NOT NULL DEFAULT 0,
    pose_left_ok INTEGER NOT NULL DEFAULT 0,
    pose_up_ok INTEGER NOT NULL DEFAULT 0,
    pose_down_ok INTEGER NOT NULL DEFAULT 0,
    last_quality_summary_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lab_kbm_sessions (
    session_id TEXT PRIMARY KEY,
    subject_name TEXT NOT NULL,
    teacher_name TEXT NOT NULL DEFAULT 'Guru Simulasi',
    test_class TEXT NOT NULL,
    session_date TEXT NOT NULL DEFAULT '',
    start_time TEXT NOT NULL DEFAULT '08:00',
    end_time TEXT NOT NULL DEFAULT '09:30',
    schedule_type TEXT NOT NULL DEFAULT 'research',
    schedule_label TEXT NOT NULL,
    mode_used TEXT NOT NULL DEFAULT 'lab_active',
    status TEXT NOT NULL DEFAULT 'SCHEDULED',
    is_simulation INTEGER NOT NULL DEFAULT 1,
    record_label TEXT NOT NULL DEFAULT 'SIMULASI',
    started_at TEXT,
    ended_at TEXT,
    finalized_at TEXT,
    finalized_by TEXT,
    cancelled_at TEXT,
    updated_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lab_kbm_session_participants (
    session_id TEXT NOT NULL,
    participant_id TEXT NOT NULL,
    added_at TEXT NOT NULL,
    is_simulation INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (session_id, participant_id),
    FOREIGN KEY (session_id) REFERENCES lab_kbm_sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (participant_id) REFERENCES lab_participants(participant_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS lab_attendance_records (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    participant_id TEXT NOT NULL,
    status TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'BELUM_TERVERIFIKASI',
    verification_source TEXT NOT NULL,
    verified_at TEXT,
    teacher_note TEXT NOT NULL DEFAULT '',
    manual_corrected INTEGER NOT NULL DEFAULT 0,
    corrected_by TEXT,
    corrected_at TEXT,
    is_simulation INTEGER NOT NULL DEFAULT 1,
    record_label TEXT NOT NULL DEFAULT 'SIMULASI',
    updated_at TEXT NOT NULL,
    UNIQUE(session_id, participant_id),
    FOREIGN KEY (session_id) REFERENCES lab_kbm_sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (participant_id) REFERENCES lab_participants(participant_id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS lab_attendance_audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    participant_id TEXT NOT NULL,
    action_type TEXT NOT NULL DEFAULT 'MANUAL_CORRECTION',
    previous_status TEXT,
    new_status TEXT NOT NULL,
    reason TEXT NOT NULL,
    actor_label TEXT NOT NULL DEFAULT 'Guru Pengampu (Simulasi)',
    record_label TEXT NOT NULL DEFAULT 'SIMULASI',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES lab_kbm_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS lab_mode_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_mode TEXT NOT NULL,
    to_mode TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'ui',
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lab_participant_embeddings (
    participant_id TEXT PRIMARY KEY,
    embedding_json TEXT NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 1,
    model_name TEXT NOT NULL DEFAULT 'w600k_mbf.onnx',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (participant_id) REFERENCES lab_participants(participant_id) ON DELETE CASCADE
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_lab_db_path(explicit_path: str | Path | None = None) -> Path:
    raw = explicit_path or os.environ.get("CV_LAB_DB_PATH")
    return Path(raw) if raw else DEFAULT_LAB_DB_PATH


def _contains_forbidden_key(obj) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(tok in str(k).lower() for tok in _FORBIDDEN_KEYS):
                return True
            if _contains_forbidden_key(v):
                return True
    elif isinstance(obj, list):
        return any(_contains_forbidden_key(item) for item in obj)
    return False


def _default_quality_summary() -> dict:
    return {
        pose: {
            "pose": pose,
            "status": "pending",
            "passed": False,
            "verification_mode": "auto_quality_plus_manual_pose",
            "face_count": None,
            "detection_confidence": None,
            "laplacian_variance": None,
            "brightness_mean": None,
            "dark_fraction": None,
            "saturated_fraction": None,
            "face_width_px": None,
            "face_height_px": None,
            "checks": None,
            "reason": "Belum diperiksa",
            "checked_at": None,
        }
        for pose in POSE_KEYS
    }


def _row_to_participant(row: sqlite3.Row) -> dict:
    raw_json = row["last_quality_summary_json"]
    summary = _default_quality_summary()
    if raw_json:
        try:
            loaded = json.loads(raw_json)
            if isinstance(loaded, dict):
                for pose in POSE_KEYS:
                    if isinstance(loaded.get(pose), dict):
                        summary[pose] = {**summary[pose], **loaded[pose]}
        except json.JSONDecodeError:
            pass

    poses_passed = sum(1 for col in POSE_COLUMNS.values() if bool(row[col]))
    return {
        "participant_id": row["participant_id"],
        "full_name": row["full_name"],
        "test_class": row["test_class"],
        "is_active": bool(row["is_active"]),
        "pose_front_ok": bool(row["pose_front_ok"]),
        "pose_right_ok": bool(row["pose_right_ok"]),
        "pose_left_ok": bool(row["pose_left_ok"]),
        "pose_up_ok": bool(row["pose_up_ok"]),
        "pose_down_ok": bool(row["pose_down_ok"]),
        "poses_passed_count": poses_passed,
        "all_poses_passed": poses_passed == 5,
        "quality_summary": summary,
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


class DuplicateParticipantError(RuntimeError):
    """Raised when attempting to register an already existing participant_id."""


class ParticipantNotFoundError(LookupError):
    """Raised when a requested participant_id does not exist."""


class LabValidationError(ValueError):
    """Raised when a KBM simulation input violates validation rules (HTTP 400)."""


class LabForbiddenActionError(PermissionError):
    """Raised when an action is disallowed by participant or lab policy (HTTP 403)."""


class LabNotFoundError(LookupError):
    """Raised when a KBM session or participant record is not found (HTTP 404)."""


class LabConflictError(RuntimeError):
    """Raised on duplicate verification, finalized lock, or invalid state transition (HTTP 409)."""


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _parse_qr_or_id(identifier: str, source: str) -> str:
    raw = (identifier or "").strip()
    if not raw:
        raise LabValidationError("ID peserta atau payload QR wajib diisi.")
    if source.upper() == "QR" and raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("participant_id"):
                raw = str(obj["participant_id"]).strip()
        except json.JSONDecodeError as exc:
            raise LabValidationError("Format JSON QR tidak valid.") from exc
    if raw.upper().startswith("QR:"):
        raw = raw[3:].strip()
    if not _ID_PATTERN.match(raw):
        raise LabValidationError(
            "ID peserta pada input/QR harus 2–40 karakter (huruf, angka, '-' atau '_')."
        )
    return raw


class LabStore:
    """Thread-safe local SQLite storage for standalone CV laboratory state."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = resolve_lab_db_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            # Non-destructive column additions preserving any existing lab_participants / sessions rows
            _ensure_column(conn, "lab_participants", "is_simulation", "INTEGER NOT NULL DEFAULT 0")
            _ensure_column(conn, "lab_participants", "record_label", "TEXT NOT NULL DEFAULT 'UJI_LAB'")
            _ensure_column(conn, "lab_kbm_sessions", "teacher_name", "TEXT NOT NULL DEFAULT 'Guru Simulasi'")
            _ensure_column(conn, "lab_kbm_sessions", "session_date", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "lab_kbm_sessions", "start_time", "TEXT NOT NULL DEFAULT '08:00'")
            _ensure_column(conn, "lab_kbm_sessions", "end_time", "TEXT NOT NULL DEFAULT '09:30'")
            _ensure_column(conn, "lab_kbm_sessions", "schedule_type", "TEXT NOT NULL DEFAULT 'research'")
            _ensure_column(conn, "lab_kbm_sessions", "is_simulation", "INTEGER NOT NULL DEFAULT 1")
            _ensure_column(conn, "lab_kbm_sessions", "record_label", "TEXT NOT NULL DEFAULT 'SIMULASI'")
            _ensure_column(conn, "lab_kbm_sessions", "finalized_by", "TEXT")
            _ensure_column(conn, "lab_kbm_sessions", "cancelled_at", "TEXT")
            _ensure_column(conn, "lab_kbm_sessions", "updated_at", "TEXT")
            _ensure_column(
                conn,
                "lab_attendance_records",
                "verification_status",
                "TEXT NOT NULL DEFAULT 'BELUM_TERVERIFIKASI'",
            )
            _ensure_column(conn, "lab_attendance_records", "teacher_note", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "lab_attendance_records", "manual_corrected", "INTEGER NOT NULL DEFAULT 0")
            _ensure_column(conn, "lab_attendance_records", "corrected_by", "TEXT")
            _ensure_column(conn, "lab_attendance_records", "corrected_at", "TEXT")
            _ensure_column(conn, "lab_attendance_records", "is_simulation", "INTEGER NOT NULL DEFAULT 1")
            _ensure_column(conn, "lab_attendance_records", "record_label", "TEXT NOT NULL DEFAULT 'SIMULASI'")
            _ensure_column(
                conn,
                "lab_attendance_audit_logs",
                "action_type",
                "TEXT NOT NULL DEFAULT 'MANUAL_CORRECTION'",
            )
            _ensure_column(conn, "lab_attendance_audit_logs", "record_label", "TEXT NOT NULL DEFAULT 'SIMULASI'")

    @staticmethod
    def validate_participant_fields(
        participant_id: str | None,
        full_name: str,
        test_class: str,
        *,
        require_id: bool = True,
    ) -> tuple[str | None, str, str]:
        clean_id = None
        if require_id:
            clean_id = (participant_id or "").strip()
            if not _ID_PATTERN.match(clean_id):
                raise ValueError(
                    "ID peserta wajib 2–40 karakter (huruf, angka, '-' atau '_', diawali huruf/angka)."
                )
        clean_name = " ".join((full_name or "").split())
        if len(clean_name) < 2 or len(clean_name) > 100:
            raise ValueError("Nama peserta wajib 2–100 karakter.")
        clean_class = " ".join((test_class or "").split())
        if len(clean_class) < 1 or len(clean_class) > 40:
            raise ValueError("Kelas peserta wajib 1–40 karakter.")
        return clean_id, clean_name, clean_class

    def create_participant(
        self,
        participant_id: str,
        full_name: str,
        test_class: str,
        is_active: bool = True,
    ) -> dict:
        clean_id, clean_name, clean_class = self.validate_participant_fields(
            participant_id, full_name, test_class, require_id=True
        )
        now = utc_now_iso()
        init_json = json.dumps(_default_quality_summary())
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT participant_id FROM lab_participants WHERE LOWER(participant_id) = LOWER(?)",
                (clean_id,),
            ).fetchone()
            if existing is not None:
                raise DuplicateParticipantError(
                    f"ID peserta '{existing['participant_id']}' sudah terdaftar (duplikat ditolak)."
                )
            conn.execute(
                """
                INSERT INTO lab_participants (
                    participant_id, full_name, test_class, is_active,
                    pose_front_ok, pose_right_ok, pose_left_ok, pose_up_ok, pose_down_ok,
                    last_quality_summary_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0, ?, ?, ?)
                """,
                (clean_id, clean_name, clean_class, 1 if is_active else 0, init_json, now, now),
            )
            row = conn.execute(
                "SELECT * FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
        return _row_to_participant(row)

    def get_participant(self, participant_id: str) -> dict:
        clean_id = (participant_id or "").strip()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
        if row is None:
            raise ParticipantNotFoundError(f"Peserta '{clean_id}' tidak ditemukan.")
        return _row_to_participant(row)

    def list_participants(
        self,
        q: str = "",
        test_class: str = "",
        status: str = "all",
    ) -> dict:
        query_norm = (q or "").strip().lower()
        class_norm = (test_class or "").strip()
        status_norm = (status or "all").strip().lower()

        where = []
        params: list = []
        if query_norm:
            like = f"%{query_norm}%"
            where.append("(LOWER(participant_id) LIKE ? OR LOWER(full_name) LIKE ?)")
            params.extend([like, like])
        if class_norm and class_norm.upper() != "ALL":
            where.append("test_class = ?")
            params.append(class_norm)
        if status_norm == "active":
            where.append("is_active = 1")
        elif status_norm == "inactive":
            where.append("is_active = 0")
        elif status_norm != "all":
            raise ValueError("Filter status harus 'all', 'active', atau 'inactive'.")

        sql = "SELECT * FROM lab_participants"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC, participant_id ASC"

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            classes_rows = conn.execute(
                "SELECT DISTINCT test_class FROM lab_participants ORDER BY test_class ASC"
            ).fetchall()
            total = conn.execute("SELECT COUNT(*) FROM lab_participants").fetchone()[0]
            active = conn.execute("SELECT COUNT(*) FROM lab_participants WHERE is_active = 1").fetchone()[0]

        items = [_row_to_participant(r) for r in rows]
        return {
            "items": items,
            "classes": [r["test_class"] for r in classes_rows],
            "counts": {
                "total": int(total),
                "active": int(active),
                "inactive": int(total) - int(active),
                "filtered": len(items),
            },
        }

    def update_participant(
        self,
        participant_id: str,
        full_name: str,
        test_class: str,
        is_active: bool,
    ) -> dict:
        _, clean_name, clean_class = self.validate_participant_fields(
            participant_id, full_name, test_class, require_id=False
        )
        clean_id = (participant_id or "").strip()
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE lab_participants
                SET full_name = ?, test_class = ?, is_active = ?, updated_at = ?
                WHERE participant_id = ?
                """,
                (clean_name, clean_class, 1 if is_active else 0, now, clean_id),
            )
            if cur.rowcount == 0:
                raise ParticipantNotFoundError(f"Peserta '{clean_id}' tidak ditemukan.")
            row = conn.execute(
                "SELECT * FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
        return _row_to_participant(row)

    def set_participant_status(self, participant_id: str, is_active: bool) -> dict:
        clean_id = (participant_id or "").strip()
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE lab_participants SET is_active = ?, updated_at = ? WHERE participant_id = ?",
                (1 if is_active else 0, now, clean_id),
            )
            if cur.rowcount == 0:
                raise ParticipantNotFoundError(f"Peserta '{clean_id}' tidak ditemukan.")
            row = conn.execute(
                "SELECT * FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
        return _row_to_participant(row)

    def delete_participant(self, participant_id: str) -> None:
        clean_id = (participant_id or "").strip()
        with self._lock, self._connect() as conn:
            finalized_ref = conn.execute(
                """
                SELECT s.session_id
                FROM lab_kbm_session_participants sp
                JOIN lab_kbm_sessions s ON s.session_id = sp.session_id
                WHERE sp.participant_id = ? AND UPPER(s.status) = 'FINALIZED'
                LIMIT 1
                """,
                (clean_id,),
            ).fetchone()
            if finalized_ref is not None:
                raise LabConflictError(
                    f"Peserta '{clean_id}' terikat pada sesi KBM '{finalized_ref['session_id']}' yang sudah FINALIZED."
                )
            conn.execute(
                "DELETE FROM lab_kbm_session_participants WHERE participant_id = ?",
                (clean_id,),
            )
            conn.execute(
                "DELETE FROM lab_attendance_records WHERE participant_id = ?",
                (clean_id,),
            )
            cur = conn.execute(
                "DELETE FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            )
            if cur.rowcount == 0:
                raise ParticipantNotFoundError(f"Peserta '{clean_id}' tidak ditemukan.")

    def save_pose_quality_result(self, participant_id: str, pose: str, result: dict) -> dict:
        if pose not in POSE_COLUMNS:
            raise ValueError("Posisi pemeriksaan harus salah satu dari: front, right, left, up, down.")
        if _contains_forbidden_key(result):
            raise ValueError("Payload kualitas dilarang mengandung citra, embedding biometrik, atau track_id.")

        clean_id = (participant_id or "").strip()
        now = utc_now_iso()
        col_name = POSE_COLUMNS[pose]
        passed_flag = 1 if result.get("passed") else 0

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                raise ParticipantNotFoundError(f"Peserta '{clean_id}' tidak ditemukan.")
            participant = _row_to_participant(row)
            summary = participant["quality_summary"]
            summary[pose] = result
            conn.execute(
                f"UPDATE lab_participants SET {col_name} = ?, last_quality_summary_json = ?, updated_at = ? WHERE participant_id = ?",
                (passed_flag, json.dumps(summary), now, clean_id),
            )
            updated = conn.execute(
                "SELECT * FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
        return _row_to_participant(updated)

    def get_counts(self) -> dict:
        with self._lock, self._connect() as conn:
            participants = conn.execute("SELECT COUNT(*) FROM lab_participants").fetchone()[0]
            active_participants = conn.execute(
                "SELECT COUNT(*) FROM lab_participants WHERE is_active = 1"
            ).fetchone()[0]
            all_five_passed = conn.execute(
                """
                SELECT COUNT(*) FROM lab_participants
                WHERE pose_front_ok = 1 AND pose_right_ok = 1
                  AND pose_left_ok = 1 AND pose_up_ok = 1 AND pose_down_ok = 1
                """
            ).fetchone()[0]
            kbm_sessions = conn.execute("SELECT COUNT(*) FROM lab_kbm_sessions").fetchone()[0]
            finalized_sessions = conn.execute(
                "SELECT COUNT(*) FROM lab_kbm_sessions WHERE UPPER(status) = 'FINALIZED'"
            ).fetchone()[0]
            attendance_records = conn.execute("SELECT COUNT(*) FROM lab_attendance_records").fetchone()[0]
            audit_logs = conn.execute("SELECT COUNT(*) FROM lab_attendance_audit_logs").fetchone()[0]
            mode_events = conn.execute("SELECT COUNT(*) FROM lab_mode_events").fetchone()[0]
            cols = conn.execute("PRAGMA table_info(lab_participants)").fetchall()
            col_names = [row["name"] for row in cols]

        forbidden = ("image", "photo", "foto", "embedding", "biometric", "descriptor")
        has_biometric_col = any(any(tok in c.lower() for tok in forbidden) for c in col_names)
        return {
            "engine": "SQLite Lokal Terisolasi (bukan PostgreSQL utama)",
            "db_filename": self.db_path.name,
            "participant_count": int(participants),
            "active_participant_count": int(active_participants),
            "participants_all_5_poses_passed": int(all_five_passed),
            "kbm_session_count": int(kbm_sessions),
            "finalized_session_count": int(finalized_sessions),
            "attendance_record_count": int(attendance_records),
            "audit_log_count": int(audit_logs),
            "mode_event_count": int(mode_events),
            "has_image_or_embedding_columns": has_biometric_col,
        }

    # --- MENU 5: Simulasi Presensi KBM & Human-in-the-Loop (SIMULASI LOKAL) ---

    @staticmethod
    def get_kbm_schedules() -> dict:
        return KBM_SCHEDULES

    @staticmethod
    def _row_to_session_summary(conn: sqlite3.Connection, srow: sqlite3.Row) -> dict:
        sid = srow["session_id"]
        enrolled = conn.execute(
            """
            SELECT p.participant_id, p.full_name, p.test_class, p.is_active,
                   COALESCE(p.record_label, 'UJI_LAB') AS participant_label
            FROM lab_kbm_session_participants sp
            JOIN lab_participants p ON p.participant_id = sp.participant_id
            WHERE sp.session_id = ?
            ORDER BY p.participant_id ASC
            """,
            (sid,),
        ).fetchall()
        records = {
            r["participant_id"]: r
            for r in conn.execute(
                "SELECT * FROM lab_attendance_records WHERE session_id = ?",
                (sid,),
            ).fetchall()
        }
        audit_manual_count = conn.execute(
            """
            SELECT COUNT(*) FROM lab_attendance_audit_logs
            WHERE session_id = ? AND action_type = 'MANUAL_CORRECTION'
            """,
            (sid,),
        ).fetchone()[0]

        enrolled_count = len(enrolled)
        verified_count = 0
        hadir_count = 0
        izin_count = 0
        sakit_count = 0
        alpa_count = 0
        unreviewed_count = 0
        corrected_rows_count = 0
        unverified_list = []

        for p in enrolled:
            rec = records.get(p["participant_id"])
            if rec and rec["verification_status"] == "TERVERIFIKASI":
                verified_count += 1
            else:
                unverified_list.append(
                    {
                        "participant_id": p["participant_id"],
                        "full_name": p["full_name"],
                        "test_class": p["test_class"],
                        "current_status": rec["status"] if rec else "Belum Diperiksa",
                    }
                )
            st = rec["status"] if rec else "Belum Diperiksa"
            if st == "Hadir":
                hadir_count += 1
            elif st == "Izin":
                izin_count += 1
            elif st == "Sakit":
                sakit_count += 1
            elif st == "Alpa":
                alpa_count += 1
            else:
                unreviewed_count += 1
            if rec and int(rec["manual_corrected"] or 0) == 1:
                corrected_rows_count += 1

        unverified_count = enrolled_count - verified_count
        resolved_count = enrolled_count - unreviewed_count
        progress_pct = round((resolved_count / enrolled_count) * 100.0, 1) if enrolled_count else 0.0
        status_norm = str(srow["status"]).upper()
        notif_msg = (
            f"Terdapat {unverified_count} peserta yang belum tercatat. Silakan lakukan pemeriksaan sebelum finalisasi presensi."
            if unverified_count > 0
            else "Seluruh peserta sesi sudah terverifikasi."
        )

        return {
            "session_id": sid,
            "subject_name": srow["subject_name"],
            "teacher_name": srow["teacher_name"],
            "test_class": srow["test_class"],
            "session_date": srow["session_date"],
            "start_time": srow["start_time"],
            "end_time": srow["end_time"],
            "schedule_type": srow["schedule_type"],
            "schedule_label": srow["schedule_label"],
            "mode_used": srow["mode_used"],
            "status": status_norm,
            "is_locked": status_norm in ("FINALIZED", "CANCELLED"),
            "is_simulation": True,
            "record_label": srow["record_label"] or "SIMULASI",
            "started_at": srow["started_at"],
            "ended_at": srow["ended_at"],
            "finalized_at": srow["finalized_at"],
            "finalized_by": srow["finalized_by"],
            "cancelled_at": srow["cancelled_at"],
            "created_at": srow["created_at"],
            "updated_at": srow["updated_at"],
            "stats": {
                "enrolled_count": enrolled_count,
                "verified_count": verified_count,
                "unverified_count": unverified_count,
                "hadir_count": hadir_count,
                "izin_count": izin_count,
                "sakit_count": sakit_count,
                "alpa_count": alpa_count,
                "unreviewed_count": unreviewed_count,
                "manual_correction_count": int(audit_manual_count),
                "corrected_participants_count": corrected_rows_count,
                "finalization_progress_percent": progress_pct,
                "ready_to_finalize": status_norm == "REVIEW" and enrolled_count > 0 and unreviewed_count == 0,
            },
            "unverified_notification": {
                "has_unverified": unverified_count > 0,
                "unverified_count": unverified_count,
                "message": notif_msg,
                "participants": unverified_list,
            },
        }

    def list_kbm_sessions(self) -> list[dict]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lab_kbm_sessions ORDER BY created_at DESC, session_id DESC"
            ).fetchall()
            return [self._row_to_session_summary(conn, r) for r in rows]

    def create_kbm_session(
        self,
        *,
        session_id: str,
        subject_name: str,
        teacher_name: str,
        test_class: str,
        session_date: str,
        start_time: str,
        end_time: str,
        schedule_type: str = "research",
        schedule_label: str = "",
        participant_ids: list[str] | None = None,
    ) -> dict:
        clean_sid = (session_id or "").strip()
        if not _ID_PATTERN.match(clean_sid):
            raise LabValidationError("ID sesi wajib 2–40 karakter (huruf, angka, '-' atau '_').")
        clean_subject = " ".join((subject_name or "").split())
        if len(clean_subject) < 2 or len(clean_subject) > 100:
            raise LabValidationError("Nama mata pelajaran wajib 2–100 karakter.")
        clean_teacher = " ".join((teacher_name or "").split())
        if len(clean_teacher) < 2 or len(clean_teacher) > 100:
            raise LabValidationError("Nama guru pengampu simulasi wajib 2–100 karakter.")
        clean_class = " ".join((test_class or "").split())
        if len(clean_class) < 1 or len(clean_class) > 40:
            raise LabValidationError("Kelas sesi KBM wajib 1–40 karakter.")
        clean_date = (session_date or "").strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", clean_date):
            raise LabValidationError("Tanggal sesi wajib format YYYY-MM-DD.")
        clean_start = (start_time or "").strip()
        clean_end = (end_time or "").strip()
        if not re.match(r"^\d{2}[:.]\d{2}$", clean_start) or not re.match(r"^\d{2}[:.]\d{2}$", clean_end):
            raise LabValidationError("Jam mulai dan selesai wajib format HH:MM.")
        clean_start = clean_start.replace(".", ":")
        clean_end = clean_end.replace(".", ":")
        if clean_start >= clean_end:
            raise LabValidationError("Jam mulai harus lebih awal daripada jam selesai.")
        stype = (schedule_type or "research").strip().lower()
        if stype not in ("research", "demo"):
            raise LabValidationError("Jenis jadwal harus 'research' atau 'demo'.")

        if not schedule_label.strip():
            prefix = "Jadwal Penelitian" if stype == "research" else "Mode Demonstrasi UAS (SIMULASI)"
            schedule_label = f"{prefix} · {clean_start}–{clean_end}"

        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            dup = conn.execute(
                "SELECT session_id FROM lab_kbm_sessions WHERE LOWER(session_id) = LOWER(?)",
                (clean_sid,),
            ).fetchone()
            if dup is not None:
                raise LabConflictError(f"ID sesi '{dup['session_id']}' sudah terdaftar.")

            if participant_ids:
                selected_ids = []
                seen = set()
                for raw_pid in participant_ids:
                    pid = (raw_pid or "").strip()
                    if pid and pid not in seen:
                        prow = conn.execute(
                            "SELECT participant_id, test_class FROM lab_participants WHERE participant_id = ?",
                            (pid,),
                        ).fetchone()
                        if prow is None:
                            raise LabNotFoundError(f"Peserta '{pid}' tidak ditemukan.")
                        if prow["test_class"] != clean_class:
                            raise LabConflictError(
                                f"Peserta '{pid}' berada di kelas '{prow['test_class']}', bukan '{clean_class}'."
                            )
                        seen.add(pid)
                        selected_ids.append(pid)
            else:
                selected_ids = [
                    r["participant_id"]
                    for r in conn.execute(
                        """
                        SELECT participant_id FROM lab_participants
                        WHERE test_class = ? AND is_active = 1
                        ORDER BY participant_id ASC
                        """,
                        (clean_class,),
                    ).fetchall()
                ]

            if not selected_ids:
                raise LabValidationError(
                    f"Tidak ada peserta aktif terdaftar pada kelas '{clean_class}' untuk sesi ini."
                )

            conn.execute(
                """
                INSERT INTO lab_kbm_sessions (
                    session_id, subject_name, teacher_name, test_class,
                    session_date, start_time, end_time, schedule_type, schedule_label,
                    mode_used, status, is_simulation, record_label, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'lab_active', 'SCHEDULED', 1, 'SIMULASI', ?, ?)
                """,
                (
                    clean_sid,
                    clean_subject,
                    clean_teacher,
                    clean_class,
                    clean_date,
                    clean_start,
                    clean_end,
                    stype,
                    schedule_label,
                    now,
                    now,
                ),
            )
            for pid in selected_ids:
                conn.execute(
                    """
                    INSERT INTO lab_kbm_session_participants (session_id, participant_id, added_at, is_simulation)
                    VALUES (?, ?, ?, 1)
                    """,
                    (clean_sid, pid, now),
                )
            conn.execute(
                """
                INSERT INTO lab_attendance_audit_logs (
                    session_id, participant_id, action_type, previous_status, new_status,
                    reason, actor_label, record_label, created_at
                ) VALUES (?, '_SESSION_', 'SESSION_CREATED', '-', 'SCHEDULED', ?, ?, 'SIMULASI', ?)
                """,
                (
                    clean_sid,
                    f"Sesi SIMULASI dibuat ({len(selected_ids)} peserta kelas {clean_class})",
                    clean_teacher,
                    now,
                ),
            )
        return self.get_kbm_session_detail(clean_sid)

    def get_kbm_session_detail(self, session_id: str) -> dict:
        clean_sid = (session_id or "").strip()
        with self._lock, self._connect() as conn:
            srow = conn.execute(
                "SELECT * FROM lab_kbm_sessions WHERE session_id = ?",
                (clean_sid,),
            ).fetchone()
            if srow is None:
                raise LabNotFoundError(f"Sesi KBM '{clean_sid}' tidak ditemukan.")

            summary = self._row_to_session_summary(conn, srow)
            enrolled_rows = conn.execute(
                """
                SELECT p.participant_id, p.full_name, p.test_class, p.is_active,
                       COALESCE(p.record_label, 'UJI_LAB') AS participant_label
                FROM lab_kbm_session_participants sp
                JOIN lab_participants p ON p.participant_id = sp.participant_id
                WHERE sp.session_id = ?
                ORDER BY p.participant_id ASC
                """,
                (clean_sid,),
            ).fetchall()
            records = {
                r["participant_id"]: r
                for r in conn.execute(
                    "SELECT * FROM lab_attendance_records WHERE session_id = ?",
                    (clean_sid,),
                ).fetchall()
            }
            participants = []
            for idx, p in enumerate(enrolled_rows, start=1):
                rec = records.get(p["participant_id"])
                participants.append(
                    {
                        "no": idx,
                        "participant_id": p["participant_id"],
                        "full_name": p["full_name"],
                        "test_class": p["test_class"],
                        "is_active": bool(p["is_active"]),
                        "participant_label": p["participant_label"],
                        "verification_status": rec["verification_status"] if rec else "BELUM_TERVERIFIKASI",
                        "attendance_status": rec["status"] if rec else "Belum Diperiksa",
                        "verified_at": rec["verified_at"] if rec else None,
                        "verification_source": rec["verification_source"] if rec else "—",
                        "teacher_note": (rec["teacher_note"] or "") if rec else "",
                        "manual_corrected": bool(rec["manual_corrected"]) if rec else False,
                        "corrected_by": rec["corrected_by"] if rec else None,
                        "corrected_at": rec["corrected_at"] if rec else None,
                    }
                )

            logs = [
                {
                    "log_id": int(lrow["log_id"]),
                    "session_id": lrow["session_id"],
                    "participant_id": lrow["participant_id"],
                    "action_type": lrow["action_type"] or "MANUAL_CORRECTION",
                    "previous_status": lrow["previous_status"],
                    "new_status": lrow["new_status"],
                    "reason": lrow["reason"],
                    "actor_label": lrow["actor_label"],
                    "record_label": lrow["record_label"] or "SIMULASI",
                    "created_at": lrow["created_at"],
                }
                for lrow in conn.execute(
                    """
                    SELECT * FROM lab_attendance_audit_logs
                    WHERE session_id = ?
                    ORDER BY log_id DESC
                    """,
                    (clean_sid,),
                ).fetchall()
            ]
            return {
                "session": summary,
                "participants": participants,
                "audit_logs": logs,
            }

    def transition_kbm_session_status(
        self,
        session_id: str,
        target_status: str,
        reason: str = "",
        actor_label: str = "Operator Lab (Simulasi)",
    ) -> dict:
        clean_sid = (session_id or "").strip()
        target = (target_status or "").strip().upper()
        if target not in SESSION_STATUSES:
            raise LabValidationError(f"Status sesi '{target_status}' tidak dikenal.")
        if target == "FINALIZED":
            return self.finalize_kbm_session(clean_sid, actor_label=actor_label, reason=reason or "Finalisasi sesi")

        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            srow = conn.execute(
                "SELECT * FROM lab_kbm_sessions WHERE session_id = ?",
                (clean_sid,),
            ).fetchone()
            if srow is None:
                raise LabNotFoundError(f"Sesi KBM '{clean_sid}' tidak ditemukan.")
            current = str(srow["status"]).upper()
            if current in ("FINALIZED", "CANCELLED"):
                raise LabConflictError(f"Sesi '{clean_sid}' berstatus {current} dan sudah terkunci.")
            if target == current:
                raise LabConflictError(f"Sesi '{clean_sid}' sudah berstatus {current}.")
            allowed = ALLOWED_SESSION_TRANSITIONS.get(current, ())
            if target not in allowed:
                raise LabConflictError(
                    f"Perpindahan status sesi dari '{current}' ke '{target}' tidak diizinkan."
                )

            started_at = srow["started_at"] or (now if target == "ACTIVE" else None)
            ended_at = srow["ended_at"] or (now if target in ("REVIEW", "CANCELLED") else None)
            cancelled_at = now if target == "CANCELLED" else srow["cancelled_at"]
            conn.execute(
                """
                UPDATE lab_kbm_sessions
                SET status = ?, started_at = ?, ended_at = ?, cancelled_at = ?, updated_at = ?
                WHERE session_id = ?
                """,
                (target, started_at, ended_at, cancelled_at, now, clean_sid),
            )
            conn.execute(
                """
                INSERT INTO lab_attendance_audit_logs (
                    session_id, participant_id, action_type, previous_status, new_status,
                    reason, actor_label, record_label, created_at
                ) VALUES (?, '_SESSION_', 'SESSION_STATUS', ?, ?, ?, ?, 'SIMULASI', ?)
                """,
                (
                    clean_sid,
                    current,
                    target,
                    (reason or "").strip() or f"Perubahan status sesi {current} -> {target}",
                    (actor_label or "Operator Lab (Simulasi)").strip(),
                    now,
                ),
            )
        return self.get_kbm_session_detail(clean_sid)

    def verify_session_participant(
        self,
        session_id: str,
        identifier: str,
        source: str = "ID",
        actor_label: str = "Sistem Verifikasi ID/QR (Simulasi)",
    ) -> dict:
        clean_sid = (session_id or "").strip()
        src_norm = (source or "ID").strip().upper()
        if src_norm not in ("ID", "QR", "FACE"):
            raise LabValidationError("Sumber verifikasi harus 'ID', 'QR', atau 'FACE'.")
        clean_pid = _parse_qr_or_id(identifier, src_norm)
        now = utc_now_iso()

        with self._lock, self._connect() as conn:
            srow = conn.execute(
                "SELECT * FROM lab_kbm_sessions WHERE session_id = ?",
                (clean_sid,),
            ).fetchone()
            if srow is None:
                raise LabNotFoundError(f"Sesi KBM '{clean_sid}' tidak ditemukan.")
            st = str(srow["status"]).upper()
            if st != "ACTIVE":
                raise LabConflictError(
                    f"Verifikasi ditolak: sesi '{clean_sid}' berstatus {st} (harus ACTIVE)."
                )

            prow = conn.execute(
                "SELECT * FROM lab_participants WHERE participant_id = ?",
                (clean_pid,),
            ).fetchone()
            if prow is None:
                raise LabNotFoundError(f"Peserta '{clean_pid}' tidak ditemukan pada registrasi lokal.")
            if not bool(prow["is_active"]):
                raise LabForbiddenActionError(
                    f"Peserta '{clean_pid}' berstatus nonaktif dan tidak diizinkan verifikasi."
                )
            if prow["test_class"] != srow["test_class"]:
                raise LabConflictError(
                    f"Kelas peserta '{clean_pid}' ({prow['test_class']}) tidak sesuai dengan kelas sesi ({srow['test_class']})."
                )
            enrolled = conn.execute(
                """
                SELECT 1 FROM lab_kbm_session_participants
                WHERE session_id = ? AND participant_id = ?
                """,
                (clean_sid, clean_pid),
            ).fetchone()
            if enrolled is None:
                raise LabForbiddenActionError(
                    f"Peserta '{clean_pid}' tidak terdaftar pada daftar peserta sesi '{clean_sid}'."
                )

            existing = conn.execute(
                """
                SELECT * FROM lab_attendance_records
                WHERE session_id = ? AND participant_id = ?
                """,
                (clean_sid, clean_pid),
            ).fetchone()
            if existing is not None and existing["verification_status"] == "TERVERIFIKASI":
                raise LabConflictError(
                    f"Presensi duplikat ditolak: peserta '{clean_pid}' sudah terverifikasi pada {existing['verified_at']}."
                )
            if existing is not None and int(existing["manual_corrected"] or 0) == 1:
                raise LabConflictError(
                    f"Peserta '{clean_pid}' sudah memiliki status koreksi manual '{existing['status']}' oleh guru."
                )

            if src_norm == "FACE":
                v_source = "VERIFIKASI_WAJAH"
            elif src_norm == "QR":
                v_source = "VERIFIKASI_QR"
            else:
                v_source = "VERIFIKASI_ID"
            conn.execute(
                """
                INSERT INTO lab_attendance_records (
                    session_id, participant_id, status, verification_status,
                    verification_source, verified_at, teacher_note, manual_corrected,
                    is_simulation, record_label, updated_at
                ) VALUES (?, ?, 'Hadir', 'TERVERIFIKASI', ?, ?, '', 0, 1, 'SIMULASI', ?)
                ON CONFLICT(session_id, participant_id) DO UPDATE SET
                    status = 'Hadir',
                    verification_status = 'TERVERIFIKASI',
                    verification_source = excluded.verification_source,
                    verified_at = excluded.verified_at,
                    updated_at = excluded.updated_at
                """,
                (clean_sid, clean_pid, v_source, now, now),
            )
            conn.execute(
                """
                INSERT INTO lab_attendance_audit_logs (
                    session_id, participant_id, action_type, previous_status, new_status,
                    reason, actor_label, record_label, created_at
                ) VALUES (?, ?, 'AUTO_VERIFICATION', 'Belum Diperiksa', 'Hadir', ?, ?, 'SIMULASI', ?)
                """,
                (
                    clean_sid,
                    clean_pid,
                    f"Verifikasi otomatis via {v_source} (SIMULASI)",
                    (actor_label or "Sistem Verifikasi ID/QR (Simulasi)").strip(),
                    now,
                ),
            )

        detail = self.get_kbm_session_detail(clean_sid)
        return {
            "verified_participant": {
                "participant_id": clean_pid,
                "full_name": prow["full_name"],
                "test_class": prow["test_class"],
                "status": "Hadir",
                "verification_source": v_source,
                "verified_at": now,
            },
            **detail,
        }

    def correct_session_attendance(
        self,
        session_id: str,
        participant_id: str,
        new_status: str,
        reason: str,
        actor_label: str = "Guru Pengampu (Simulasi)",
    ) -> dict:
        clean_sid = (session_id or "").strip()
        clean_pid = (participant_id or "").strip()
        clean_status = (new_status or "").strip().title()
        if clean_status not in ATTENDANCE_STATUSES:
            raise LabValidationError("Status kehadiran koreksi harus Hadir, Izin, Sakit, atau Alpa.")
        clean_reason = " ".join((reason or "").split())
        if len(clean_reason) < 3 or len(clean_reason) > 250:
            raise LabValidationError("Alasan koreksi manual guru wajib diisi (3–250 karakter).")
        clean_actor = " ".join((actor_label or "Guru Pengampu (Simulasi)").split())[:100]
        now = utc_now_iso()

        with self._lock, self._connect() as conn:
            srow = conn.execute(
                "SELECT * FROM lab_kbm_sessions WHERE session_id = ?",
                (clean_sid,),
            ).fetchone()
            if srow is None:
                raise LabNotFoundError(f"Sesi KBM '{clean_sid}' tidak ditemukan.")
            st = str(srow["status"]).upper()
            if st in ("FINALIZED", "CANCELLED"):
                raise LabConflictError(
                    f"Sesi '{clean_sid}' berstatus {st} dan terkunci; koreksi manual ditolak."
                )
            if st == "SCHEDULED":
                raise LabConflictError(
                    f"Sesi '{clean_sid}' belum dimulai (SCHEDULED); mulai sesi terlebih dahulu."
                )

            enrolled = conn.execute(
                """
                SELECT 1 FROM lab_kbm_session_participants
                WHERE session_id = ? AND participant_id = ?
                """,
                (clean_sid, clean_pid),
            ).fetchone()
            if enrolled is None:
                raise LabNotFoundError(
                    f"Peserta '{clean_pid}' tidak terdaftar pada sesi '{clean_sid}'."
                )

            existing = conn.execute(
                """
                SELECT * FROM lab_attendance_records
                WHERE session_id = ? AND participant_id = ?
                """,
                (clean_sid, clean_pid),
            ).fetchone()
            prev_status = existing["status"] if existing else "Belum Diperiksa"
            prev_ver_status = existing["verification_status"] if existing else "BELUM_TERVERIFIKASI"
            prev_verified_at = existing["verified_at"] if existing else None

            conn.execute(
                """
                INSERT INTO lab_attendance_records (
                    session_id, participant_id, status, verification_status,
                    verification_source, verified_at, teacher_note, manual_corrected,
                    corrected_by, corrected_at, is_simulation, record_label, updated_at
                ) VALUES (?, ?, ?, ?, 'KOREKSI_MANUAL_GURU', ?, ?, 1, ?, ?, 1, 'SIMULASI', ?)
                ON CONFLICT(session_id, participant_id) DO UPDATE SET
                    status = excluded.status,
                    verification_source = 'KOREKSI_MANUAL_GURU',
                    teacher_note = excluded.teacher_note,
                    manual_corrected = 1,
                    corrected_by = excluded.corrected_by,
                    corrected_at = excluded.corrected_at,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_sid,
                    clean_pid,
                    clean_status,
                    prev_ver_status,
                    prev_verified_at,
                    clean_reason,
                    clean_actor,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO lab_attendance_audit_logs (
                    session_id, participant_id, action_type, previous_status, new_status,
                    reason, actor_label, record_label, created_at
                ) VALUES (?, ?, 'MANUAL_CORRECTION', ?, ?, ?, ?, 'SIMULASI', ?)
                """,
                (clean_sid, clean_pid, prev_status, clean_status, clean_reason, clean_actor, now),
            )

        return self.get_kbm_session_detail(clean_sid)

    def finalize_kbm_session(
        self,
        session_id: str,
        actor_label: str = "Guru Pengampu (Simulasi)",
        reason: str = "Finalisasi presensi sesi KBM (SIMULASI)",
    ) -> dict:
        clean_sid = (session_id or "").strip()
        clean_actor = " ".join((actor_label or "Guru Pengampu (Simulasi)").split())[:100]
        clean_reason = " ".join((reason or "Finalisasi presensi sesi KBM (SIMULASI)").split())[:250]
        now = utc_now_iso()

        with self._lock, self._connect() as conn:
            srow = conn.execute(
                "SELECT * FROM lab_kbm_sessions WHERE session_id = ?",
                (clean_sid,),
            ).fetchone()
            if srow is None:
                raise LabNotFoundError(f"Sesi KBM '{clean_sid}' tidak ditemukan.")
            st = str(srow["status"]).upper()
            if st in ("FINALIZED", "CANCELLED"):
                raise LabConflictError(f"Sesi '{clean_sid}' sudah berstatus {st} dan terkunci.")
            if st != "REVIEW":
                raise LabConflictError(
                    f"Sesi harus berada pada status REVIEW sebelum finalisasi (status saat ini: {st})."
                )

            summary = self._row_to_session_summary(conn, srow)
            stats = summary["stats"]
            if stats["enrolled_count"] == 0:
                raise LabConflictError("Tidak dapat memfinalisasi sesi tanpa peserta terdaftar.")
            if stats["unreviewed_count"] > 0:
                missing_ids = [
                    u["participant_id"] for u in summary["unverified_notification"]["participants"]
                ]
                raise LabConflictError(
                    f"Masih terdapat {stats['unreviewed_count']} peserta berstatus 'Belum Diperiksa' ({', '.join(missing_ids)}). Lakukan pemeriksaan/koreksi guru terlebih dahulu."
                )

            conn.execute(
                """
                UPDATE lab_kbm_sessions
                SET status = 'FINALIZED',
                    ended_at = COALESCE(ended_at, ?),
                    finalized_at = ?,
                    finalized_by = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (now, now, clean_actor, now, clean_sid),
            )
            conn.execute(
                """
                INSERT INTO lab_attendance_audit_logs (
                    session_id, participant_id, action_type, previous_status, new_status,
                    reason, actor_label, record_label, created_at
                ) VALUES (?, '_SESSION_', 'SESSION_FINALIZED', 'REVIEW', 'FINALIZED', ?, ?, 'SIMULASI', ?)
                """,
                (clean_sid, clean_reason, clean_actor, now),
            )
        return self.get_kbm_session_detail(clean_sid)

    def create_demo_simulation_dataset(
        self,
        *,
        create_scenario_session: bool = True,
        actor_label: str = "Operator Lab (Simulasi)",
    ) -> dict:
        now = utc_now_iso()
        demo_class = "SIMULASI-KBM-A"
        dummy_ids = [f"SIM-{i:03d}" for i in range(1, 16)]
        created_count = 0
        reused_count = 0

        with self._lock, self._connect() as conn:
            init_json = json.dumps(_default_quality_summary())
            for idx, pid in enumerate(dummy_ids, start=1):
                existing = conn.execute(
                    "SELECT participant_id FROM lab_participants WHERE LOWER(participant_id) = LOWER(?)",
                    (pid,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO lab_participants (
                            participant_id, full_name, test_class, is_active,
                            pose_front_ok, pose_right_ok, pose_left_ok, pose_up_ok, pose_down_ok,
                            last_quality_summary_json, is_simulation, record_label, created_at, updated_at
                        ) VALUES (?, ?, ?, 1, 0, 0, 0, 0, 0, ?, 1, 'SIMULASI', ?, ?)
                        """,
                        (pid, f"Peserta Simulasi {idx:02d}", demo_class, init_json, now, now),
                    )
                    created_count += 1
                else:
                    reused_count += 1

        session_detail = None
        if create_scenario_session:
            session_id = f"SIM-SESI-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
            # Ensure uniqueness even on fast repeated calls in tests
            with self._lock, self._connect() as conn:
                if conn.execute(
                    "SELECT 1 FROM lab_kbm_sessions WHERE session_id = ?", (session_id,)
                ).fetchone():
                    session_id = f"{session_id}-{int(datetime.now(timezone.utc).microsecond / 1000):03d}"

            self.create_kbm_session(
                session_id=session_id,
                subject_name="Simulasi Presensi KBM (15 Peserta)",
                teacher_name="Ustadz/Guru Simulasi",
                test_class=demo_class,
                session_date=datetime.now().strftime("%Y-%m-%d"),
                start_time="08:00",
                end_time="08:05",
                schedule_type="demo",
                schedule_label="Mode Demonstrasi UAS · Skenario 15/13/2 (SIMULASI)",
                participant_ids=dummy_ids,
            )
            self.transition_kbm_session_status(
                session_id,
                "ACTIVE",
                reason="Aktivasi sesi skenario demonstrasi 15 peserta (13 terverifikasi, 2 belum)",
                actor_label=actor_label,
            )
            for idx, pid in enumerate(dummy_ids[:13], start=1):
                self.verify_session_participant(
                    session_id,
                    pid,
                    source="QR" if idx % 2 == 0 else "ID",
                    actor_label="Sistem Verifikasi Demo 13/15 (SIMULASI)",
                )
            session_detail = self.get_kbm_session_detail(session_id)

        return {
            "label": "SIMULASI",
            "demo_class": demo_class,
            "created_participants": created_count,
            "reused_participants": reused_count,
            "total_demo_participants": len(dummy_ids),
            "counts": self.get_counts(),
            "scenario_session": session_detail,
        }

    # --- LOCAL L2-NORMALIZED EMBEDDING STORE (lab_participant_embeddings) ---

    def save_participant_embedding(
        self,
        participant_id: str,
        embedding_list: list[float],
        sample_count: int = 1,
        model_name: str = "w600k_mbf.onnx",
    ) -> dict:
        import math

        clean_id = (participant_id or "").strip()
        if not isinstance(embedding_list, (list, tuple)) or len(embedding_list) != 512:
            raise ValueError("Embedding wajib berupa vektor 512 dimensi float.")
        floats = [float(x) for x in embedding_list]
        if not all(math.isfinite(x) for x in floats):
            raise ValueError("Embedding mengandung nilai non-finite.")
        norm_sq = sum(x * x for x in floats)
        norm = math.sqrt(norm_sq)
        if norm <= 1e-8:
            raise ValueError("Norma vektor embedding mendekati nol.")
        normalized = [x / norm for x in floats]
        norm_after = math.sqrt(sum(x * x for x in normalized))
        samples = max(1, int(sample_count))
        m_name = (model_name or "w600k_mbf.onnx").strip()[:80]
        now = utc_now_iso()

        with self._lock, self._connect() as conn:
            prow = conn.execute(
                "SELECT participant_id FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
            if prow is None:
                raise ParticipantNotFoundError(f"Peserta '{clean_id}' tidak ditemukan.")
            conn.execute(
                """
                INSERT INTO lab_participant_embeddings (
                    participant_id, embedding_json, sample_count, model_name, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(participant_id) DO UPDATE SET
                    embedding_json = excluded.embedding_json,
                    sample_count = excluded.sample_count,
                    model_name = excluded.model_name,
                    updated_at = excluded.updated_at
                """,
                (clean_id, json.dumps(normalized), samples, m_name, now),
            )

        return {
            "participant_id": clean_id,
            "sample_count": samples,
            "model_name": m_name,
            "norm": round(norm_after, 6),
            "enrolled": True,
            "updated_at": now,
        }

    def get_all_participant_embeddings(self) -> dict[str, list[float]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT participant_id, embedding_json FROM lab_participant_embeddings ORDER BY participant_id ASC"
            ).fetchall()
        out: dict[str, list[float]] = {}
        for r in rows:
            try:
                vec = json.loads(r["embedding_json"])
                if isinstance(vec, list) and len(vec) == 512:
                    out[r["participant_id"]] = [float(v) for v in vec]
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        return out

    def has_participant_embedding(self, participant_id: str) -> bool:
        clean_id = (participant_id or "").strip()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM lab_participant_embeddings WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
        return row is not None

    def get_participant_embedding_info(
        self, participant_id: str, *, include_vector: bool = False
    ) -> dict:
        clean_id = (participant_id or "").strip()
        with self._lock, self._connect() as conn:
            prow = conn.execute(
                "SELECT participant_id FROM lab_participants WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
            if prow is None:
                raise ParticipantNotFoundError(f"Peserta '{clean_id}' tidak ditemukan.")
            erow = conn.execute(
                "SELECT * FROM lab_participant_embeddings WHERE participant_id = ?",
                (clean_id,),
            ).fetchone()
        if erow is None:
            info = {
                "participant_id": clean_id,
                "enrolled": False,
                "sample_count": 0,
                "model_name": None,
                "updated_at": None,
            }
            if include_vector:
                info["embedding"] = None
            return info
        info = {
            "participant_id": clean_id,
            "enrolled": True,
            "sample_count": int(erow["sample_count"]),
            "model_name": erow["model_name"],
            "updated_at": erow["updated_at"],
        }
        if include_vector:
            info["embedding"] = json.loads(erow["embedding_json"])
        return info

    # --- D067: DUAL-MODE EVENT HISTORY (lab_mode_events) ---

    def record_mode_event(
        self,
        from_mode: str,
        to_mode: str,
        source: str = "ui",
        note: str = "",
    ) -> dict:
        clean_from = (from_mode or "unknown").strip()[:40]
        clean_to = (to_mode or "unknown").strip()[:40]
        clean_src = (source or "ui").strip()[:40]
        clean_note = " ".join((note or "").split())[:250]
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO lab_mode_events (from_mode, to_mode, source, note, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_from, clean_to, clean_src, clean_note, now),
            )
            event_id = int(cur.lastrowid)
        return {
            "event_id": event_id,
            "from_mode": clean_from,
            "to_mode": clean_to,
            "source": clean_src,
            "note": clean_note,
            "created_at": now,
        }

    def list_mode_events(self, limit: int = 50) -> list[dict]:
        lim = max(1, min(200, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT event_id, from_mode, to_mode, source, note, created_at
                FROM lab_mode_events
                ORDER BY event_id DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
        return [
            {
                "event_id": int(r["event_id"]),
                "from_mode": r["from_mode"],
                "to_mode": r["to_mode"],
                "source": r["source"],
                "note": r["note"] or "",
                "created_at": r["created_at"],
            }
            for r in rows
        ]
