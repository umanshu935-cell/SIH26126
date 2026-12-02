"""SQLite-backed Job Store for asynchronous video navigation tasks.

Replaces volatile in-memory dictionary storage with atomic, ACID-compliant
SQLite tracking for background video inference jobs. Recovers orphaned jobs on
initialization and provides automated TTL cleanup when backed by persistent
storage. On ephemeral container tiers such as Render Free, SQLite job history
and generated artifacts are reset across container restarts or spin-down.
"""

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import JOBS_DB_PATH


class JobStore:
    """Manages asynchronous processing jobs in a persistent SQLite database."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or JOBS_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initializes database schema and recovers orphaned processing jobs."""
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_percent REAL NOT NULL DEFAULT 0.0,
                    processed_frames INTEGER NOT NULL DEFAULT 0,
                    total_frames INTEGER NOT NULL DEFAULT 0,
                    current_fps REAL NOT NULL DEFAULT 0.0,
                    video_url TEXT,
                    log_url TEXT,
                    error_message TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata_json TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at)")

            # Recovery: Mark any job left in 'processing' state as 'failed' due to server interruption
            now = time.time()
            cursor = conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    error_message = 'Job was interrupted by server restart or unexpected termination.',
                    updated_at = ?
                WHERE status = 'processing'
                """,
                (now,),
            )
            if cursor.rowcount > 0:
                print(f"[JobStore] Recovered {cursor.rowcount} interrupted jobs and marked as failed.")

    def create_job(
        self,
        job_id: str,
        job_type: str = "video_navigation",
        total_frames: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Creates a new persistent job entry."""
        now = time.time()
        meta_str = json.dumps(metadata or {})
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, job_type, status, progress_percent,
                    processed_frames, total_frames, current_fps,
                    created_at, updated_at, metadata_json
                ) VALUES (?, ?, 'pending', 0.0, 0, ?, 0.0, ?, ?, ?)
                """,
                (job_id, job_type, total_frames, now, now, meta_str),
            )
        return self.get_job(job_id) or {}

    def update_progress(
        self,
        job_id: str,
        processed_frames: int,
        total_frames: int,
        current_fps: float,
        status: str = "processing",
    ) -> None:
        """Updates progress coordinates for an active job."""
        now = time.time()
        pct = round((processed_frames / max(1, total_frames)) * 100.0, 1)
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?,
                    progress_percent = ?,
                    processed_frames = ?,
                    total_frames = ?,
                    current_fps = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (status, pct, processed_frames, total_frames, round(current_fps, 1), now, job_id),
            )

    def mark_completed(
        self,
        job_id: str,
        video_url: str,
        log_url: str,
        result_summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Marks a job as completed with its output asset URLs."""
        now = time.time()
        meta_str = json.dumps(result_summary or {})
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'completed',
                    progress_percent = 100.0,
                    video_url = ?,
                    log_url = ?,
                    updated_at = ?,
                    metadata_json = ?
                WHERE job_id = ?
                """,
                (video_url, log_url, now, meta_str, job_id),
            )

    def mark_failed(self, job_id: str, error_message: str) -> None:
        """Marks a job as failed with error details."""
        now = time.time()
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    error_message = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (str(error_message), now, job_id),
            )

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves job state by job_id."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            data = dict(row)
            try:
                data["metadata"] = json.loads(data["metadata_json"]) if data["metadata_json"] else {}
            except Exception:
                data["metadata"] = {}
            data.pop("metadata_json", None)
            return data

    def cleanup_old_jobs(self, max_age_hours: int = 24) -> int:
        """Prunes jobs and expired records older than max_age_hours."""
        cutoff = time.time() - (max_age_hours * 3600)
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM jobs WHERE created_at < ?", (cutoff,))
            deleted = cursor.rowcount
            if deleted > 0:
                print(f"[JobStore] Pruned {deleted} expired jobs older than {max_age_hours} hours.")
            return deleted
