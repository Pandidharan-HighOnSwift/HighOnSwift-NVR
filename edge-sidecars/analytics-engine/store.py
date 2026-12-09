"""SQLite (WAL) store for structured event logs."""

import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS event_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL,
    camera TEXT NOT NULL,
    label TEXT NOT NULL,
    message TEXT NOT NULL,
    started_at_utc TEXT NOT NULL,
    ended_at_utc TEXT NOT NULL,
    snapshot_url TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_event_logs_category ON event_logs (category);
CREATE INDEX IF NOT EXISTS idx_event_logs_camera ON event_logs (camera);
CREATE INDEX IF NOT EXISTS idx_event_logs_started ON event_logs (started_at_utc);
"""

COLUMNS = (
    "id",
    "event_id",
    "category",
    "camera",
    "label",
    "message",
    "started_at_utc",
    "ended_at_utc",
    "snapshot_url",
    "metadata_json",
)

LogRow = dict[str, Any]


class LogStore:
    """Event logs in analytics.db. Safe to share between threads."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def journal_mode(self) -> str:
        with self._lock:
            return self._db.execute("PRAGMA journal_mode").fetchone()[0]

    def add(
        self,
        *,
        event_id: str,
        category: str,
        camera: str,
        label: str,
        message: str,
        started_at_utc: str,
        ended_at_utc: str,
        snapshot_url: str | None = None,
        metadata_json: str = "{}",
    ) -> LogRow | None:
        """Store a log entry. Returns it, or None if the event was already logged."""
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO event_logs (event_id, category, camera, "
                "label, message, started_at_utc, ended_at_utc, snapshot_url, "
                "metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_id,
                    category,
                    camera,
                    label,
                    message,
                    started_at_utc,
                    ended_at_utc,
                    snapshot_url,
                    metadata_json,
                ),
            )
            if cursor.rowcount == 0:
                return None
            row = self._db.execute(
                f"SELECT {', '.join(COLUMNS)} FROM event_logs WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return dict(row)

    def query(
        self,
        *,
        category: str | None = None,
        camera: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[LogRow]:
        """Entries newest first, optionally filtered by category and camera."""
        clauses: list[str] = []
        params: list[Any] = []
        if category is not None:
            clauses.append("category = ?")
            params.append(category)
        if camera is not None:
            clauses.append("camera = ?")
            params.append(camera)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(COLUMNS)} FROM event_logs {where} "
                "ORDER BY started_at_utc DESC, id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]
