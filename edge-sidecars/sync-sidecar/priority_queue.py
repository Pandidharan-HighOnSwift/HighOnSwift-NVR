"""Durable, bounded outbox of edge events waiting to be sent to the cloud."""

import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

Priority = Literal["CRITICAL", "NORMAL"]

UTC_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    priority TEXT NOT NULL CHECK (priority IN ('CRITICAL', 'NORMAL')),
    created_at_utc TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    crop_bytes BLOB,
    retry_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS events_by_priority ON events (priority, created_at_utc);
"""

# 'CRITICAL' sorts before 'NORMAL', so ascending priority sends critical events
# first and descending priority evicts normal ones first. Fixed width UTC
# timestamps sort by time, and rowid breaks ties in insertion order.
SEND_ORDER = "priority ASC, created_at_utc ASC, rowid ASC"
EVICTION_ORDER = "priority DESC, created_at_utc ASC, rowid ASC"

ITEM_BYTES = "length(CAST(payload_json AS BLOB)) + COALESCE(length(crop_bytes), 0)"


@dataclass(frozen=True)
class QueuedEvent:
    id: str
    priority: Priority
    created_at_utc: str
    payload_json: str
    crop_bytes: bytes | None
    retry_count: int


def utc_now() -> str:
    """The current time as ISO-8601 UTC, such as 2026-12-07T05:34:26.123Z."""
    now = datetime.now(UTC).isoformat(timespec="milliseconds")
    return now.removesuffix("+00:00") + "Z"


class SQLitePriorityQueue:
    """Events kept on disk until the cloud acknowledges them.

    When the queue is over max_items or max_bytes (payload plus crop), the
    oldest NORMAL events are dropped first. CRITICAL events are only dropped,
    oldest first, once no NORMAL events are left.
    """

    def __init__(
        self,
        path: str | Path,
        max_items: int | None = None,
        max_bytes: int | None = None,
    ) -> None:
        for name, limit in (("max_items", max_items), ("max_bytes", max_bytes)):
            if limit is not None and limit < 1:
                raise ValueError(f"{name} must be at least 1, got {limit}")

        self.max_items = max_items
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        # transactions are opened explicitly, see _transaction
        self._conn = sqlite3.connect(
            path, isolation_level=None, check_same_thread=False
        )

        mode = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        if mode != "wal":
            self._conn.close()
            raise ValueError(f"{path} cannot use WAL mode (got {mode})")

        # an acknowledged write must survive a power cut, not only a crash
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.executescript(SCHEMA)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def enqueue(
        self,
        event_id: str,
        priority: Priority,
        payload_json: str,
        crop_bytes: bytes | None = None,
        created_at_utc: str | None = None,
    ) -> list[str]:
        """Add an event, or replace the queued copy of the same event.

        A replaced event keeps its place in the queue and its retry count.

        Returns:
            Ids of the events dropped to make room, oldest first. This can
            include event_id itself when it is the only NORMAL event.
        """
        if priority not in get_args(Priority):
            raise ValueError(f"Unknown priority {priority!r}")

        created_at_utc = created_at_utc or utc_now()
        if not UTC_TIMESTAMP.match(created_at_utc):
            raise ValueError(
                f"created_at_utc must look like 2026-12-07T05:34:26.123Z, got {created_at_utc!r}"
            )

        size = len(payload_json.encode()) + len(crop_bytes or b"")
        if self.max_bytes is not None and size > self.max_bytes:
            raise ValueError(
                f"Event {event_id} is {size} bytes, more than max_bytes {self.max_bytes}"
            )

        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO events (id, priority, created_at_utc, payload_json, crop_bytes)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    priority = excluded.priority,
                    payload_json = excluded.payload_json,
                    crop_bytes = excluded.crop_bytes
                """,
                (event_id, priority, created_at_utc, payload_json, crop_bytes),
            )
            return self._evict(conn)

    def _evict(self, conn: sqlite3.Connection) -> list[str]:
        evicted = []

        while True:
            count, total_bytes = conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM({ITEM_BYTES}), 0) FROM events"
            ).fetchone()

            if (self.max_items is None or count <= self.max_items) and (
                self.max_bytes is None or total_bytes <= self.max_bytes
            ):
                return evicted

            (victim,) = conn.execute(
                f"SELECT id FROM events ORDER BY {EVICTION_ORDER} LIMIT 1"
            ).fetchone()
            conn.execute("DELETE FROM events WHERE id = ?", (victim,))
            evicted.append(victim)

    def peek_batch(self, limit: int = 10) -> list[QueuedEvent]:
        """The next events to send, CRITICAL first, then oldest first.

        Events stay queued until they are acknowledged.
        """
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, priority, created_at_utc, payload_json, crop_bytes, retry_count
                FROM events ORDER BY {SEND_ORDER} LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [QueuedEvent(*row) for row in rows]

    def ack(self, ids: Iterable[str]) -> int:
        """Remove events the cloud has accepted. Returns how many were removed."""
        ids = list(ids)
        if not ids:
            return 0

        with self._transaction() as conn:
            placeholders = ", ".join("?" * len(ids))
            return conn.execute(
                f"DELETE FROM events WHERE id IN ({placeholders})", ids
            ).rowcount

    def mark_retry(self, event_id: str) -> int | None:
        """Count a failed send. Returns the new retry count, or None if not queued."""
        with self._transaction() as conn:
            conn.execute(
                "UPDATE events SET retry_count = retry_count + 1 WHERE id = ?",
                (event_id,),
            )
            row = conn.execute(
                "SELECT retry_count FROM events WHERE id = ?", (event_id,)
            ).fetchone()

        return None if row is None else row[0]

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "SQLitePriorityQueue":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
