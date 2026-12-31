"""SQLite (WAL) store for structured event logs."""

import json
import sqlite3
import threading
from collections.abc import Collection, Sequence
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np

# below this cosine a SigLIP text-to-image match is noise: in trials, right
# answers scored 0.08 to 0.15 and unrelated ones about 0.01
DEFAULT_MIN_SCORE = 0.05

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
    metadata_json TEXT NOT NULL DEFAULT '{}',
    -- the names of the zones the object was in, as a JSON list
    zones TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_event_logs_category ON event_logs (category);
CREATE INDEX IF NOT EXISTS idx_event_logs_camera ON event_logs (camera);
CREATE INDEX IF NOT EXISTS idx_event_logs_started ON event_logs (started_at_utc);

CREATE TABLE IF NOT EXISTS person_identities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT UNIQUE,
    created_at_utc TEXT NOT NULL,
    last_seen_at_utc TEXT NOT NULL,
    last_camera TEXT NOT NULL,
    -- the enrolled name, when their face matched an enrolled person
    display_name TEXT
);
CREATE TABLE IF NOT EXISTS person_sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL,
    camera TEXT NOT NULL,
    event_id TEXT NOT NULL UNIQUE,
    seen_at_utc TEXT NOT NULL,
    -- the body embedding, empty when only a face was seen
    embedding_blob BLOB NOT NULL,
    snapshot_url TEXT,
    -- when they were last in view, NULL while they still are
    ended_at_utc TEXT,
    -- the face embedding (128 float32) and its quality, when a face was seen
    face_embedding_blob BLOB,
    face_score REAL,
    -- what linked it to the person: "face", "reid" or "new"
    matched_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_person_sightings_person ON person_sightings (person_id);
CREATE INDEX IF NOT EXISTS idx_person_sightings_seen ON person_sightings (seen_at_utc);

CREATE TABLE IF NOT EXISTS plate_sightings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    plate TEXT NOT NULL,
    camera TEXT NOT NULL,
    vehicle_label TEXT NOT NULL,
    seen_at_utc TEXT NOT NULL,
    confidence REAL,
    raw_text TEXT,
    snapshot_url TEXT
);
CREATE INDEX IF NOT EXISTS idx_plate_sightings_plate ON plate_sightings (plate);
CREATE INDEX IF NOT EXISTS idx_plate_sightings_seen ON plate_sightings (seen_at_utc);

-- one semantic (SigLIP) vector of each tracked object's crop, for text search
CREATE TABLE IF NOT EXISTS sighting_embeddings (
    event_id TEXT PRIMARY KEY,
    person_id TEXT,
    camera TEXT NOT NULL,
    label TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    -- little-endian float32, unit length
    embedding_blob BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sighting_embeddings_camera
    ON sighting_embeddings (camera);
"""

PLATE_COLUMNS = (
    "id",
    "event_id",
    "plate",
    "camera",
    "vehicle_label",
    "seen_at_utc",
    "confidence",
    "raw_text",
    "snapshot_url",
)

SIGHTING_COLUMNS = (
    "id",
    "person_id",
    "camera",
    "event_id",
    "seen_at_utc",
    "snapshot_url",
    "ended_at_utc",
)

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
    "zones",
)

UPDATABLE_COLUMNS = frozenset(
    {"category", "message", "ended_at_utc", "metadata_json", "zones"}
)

# columns added after the first release: (table, column, definition). A database
# from an earlier version gets each one it lacks, keeping all of its rows
ADDED_COLUMNS = (
    ("person_sightings", "face_embedding_blob", "BLOB"),
    ("person_sightings", "face_score", "REAL"),
    ("person_sightings", "matched_by", "TEXT"),
    ("person_identities", "display_name", "TEXT"),
    ("event_logs", "zones", "TEXT NOT NULL DEFAULT '[]'"),
)

LogRow = dict[str, Any]


def display_time(utc_timestamp: str, tz: tzinfo | None = None) -> str:
    """An ISO-8601 UTC timestamp as "14:32:10 on 17 Dec 2026" in tz."""
    moment = datetime.fromisoformat(utc_timestamp.replace("Z", "+00:00"))
    return moment.astimezone(tz).strftime("%H:%M:%S on %d %b %Y")


def log_row(row: sqlite3.Row) -> LogRow:
    """A stored log entry, with its zones as a list."""
    entry = dict(row)
    entry["zones"] = json.loads(entry["zones"])
    return entry


def media_urls(event_id: str) -> dict[str, str]:
    """Where Frigate serves an event's snapshot and clip."""
    base = f"/api/events/{quote(event_id, safe='')}"
    return {"snapshot_url": f"{base}/snapshot.jpg", "clip_url": f"{base}/clip.mp4"}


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
        self._migrate()

    def _migrate(self) -> None:
        """Add the columns that a database from an earlier version does not have."""
        columns = self._db.execute("PRAGMA table_info(person_sightings)").fetchall()
        if all(column["name"] != "ended_at_utc" for column in columns):
            with self._db:
                self._db.execute(
                    "ALTER TABLE person_sightings ADD COLUMN ended_at_utc TEXT"
                )
                self._db.execute(
                    "UPDATE person_sightings SET ended_at_utc = seen_at_utc"
                )
        for table, column, definition in ADDED_COLUMNS:
            existing = self._db.execute(f"PRAGMA table_info({table})").fetchall()
            if all(row["name"] != column for row in existing):
                with self._db:
                    self._db.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
                    )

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
        zones: Sequence[str] = (),
    ) -> LogRow | None:
        """Store a log entry. Returns it, or None if the event was already logged."""
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO event_logs (event_id, category, camera, "
                "label, message, started_at_utc, ended_at_utc, snapshot_url, "
                "metadata_json, zones) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    json.dumps(list(zones)),
                ),
            )
            if cursor.rowcount == 0:
                return None
            row = self._db.execute(
                f"SELECT {', '.join(COLUMNS)} FROM event_logs WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return log_row(row)

    def update(self, event_id: str, **changes: Any) -> LogRow | None:
        """Change a stored entry. Returns it, or None if the event is not logged."""
        if not changes or not UPDATABLE_COLUMNS.issuperset(changes):
            raise ValueError(f"cannot update {sorted(changes)}")
        if "zones" in changes:
            changes["zones"] = json.dumps(list(changes["zones"]))
        assignments = ", ".join(f"{column} = ?" for column in changes)
        with self._lock, self._db:
            self._db.execute(
                f"UPDATE event_logs SET {assignments} WHERE event_id = ?",
                (*changes.values(), event_id),
            )
            row = self._db.execute(
                f"SELECT {', '.join(COLUMNS)} FROM event_logs WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return log_row(row) if row else None

    def zones_for(self, event_ids: Collection[str]) -> dict[str, list[str]]:
        """The zones of each event, over all the entries it has."""
        found: dict[str, list[str]] = {}
        with self._lock:
            for event_id in set(event_ids):
                # the event's own entry, and those named "<event>:..."
                rows = self._db.execute(
                    "SELECT zones FROM event_logs WHERE event_id = ? "
                    "OR (event_id >= ? AND event_id < ?) ORDER BY id",
                    (event_id, f"{event_id}:", f"{event_id};"),
                ).fetchall()
                names = [name for row in rows for name in json.loads(row["zones"])]
                found[event_id] = list(dict.fromkeys(names))
        return found

    def query(
        self,
        *,
        category: str | None = None,
        camera: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[LogRow]:
        """Entries newest first, optionally filtered by category and camera.

        "person" includes cross_camera entries, as those are people too.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if category == "person":
            clauses.append("category IN ('person', 'cross_camera')")
        elif category is not None:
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
        return [log_row(row) for row in rows]

    # number plates

    def add_plate_sighting(
        self,
        *,
        event_id: str,
        plate: str,
        camera: str,
        vehicle_label: str,
        seen_at_utc: str,
        confidence: float | None = None,
        raw_text: str | None = None,
        snapshot_url: str | None = None,
    ) -> LogRow | None:
        """Store a plate sighting. Returns it, or None if the event was stored."""
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO plate_sightings (event_id, plate, camera, "
                "vehicle_label, seen_at_utc, confidence, raw_text, snapshot_url) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_id,
                    plate,
                    camera,
                    vehicle_label,
                    seen_at_utc,
                    confidence,
                    raw_text,
                    snapshot_url,
                ),
            )
            if cursor.rowcount == 0:
                return None
            row = self._db.execute(
                f"SELECT {', '.join(PLATE_COLUMNS)} FROM plate_sightings WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return dict(row)

    def query_plates(
        self,
        *,
        plate: str | None = None,
        camera: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[LogRow]:
        """Plate sightings newest first.

        plate matches part of a plate, ignoring case, spaces and punctuation:
        "tn09" and "ab 1234" both find "TN 09 AB 1234".
        """
        clauses: list[str] = []
        params: list[Any] = []
        wanted = "".join(ch for ch in (plate or "").upper() if ch.isalnum())
        if wanted:
            clauses.append("REPLACE(plate, ' ', '') LIKE ?")
            params.append(f"%{wanted}%")
        if camera is not None:
            clauses.append("camera = ?")
            params.append(camera)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(PLATE_COLUMNS)} FROM plate_sightings {where} "
                "ORDER BY seen_at_utc DESC, id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]

    # re-identification

    def create_person(self, seen_at_utc: str, camera: str) -> str:
        """Create a global person identity, such as "P-001", seen now at a camera."""
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT INTO person_identities (created_at_utc, last_seen_at_utc, "
                "last_camera) VALUES (?, ?, ?)",
                (seen_at_utc, seen_at_utc, camera),
            )
            person_id = f"P-{cursor.lastrowid:03d}"
            self._db.execute(
                "UPDATE person_identities SET person_id = ? WHERE id = ?",
                (person_id, cursor.lastrowid),
            )
        return person_id

    def get_person(self, person_id: str) -> LogRow | None:
        with self._lock:
            row = self._db.execute(
                "SELECT person_id, created_at_utc, last_seen_at_utc, last_camera, "
                "display_name FROM person_identities WHERE person_id = ?",
                (person_id,),
            ).fetchone()
        return dict(row) if row else None

    def set_display_name(self, person_id: str, display_name: str) -> None:
        """Name a person, such as the enrolled person their face matched."""
        with self._lock, self._db:
            self._db.execute(
                "UPDATE person_identities SET display_name = ? WHERE person_id = ?",
                (display_name, person_id),
            )

    def has_sighting(self, event_id: str) -> bool:
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM person_sightings WHERE event_id = ?", (event_id,)
            ).fetchone()
        return row is not None

    def add_sighting(
        self,
        *,
        person_id: str,
        camera: str,
        event_id: str,
        seen_at_utc: str,
        embedding_blob: bytes,
        snapshot_url: str | None = None,
        ended_at_utc: str | None = None,
        face_embedding_blob: bytes | None = None,
        face_score: float | None = None,
        matched_by: str | None = None,
    ) -> bool:
        """Store a sighting of a person. False if the event was already stored.

        embedding_blob is the body embedding, empty when only a face was seen.
        """
        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT OR IGNORE INTO person_sightings (person_id, camera, "
                "event_id, seen_at_utc, embedding_blob, snapshot_url, ended_at_utc, "
                "face_embedding_blob, face_score, matched_by) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    person_id,
                    camera,
                    event_id,
                    seen_at_utc,
                    embedding_blob,
                    snapshot_url,
                    ended_at_utc,
                    face_embedding_blob,
                    face_score,
                    matched_by,
                ),
            )
            if cursor.rowcount == 0:
                return False
            # the latest sighting decides where the person is now
            self._db.execute(
                "UPDATE person_identities SET last_seen_at_utc = ?, "
                "last_camera = ? WHERE person_id = ? AND last_seen_at_utc <= ?",
                (seen_at_utc, camera, person_id, seen_at_utc),
            )
            # the crop is often embedded before the person is known
            self._db.execute(
                "UPDATE sighting_embeddings SET person_id = ? WHERE event_id = ?",
                (person_id, event_id),
            )
        return True

    def end_sighting(self, event_id: str, ended_at_utc: str) -> None:
        """Record when the person of a sighting was last in view."""
        with self._lock, self._db:
            self._db.execute(
                "UPDATE person_sightings SET ended_at_utc = ? WHERE event_id = ?",
                (ended_at_utc, event_id),
            )

    def recent_sightings(self, since_utc: str) -> list[LogRow]:
        """Sightings at or after a time, with their embeddings and face_score."""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(SIGHTING_COLUMNS)}, embedding_blob, "
                "face_embedding_blob, face_score "
                "FROM person_sightings WHERE seen_at_utc >= ? "
                "ORDER BY seen_at_utc, id",
                (since_utc,),
            ).fetchall()
        return [dict(row) for row in rows]

    def person_sightings(self, person_id: str) -> list[LogRow]:
        """All sightings of a person, oldest first, without embeddings."""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(SIGHTING_COLUMNS)} FROM person_sightings "
                "WHERE person_id = ? ORDER BY seen_at_utc, id",
                (person_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_person_sightings(
        self, person_id: str, tz: tzinfo | None = None
    ) -> list[LogRow]:
        """All sightings of a person, newest first, without embeddings.

        Each has display_time, the moment in tz (the local zone when None),
        such as "14:32:10 on 17 Dec 2026", and matched_by ("face", "reid" or
        "new", None for a sighting stored before it was recorded). display_name
        is the person's enrolled name, None if they have none.
        """
        columns = ", ".join(f"s.{column}" for column in SIGHTING_COLUMNS)
        with self._lock:
            rows = self._db.execute(
                f"SELECT {columns}, s.matched_by, i.display_name "
                "FROM person_sightings s "
                "LEFT JOIN person_identities i ON i.person_id = s.person_id "
                "WHERE s.person_id = ? ORDER BY s.seen_at_utc DESC, s.id DESC",
                (person_id,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "person_id": row["person_id"],
                "camera": row["camera"],
                "event_id": row["event_id"],
                "seen_at_utc": row["seen_at_utc"],
                "display_time": display_time(row["seen_at_utc"], tz),
                "snapshot_url": row["snapshot_url"],
                "matched_by": row["matched_by"],
                "display_name": row["display_name"],
            }
            for row in rows
        ]

    def get_person_timeline(self, person_id: str) -> list[LogRow]:
        """All sightings of a person in the order they happened, oldest first.

        match_source says whether the face or the body (Re-ID) identified them.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT event_id, camera, seen_at_utc, matched_by, "
                "length(embedding_blob) AS body_bytes FROM person_sightings "
                "WHERE person_id = ? ORDER BY seen_at_utc, id",
                (person_id,),
            ).fetchall()
        timeline = []
        for row in rows:
            # a first sighting matched nothing: name what it was recorded from
            by_face = row["matched_by"] == "face" or (
                row["matched_by"] != "reid" and not row["body_bytes"]
            )
            timeline.append(
                {
                    "event_id": row["event_id"],
                    "camera": row["camera"],
                    "timestamp_utc": row["seen_at_utc"],
                    "label": "person",
                    "match_source": "Face" if by_face else "Re-ID",
                    **media_urls(row["event_id"]),
                }
            )
        return timeline

    # semantic search

    def save_embedding(
        self,
        *,
        event_id: str,
        camera: str,
        label: str,
        timestamp_utc: str,
        model: str,
        embedding: Any,
        person_id: str | None = None,
    ) -> None:
        """Store an event's semantic vector, replacing any it already has.

        Without person_id it is taken from the event's person sighting, if any.
        """
        vector = np.asarray(embedding, dtype="<f4").reshape(-1)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("the embedding cannot be normalized")
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO sighting_embeddings (event_id, person_id, camera, label, "
                "timestamp_utc, model, dim, embedding_blob) "
                "VALUES (?, COALESCE(?, (SELECT person_id FROM person_sightings "
                "WHERE event_id = ?)), ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (event_id) DO UPDATE SET "
                "person_id = COALESCE(excluded.person_id, person_id), "
                "camera = excluded.camera, label = excluded.label, "
                "timestamp_utc = excluded.timestamp_utc, model = excluded.model, "
                "dim = excluded.dim, embedding_blob = excluded.embedding_blob",
                (
                    event_id,
                    person_id,
                    event_id,
                    camera,
                    label,
                    timestamp_utc,
                    model,
                    vector.size,
                    (vector / norm).astype("<f4").tobytes(),
                ),
            )

    def has_embedding(self, event_id: str) -> bool:
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM sighting_embeddings WHERE event_id = ?", (event_id,)
            ).fetchone()
        return row is not None

    def search_embeddings(
        self,
        query_vec: Any,
        limit: int = 20,
        min_score: float = DEFAULT_MIN_SCORE,
        camera: str | None = None,
        label: str | None = None,
        model: str | None = None,
        event_ids: Collection[str] | None = None,
    ) -> list[LogRow]:
        """The sightings closest to a vector, best match first.

        score is the cosine similarity. Give model to compare only with vectors
        that model made, and event_ids to search only among those events.
        """
        query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query))
        if not np.isfinite(norm) or norm == 0.0 or limit < 1:
            return []
        clauses = ["dim = ?"]
        params: list[Any] = [query.size]
        for column, value in (("camera", camera), ("label", label), ("model", model)):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        columns = ("event_id", "person_id", "camera", "label", "timestamp_utc")
        with self._lock:
            rows = self._db.execute(
                f"SELECT {', '.join(columns)}, embedding_blob "
                f"FROM sighting_embeddings WHERE {' AND '.join(clauses)} "
                "ORDER BY timestamp_utc DESC, event_id",
                params,
            ).fetchall()
        if event_ids is not None:
            # matched here, not in SQL, which limits how many values it takes
            wanted = set(event_ids)
            rows = [row for row in rows if row["event_id"] in wanted]
        if not rows:
            return []
        blobs = b"".join(row["embedding_blob"] for row in rows)
        matrix = np.frombuffer(blobs, dtype="<f4").reshape(len(rows), query.size)
        scores = matrix @ (query / norm)
        kept = np.flatnonzero(scores >= min_score)
        # stable, so equal scores stay newest first
        best = kept[np.argsort(-scores[kept], kind="stable")][:limit]
        return [
            {
                **{column: rows[index][column] for column in columns},
                "score": float(scores[index]),
            }
            for index in best
        ]

    def unindexed_sightings(self) -> list[LogRow]:
        """Logged events without a semantic vector, newest first."""
        with self._lock:
            rows = self._db.execute(
                # entries such as "<event>:plate" belong to the event they name.
                # With MIN, SQLite takes the other columns from the earliest row
                "SELECT event_id, camera, label, MIN(seen) AS timestamp_utc FROM ("
                "SELECT CASE WHEN instr(event_id, ':') > 0 "
                "THEN substr(event_id, 1, instr(event_id, ':') - 1) "
                "ELSE event_id END AS event_id, camera, label, "
                "started_at_utc AS seen FROM event_logs "
                "UNION ALL SELECT event_id, camera, 'person', seen_at_utc "
                "FROM person_sightings "
                "UNION ALL SELECT event_id, camera, vehicle_label, seen_at_utc "
                "FROM plate_sightings) "
                "WHERE event_id NOT IN (SELECT event_id FROM sighting_embeddings) "
                "GROUP BY event_id ORDER BY timestamp_utc DESC, event_id"
            ).fetchall()
        return [dict(row) for row in rows]

    def journeys(
        self, *, limit: int = 50, active_since_utc: str | None = None
    ) -> list[LogRow]:
        """People seen on two or more cameras, most recently active first.

        Each item has person_id, last_seen_at_utc and sightings (oldest first).
        With active_since_utc, only people seen at or after that time.
        """
        having = "COUNT(DISTINCT camera) >= 2"
        params: list[Any] = []
        if active_since_utc is not None:
            having += " AND MAX(seen_at_utc) >= ?"
            params.append(active_since_utc)
        with self._lock:
            people = self._db.execute(
                "SELECT person_id, MAX(seen_at_utc) AS last_seen_at_utc "
                f"FROM person_sightings GROUP BY person_id HAVING {having} "
                "ORDER BY last_seen_at_utc DESC, person_id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
            if not people:
                return []
            marks = ", ".join("?" for _ in people)
            rows = self._db.execute(
                f"SELECT {', '.join(SIGHTING_COLUMNS)} FROM person_sightings "
                f"WHERE person_id IN ({marks}) ORDER BY seen_at_utc, id",
                [person["person_id"] for person in people],
            ).fetchall()
        sightings: dict[str, list[LogRow]] = {}
        for row in rows:
            sightings.setdefault(row["person_id"], []).append(dict(row))
        return [
            {
                "person_id": person["person_id"],
                "last_seen_at_utc": person["last_seen_at_utc"],
                "sightings": sightings[person["person_id"]],
            }
            for person in people
        ]
