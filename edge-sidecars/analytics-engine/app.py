"""Analytics engine: turns Frigate events into readable logs and live alerts."""

import asyncio
import io
import json
import logging
import os
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import tzinfo
from typing import Any
from urllib.parse import quote

import numpy as np
import paho.mqtt.client as mqtt
from anpr import (
    DEFAULT_DETECTOR_PATH,
    DEFAULT_OCR_MODEL,
    PlateRecognizer,
)
from face_hidden import (
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_MIN_PERSON_HEIGHT_PX,
    HEAD_FRACTION,
    FaceHiddenDetector,
)
from face_hidden import DEFAULT_MODEL_PATH as DEFAULT_FACE_MODEL_PATH
from face_matcher import (
    DEFAULT_ENROLLED_DIR,
    DEFAULT_MATCH_THRESHOLD,
    UNKNOWN,
    EnrolledFaceMatcher,
)
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from formatter import (
    CATEGORY_CROSS_CAMERA,
    CATEGORY_FACE_HIDDEN,
    CATEGORY_FACE_RECOGNIZED,
    CATEGORY_PERSON,
    CATEGORY_VEHICLE_PLATE,
    PERSON_LABEL,
    VEHICLE_LABELS,
    category_for_label,
    format_event_message,
    format_face_hidden_message,
    format_face_recognized_message,
    format_seen_again_message,
    format_vehicle_plate_message,
    get_display_tz,
    to_utc_timestamp,
)
from PIL import Image
from pydantic import BaseModel, Field
from reid import (
    DEFAULT_MODEL_PATH,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_MINUTES,
    FACE_MATCH_THRESHOLD,
    FACE_MATCH_WINDOW_SEC,
    FACE_QUALITY_MIN,
    CrossCameraMatcher,
    MatchResult,
    OSNetEmbedder,
    describe_journey,
    fetch_image,
    make_snapshot_embedder,
    parse_utc_timestamp,
)
from remote_client import (
    DEFAULT_COOLDOWN_SEC,
    LocalFace,
    RemoteInferenceClient,
    TrackGate,
)
from store import DEFAULT_MIN_SCORE, LogRow, LogStore, media_urls

# a Frigate event id in, the JPEG of its tracked object's crop out
GetCrop = Callable[[str], bytes | None]
EmbedPerson = Callable[[LogRow], np.ndarray | None]
# a Frigate event id in, the BGR image of its tracked object out
GetImage = Callable[[str], np.ndarray | None]

# the object cropped out of its best snapshot, at full resolution
OBJECT_CROP_QUERY = "crop=1&bbox=0&timestamp=0&quality=90"
# a person is matched while still in view once they have been there this long,
# so the snapshot shows more than someone half way through a doorway
SEEN_AGAIN_MIN_SECONDS = 2.0
# snapshots tried per event before waiting for it to end
SEEN_AGAIN_MAX_TRIES = 3
# the cosine shown as a 100% search match. SigLIP scores are small
FULL_MATCH_SCORE = 0.15
# crops waiting to be embedded before new ones are left for backfill
MAX_PENDING = 1000
# backfill gives up after this many crops in a row that no worker could embed
BACKFILL_MAX_FAILURES = 3
# the most events a filtered search can be asked to look among
MAX_SEARCH_EVENT_IDS = 100_000
# the log category of an object entering a zone
CATEGORY_ZONE = "zone"


class SemanticSearchWithin(BaseModel):
    q: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=20, ge=1, le=100)
    min_score: float = Field(default=DEFAULT_MIN_SCORE, ge=-1.0, le=1.0)
    event_ids: list[str] = Field(max_length=MAX_SEARCH_EVENT_IDS)


def event_zones(event: dict[str, Any]) -> list[str]:
    """The zones an event has entered or is in now, in the order first seen."""
    names: list[Any] = []
    for key in ("entered_zones", "current_zones"):
        value = event.get(key)
        if isinstance(value, list):
            names.extend(value)
    return list(dict.fromkeys(n for n in names if isinstance(n, str) and n))


def is_zone_label(label: str) -> bool:
    """Whether zone alerts are raised for this object: people, animals, vehicles."""
    return label in VEHICLE_LABELS or category_for_label(label) is not None


def format_zone_message(label: str, zone: str, person_id: str | None = None) -> str:
    """Such as "Person #P-004 entered Restricted Area" or "Vehicle entered Gate"."""
    if label in VEHICLE_LABELS:
        subject = "Vehicle"
    elif label == PERSON_LABEL and person_id:
        subject = f"Person #{person_id}"
    else:
        subject = label.capitalize()
    # named as Frigate names a zone that has no friendly name
    return f"{subject} entered {zone.replace('_', ' ').title()}"


def decode_bgr(data: bytes) -> np.ndarray | None:
    """Encoded image bytes to a BGR array. None if they are not an image."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            rgb = np.asarray(image.convert("RGB"))
    except Exception:
        return None
    return np.ascontiguousarray(rgb[:, :, ::-1])


def make_crop_source(frigate_url: str) -> GetCrop:
    """A GetCrop that downloads an event's object crop from Frigate."""

    def get_crop(event_id: str) -> bytes | None:
        path = f"/api/events/{quote(event_id, safe='')}/snapshot.jpg"
        return fetch_image(f"{frigate_url.rstrip('/')}{path}?{OBJECT_CROP_QUERY}")

    return get_crop


def make_image_source(frigate_url: str) -> GetImage:
    """A GetImage that downloads an event's object crop from Frigate."""
    get_crop = make_crop_source(frigate_url)

    def get_image(event_id: str) -> np.ndarray | None:
        data = get_crop(event_id)
        return decode_bgr(data) if data else None

    return get_image


def make_local_face(detector: FaceHiddenDetector) -> LocalFace:
    """The local YuNet detector, as the remote client's fallback."""

    def detect(crop: np.ndarray) -> list[float]:
        head = crop[: max(1, int(crop.shape[0] * HEAD_FRACTION))]
        # the detector keeps its model to itself, but both live in this service
        return list(detector._detect_faces(head))

    return detect


logger = logging.getLogger("analytics-engine")


def face_quality(face: Any) -> float | None:
    """The quality score the GPU worker gave a face. None if it gave none."""
    for name in ("face_score", "score"):
        value = getattr(face, name, None)
        if value is not None:
            return float(value)
    return None


def match_pct(score: float) -> int:
    """A cosine similarity as 0 to 100 for display. Not a probability."""
    return round(min(max(score / FULL_MATCH_SCORE, 0.0), 1.0) * 100)


class SemanticIndexer:
    """Embeds sightings' crops on its own thread, so MQTT never waits for it."""

    def __init__(
        self, store: LogStore, remote: RemoteInferenceClient, get_crop: GetCrop
    ) -> None:
        self._store = store
        self._remote = remote
        self._get_crop = get_crop
        self._queue: queue.Queue[dict[str, str] | None] = queue.Queue(MAX_PENDING)
        self._pending: set[str] = set()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(
        self, *, event_id: str, camera: str, label: str, timestamp_utc: str
    ) -> None:
        """Queue an event once. Does nothing if it is queued or indexed."""
        sighting = {
            "event_id": event_id,
            "camera": camera,
            "label": label,
            "timestamp_utc": timestamp_utc,
        }
        with self._lock:
            if event_id in self._pending or self._store.has_embedding(event_id):
                return
            try:
                self._queue.put_nowait(sighting)
            except queue.Full:
                logger.warning(
                    "semantic queue is full: %s waits for backfill", event_id
                )
                return
            self._pending.add(event_id)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()

    def index(self, sighting: dict[str, str]) -> str:
        """Embed and store one sighting: "indexed", "no_snapshot" or "no_worker"."""
        crop = self._get_crop(sighting["event_id"])
        if crop is None:
            return "no_snapshot"
        result = self._remote.embed_image(crop)
        if result is None:
            return "no_worker"
        self._store.save_embedding(
            **sighting, model=result.model, embedding=result.vector
        )
        return "indexed"

    def _run(self) -> None:
        while (sighting := self._queue.get()) is not None:
            try:
                self.index(sighting)
            except Exception:
                logger.exception("could not index event %s", sighting["event_id"])
            finally:
                with self._lock:
                    self._pending.discard(sighting["event_id"])
                self._queue.task_done()
        self._queue.task_done()

    def wait(self) -> None:
        """Block until everything queued has been handled."""
        self._queue.join()

    def close(self) -> None:
        if self._thread is None:
            return
        try:
            self._queue.put(None, timeout=1)
        except queue.Full:
            return  # the thread is a daemon, and backfill picks up what is left
        self._thread.join(timeout=5)


def with_zones(store: LogStore, rows: list[LogRow]) -> list[LogRow]:
    """Sighting rows, each with the zones its event was in."""
    zones = store.zones_for([row["event_id"] for row in rows])
    return [{**row, "zones": zones[row["event_id"]]} for row in rows]


class AlertHub:
    """The WebSocket clients that receive new log entries."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._clients.add(websocket)
        # tells the client it is registered and will see every later entry
        await websocket.send_json({"type": "connected"})

    def disconnect(self, websocket: WebSocket) -> None:
        self._clients.discard(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        for websocket in list(self._clients):
            try:
                await websocket.send_json(message)
            except Exception:  # the client went away without closing
                self._clients.discard(websocket)


class AnalyticsService:
    """Turns frigate/events messages into stored, broadcast log entries."""

    def __init__(
        self,
        store: LogStore,
        hub: AlertHub,
        tz: tzinfo | None = None,
        matcher: CrossCameraMatcher | None = None,
        embed_person: EmbedPerson | None = None,
        face_hidden: FaceHiddenDetector | None = None,
        plate_recognizer: PlateRecognizer | None = None,
        get_image: GetImage | None = None,
        remote: RemoteInferenceClient | None = None,
        face_matcher: EnrolledFaceMatcher | None = None,
        gate: TrackGate | None = None,
        indexer: SemanticIndexer | None = None,
    ) -> None:
        # fills the semantic search index, None when it cannot
        self.indexer = indexer
        # running events already sent to the index
        self._indexed_early: set[str] = set()
        self.store = store
        self.hub = hub
        self.tz = tz
        # Re-ID runs only with both: embed_person gives a log entry's embedding
        self.matcher = matcher
        self.embed_person = embed_person
        # face-hidden and ANPR each need get_image for the object's crop
        self.face_hidden = face_hidden
        self.plates = plate_recognizer
        self.get_image = get_image
        # the GPU worker, None when not configured. The gate limits calls to it
        self.remote = remote if remote is not None and remote.enabled else None
        self.face_matcher = face_matcher
        self.gate = gate or TrackGate()
        # for people still in view: the snapshots already tried, and the events
        # already announced as seen again
        self._early_tries: dict[str, set[Any]] = {}
        self._alerted_early: set[str] = set()
        # while an event runs: the person it was linked to, and its face_recognized
        # entry if that was logged before the person was known
        self._event_person: dict[str, str] = {}
        self._unlinked: dict[str, LogRow] = {}
        # the last face reading of each running event, with its snapshot time
        self._faces: dict[str, tuple[Any, Any]] = {}
        # for each running event, the zones already alerted
        self._zones_alerted: dict[str, set[str]] = {}
        # set while the app runs, so MQTT's thread can reach the event loop
        self.loop: asyncio.AbstractEventLoop | None = None

    def _broadcast(self, message: dict[str, Any]) -> None:
        # every alert says which zones it is about, taken from its log entry
        message.setdefault("zones", (message.get("entry") or {}).get("zones", []))
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(self.hub.broadcast(message), self.loop)

    def _reidentify(
        self,
        entry: LogRow,
        event: dict[str, Any],
        *,
        returning_only: bool = False,
        last_seen_at_utc: str | None = None,
        in_view: bool = False,
        final: bool = False,
    ) -> MatchResult | None:
        """Link a person's log entry to a global person id. None if it cannot.

        Matches by the face the GPU worker finds, when there is one, and by the
        tight-crop body embedding. With returning_only, only a person seen before.
        final is for an event that has ended, which gets one last look at the face.
        """
        if self.matcher is None:
            return None
        try:
            embedding = (
                self.embed_person({**entry, "snapshot": event.get("snapshot")})
                if self.embed_person is not None
                else None
            )
            face = self._face_for(event, final=final, reuse_latest=True)
            face_embedding = face.embedding if face is not None else None
            face_score = face_quality(face)
            # a face that is not clear is stored with a body, but is nothing to match
            if embedding is None and not self.matcher.is_clear_face(face_score):
                return None
            if embedding is None and face_embedding is None:
                return None
            match = self.matcher.observe(
                embedding,
                camera=entry["camera"],
                event_id=entry["event_id"],
                seen_at_utc=entry["started_at_utc"],
                snapshot_url=entry["snapshot_url"],
                returning_only=returning_only,
                last_seen_at_utc=last_seen_at_utc,
                in_view=in_view,
                face_embedding=face_embedding,
                face_score=face_score,
            )
            if match is not None:
                self._event_person[entry["event_id"]] = match.person_id
                self._name_person(match.person_id, face_embedding, face_score)
            return match
        except Exception:
            # the person is still logged as an ordinary detection
            logger.exception("Re-ID failed for event %s", entry["event_id"])
            return None

    def _face_for(
        self, event: dict[str, Any], *, final: bool = False, reuse_latest: bool = False
    ) -> Any:
        """The GPU worker's reading of the face in an event's person crop.

        Face recognition and Re-ID share it. Both ask for the same snapshot at
        most once, and the "face" gate limits how often the worker is called at
        all. While the gate says wait, reuse_latest gives the last reading of the
        track, else None. A reading may have no embedding. None without the worker.
        """
        remote = self.remote
        if remote is None or self.get_image is None or not remote.available:
            return None
        if not event.get("has_snapshot"):
            return None
        track_id = event["id"]
        snapshot_time = (event.get("snapshot") or {}).get("frame_time")
        cached = self._faces.get(track_id)
        if cached is not None and snapshot_time is not None:
            if cached[0] == snapshot_time:
                return cached[1]
        if not self.gate.ready("face", track_id, snapshot_time, final=final):
            return cached[1] if cached is not None and reuse_latest else None
        crop = self.get_image(track_id)
        face = remote.infer_face(crop) if crop is not None else None
        if face is None:
            return cached[1] if cached is not None and reuse_latest else None
        if face.remote:
            self.gate.seen("face", track_id, snapshot_time)
        # a reading without a face does not replace one that has it
        if face.embedding is not None or cached is None or cached[1].embedding is None:
            self._faces[track_id] = (snapshot_time, face)
        return face

    def _name_person(
        self, person_id: str, face_embedding: Any, face_score: float | None
    ) -> None:
        """Give a person the name of the enrolled face that this one matches."""
        matcher = self.face_matcher
        if matcher is None or face_embedding is None or self.matcher is None:
            return
        if not self.matcher.is_clear_face(face_score):
            return
        match = matcher.match(face_embedding)
        if match.name != UNKNOWN:
            self.store.set_display_name(person_id, match.name)

    def _as_seen_again(self, entry: LogRow, match: MatchResult) -> dict[str, str]:
        """The fields that turn a person entry into a cross_camera one."""
        previous = match.previous
        assert previous is not None  # a returning person always has one
        person = self.store.get_person(match.person_id)
        metadata = json.loads(entry["metadata_json"])
        metadata.update(
            person_id=match.person_id,
            display_name=person["display_name"] if person else None,
            matched_by=match.matched_by,
            total_sightings=match.total_sightings,
            previous_camera=previous["camera"],
            previous_seen_at_utc=previous["seen_at_utc"],
            previous_snapshot_url=previous["snapshot_url"],
            similarity=round(match.similarity or 0.0, 4),
        )
        return {
            "category": CATEGORY_CROSS_CAMERA,
            "message": format_seen_again_message(
                match.person_id,
                entry["camera"],
                parse_utc_timestamp(entry["started_at_utc"]),
                previous["camera"],
                parse_utc_timestamp(previous["seen_at_utc"]),
                self.tz,
            ),
            "metadata_json": json.dumps(metadata),
        }

    def _announce_seen_again(self, entry: LogRow, match: MatchResult) -> None:
        """Broadcast a cross_camera alert for a known person on a new camera."""
        journey = describe_journey(
            match.person_id, self.store.person_sightings(match.person_id), self.tz
        )
        metadata = json.loads(entry["metadata_json"])
        self._broadcast(
            {
                "type": "cross_camera",
                "person_id": match.person_id,
                "display_name": metadata["display_name"],
                "matched_by": match.matched_by,
                "total_sightings": match.total_sightings,
                "camera": entry["camera"],
                "previous_camera": match.previous_camera,
                "previous_seen_at_utc": metadata["previous_seen_at_utc"],
                "event_id": entry["event_id"],
                "seen_at_utc": entry["started_at_utc"],
                "similarity": metadata["similarity"],
                "summary": journey["summary"],
                "hops": journey["hops"],
                "entry": entry,
            }
        )

    def _check_seen_again(
        self, event: dict[str, Any], camera: str, start: float
    ) -> LogRow | None:
        """Alert while a returning person is still in view, not only once they leave.

        They may be back on the same camera, in a new track, or on another one.
        """
        if self.matcher is None or not event.get("has_snapshot"):
            return None
        event_id = event["id"]
        moment = float(event.get("frame_time") or start)
        if event_id in self._alerted_early or moment - start < SEEN_AGAIN_MIN_SECONDS:
            return None
        tried = self._early_tries.setdefault(event_id, set())
        snapshot_time = (event.get("snapshot") or {}).get("frame_time")
        if snapshot_time in tried or len(tried) >= SEEN_AGAIN_MAX_TRIES:
            return None
        # waiting out the cooldown does not use up one of the tries
        if self.remote is not None and not self.gate.ready("reid", event_id):
            return None
        tried.add(snapshot_time)

        candidate = {
            "event_id": event_id,
            "category": CATEGORY_PERSON,
            "camera": camera,
            "label": PERSON_LABEL,
            "message": "",
            "started_at_utc": to_utc_timestamp(start),
            "ended_at_utc": to_utc_timestamp(moment),
            "snapshot_url": self._snapshot_path(event),
            "metadata_json": json.dumps({"score": event.get("top_score")}),
            "zones": event_zones(event),
        }
        match = self._reidentify(candidate, event, returning_only=True, in_view=True)
        if match is None:
            return None
        entry = self.store.add(**{**candidate, **self._as_seen_again(candidate, match)})
        if entry is not None:
            self._alerted_early.add(event_id)
            self._announce_seen_again(entry, match)
        return entry

    @staticmethod
    def _snapshot_path(event: dict[str, Any]) -> str | None:
        if not event.get("has_snapshot"):
            return None
        return f"/api/events/{event['id']}/snapshot.jpg"

    def _check_face_hidden(
        self, event: dict[str, Any], camera: str, start: float
    ) -> LogRow | None:
        """Look for a hidden face in a person's latest snapshot.

        Logs and broadcasts face_hidden once the detector has confirmed it.
        """
        detector = self.face_hidden
        if detector is None or self.get_image is None:
            return None
        if not event.get("has_snapshot"):
            return None
        track_id = event["id"]
        frame_id = (event.get("snapshot") or {}).get("frame_time")
        try:
            if not detector.should_check(track_id, frame_id):
                return None
            crop = self.get_image(track_id)
            if crop is None or not detector.observe(track_id, crop, frame_id):
                return None
            moment = float(event.get("frame_time") or start)
            entry = self.store.add(
                event_id=f"{track_id}:face_hidden",
                category=CATEGORY_FACE_HIDDEN,
                camera=camera,
                label=PERSON_LABEL,
                message=format_face_hidden_message(camera, moment, self.tz),
                started_at_utc=to_utc_timestamp(moment),
                ended_at_utc=to_utc_timestamp(moment),
                snapshot_url=self._snapshot_path(event),
                metadata_json=json.dumps(
                    {
                        "track_id": track_id,
                        "confirm_frames": detector.confirm_frames,
                        "score": event.get("top_score"),
                    }
                ),
                zones=event_zones(event),
            )
        except Exception:
            logger.exception("face-hidden check failed for event %s", track_id)
            return None
        if entry is not None:
            self._broadcast({"type": "face_hidden", "entry": entry})
        return entry

    def _check_face_recognized(
        self,
        event: dict[str, Any],
        camera: str,
        start: float,
        *,
        final: bool = False,
    ) -> LogRow | None:
        """Name an enrolled person from their face, once per track.

        Needs the GPU worker: the edge never recognizes faces itself.
        """
        matcher = self.face_matcher
        if matcher is None or self.remote is None or self.get_image is None:
            return None
        if not self.remote.available or not event.get("has_snapshot"):
            return None
        track_id = event["id"]
        try:
            # with nobody enrolled there is nothing to send anyone's face for
            if not matcher.profiles():
                return None
            face = self._face_for(event, final=final)
            if face is None or face.embedding is None:
                return None
            match = matcher.match(face.embedding)
            if match.name == UNKNOWN:
                return None
            self.gate.done("face", track_id)
            moment = float(event.get("frame_time") or start)
            metadata: dict[str, Any] = {
                "track_id": track_id,
                "name": match.name,
                "similarity": round(match.similarity, 4),
            }
            # the person's sighting history opens from this entry
            person_id = self._event_person.get(track_id)
            if person_id is not None:
                metadata["person_id"] = person_id
            entry = self.store.add(
                event_id=f"{track_id}:face_recognized",
                category=CATEGORY_FACE_RECOGNIZED,
                camera=camera,
                label=PERSON_LABEL,
                message=format_face_recognized_message(
                    match.name, camera, moment, self.tz
                ),
                started_at_utc=to_utc_timestamp(moment),
                ended_at_utc=to_utc_timestamp(moment),
                snapshot_url=self._snapshot_path(event),
                metadata_json=json.dumps(metadata),
                zones=event_zones(event),
            )
            if entry is not None and person_id is None:
                self._unlinked[track_id] = entry
        except Exception:
            logger.exception("face recognition failed for event %s", track_id)
            return None
        if entry is not None:
            self._broadcast(
                {"type": "face_recognized", "name": match.name, "entry": entry}
            )
        return entry

    def _link_recognized(self, event_id: str) -> None:
        """Add the person to a face_recognized entry logged before they were known.

        Called when the event ends, by when it has been linked to a person.
        """
        entry = self._unlinked.pop(event_id, None)
        person_id = self._event_person.pop(event_id, None)
        if entry is None or person_id is None:
            return
        try:
            metadata = json.loads(entry["metadata_json"])
            metadata["person_id"] = person_id
            self.store.update(entry["event_id"], metadata_json=json.dumps(metadata))
        except Exception:
            logger.exception(
                "could not link the face of event %s to a person", event_id
            )

    def _read_plate(
        self,
        event: dict[str, Any],
        camera: str,
        start: float,
        label: str,
        *,
        final: bool = True,
    ) -> LogRow | None:
        """Read the number plate of a vehicle event.

        With the GPU worker this also runs while the vehicle is in view, until a
        plate is read. Stores the sighting, logs it and broadcasts vehicle_plate.
        """
        recognizer = self.plates
        remote = self.remote
        if self.get_image is None or (recognizer is None and remote is None):
            return None
        if not event.get("has_snapshot"):
            return None
        event_id = event["id"]
        snapshot_time = (event.get("snapshot") or {}).get("frame_time")
        try:
            if remote is not None and not self.gate.ready(
                "anpr", event_id, snapshot_time, final=final
            ):
                return None
            image = self.get_image(event_id)
            if image is None:
                return None
            if remote is not None:
                result = remote.infer_anpr(image)
                if result.remote:
                    self.gate.seen("anpr", event_id, snapshot_time)
                reading = result.reading
            else:
                assert recognizer is not None
                reading = recognizer.recognize(image)
            if reading is None:
                return None
            if remote is not None:
                self.gate.done("anpr", event_id)
            seen_at = to_utc_timestamp(start)
            snapshot_url = self._snapshot_path(event)
            sighting = self.store.add_plate_sighting(
                event_id=event_id,
                plate=reading.plate,
                camera=camera,
                vehicle_label=label,
                seen_at_utc=seen_at,
                confidence=round(reading.detection_score, 4),
                raw_text=reading.raw_text,
                snapshot_url=snapshot_url,
            )
            if sighting is None:
                return None
            entry = self.store.add(
                event_id=f"{event_id}:plate",
                category=CATEGORY_VEHICLE_PLATE,
                camera=camera,
                label=label,
                message=format_vehicle_plate_message(
                    reading.plate, camera, start, self.tz
                ),
                started_at_utc=seen_at,
                ended_at_utc=seen_at,
                snapshot_url=snapshot_url,
                metadata_json=json.dumps(
                    {
                        "plate": reading.plate,
                        "confidence": sighting["confidence"],
                    }
                ),
                zones=event_zones(event),
            )
        except Exception:
            logger.exception("ANPR failed for event %s", event_id)
            return None
        if entry is not None:
            self._broadcast(
                {"type": "vehicle_plate", "plate": reading.plate, "entry": entry}
            )
        return entry

    def _index_sighting(
        self,
        event: dict[str, Any],
        camera: str,
        label: str,
        start: float,
        *,
        final: bool,
    ) -> None:
        """Queue an object's crop for semantic search, once per event.

        On its first good snapshot, else when it ends: never on every update.
        """
        event_id = event["id"]
        indexed_early = event_id in self._indexed_early
        if final:
            self._indexed_early.discard(event_id)
        if self.indexer is None or not event.get("has_snapshot"):
            return
        if event.get("false_positive"):
            return
        if label not in VEHICLE_LABELS and category_for_label(label) is None:
            return
        try:
            if not final:
                moment = float(event.get("frame_time") or start)
                if indexed_early or moment - start < SEEN_AGAIN_MIN_SECONDS:
                    return
                self._indexed_early.add(event_id)
            self.indexer.submit(
                event_id=event_id,
                camera=camera,
                label=label,
                timestamp_utc=to_utc_timestamp(start),
            )
        except Exception:
            # the event is still logged as usual
            logger.exception("could not queue event %s for search", event_id)

    def _alert_zones(
        self, event: dict[str, Any], camera: str, label: str, start: float
    ) -> LogRow | None:
        """Log and broadcast each zone the object has newly entered.

        Returns the first entry made, or None. A zone is alerted once per event.
        """
        zones = event_zones(event)
        if not zones or event.get("false_positive") or not is_zone_label(label):
            return None
        event_id = event["id"]
        first: LogRow | None = None
        try:
            alerted = self._zones_alerted.setdefault(event_id, set())
            moment = to_utc_timestamp(float(event.get("frame_time") or start))
            person_id = self._event_person.get(event_id)
            for zone in zones:
                if zone in alerted:
                    continue
                # None when it was logged before this service last started
                entry = self.store.add(
                    event_id=f"{event_id}:zone:{zone}",
                    category=CATEGORY_ZONE,
                    camera=camera,
                    label=label,
                    message=format_zone_message(label, zone, person_id),
                    started_at_utc=moment,
                    ended_at_utc=moment,
                    snapshot_url=self._snapshot_path(event),
                    metadata_json=json.dumps({"track_id": event_id}),
                    zones=[zone],
                )
                alerted.add(zone)
                if entry is None:
                    continue
                first = first or entry
                self._broadcast(
                    {"type": "zone_alert", "message": entry["message"], "entry": entry}
                )
        except Exception:
            # the event is still logged as usual
            logger.exception("zone alert failed for event %s", event_id)
        return first

    def _close_zones(self, event: dict[str, Any], label: str) -> None:
        """When an event ends, bring its entries up to date.

        Entries logged while it ran may lack zones it entered later, and a zone
        alert may lack the person, who is often only known by now.
        """
        event_id = event["id"]
        alerted = self._zones_alerted.pop(event_id, set())
        zones = event_zones(event)
        person_id = self._event_person.get(event_id)
        try:
            if zones:
                for suffix in ("", ":plate", ":face_hidden", ":face_recognized"):
                    self.store.update(f"{event_id}{suffix}", zones=zones)
            if label == PERSON_LABEL and person_id:
                for zone in alerted:
                    self.store.update(
                        f"{event_id}:zone:{zone}",
                        message=format_zone_message(label, zone, person_id),
                        metadata_json=json.dumps(
                            {"track_id": event_id, "person_id": person_id}
                        ),
                    )
        except Exception:
            logger.exception("could not update the zones of event %s", event_id)

    def ingest(self, payload: bytes | str) -> LogRow | None:
        """Handle one frigate/events message.

        Finished person and animal events are logged, each event once. A person
        seen before, on another camera or this one, is logged as cross_camera, as
        soon as they are recognised. A person's snapshots are also checked for a hidden face
        and, with the GPU worker, an enrolled one. A vehicle is read for its
        number plate. A person, animal or vehicle entering a zone is logged and
        alerted at once. Returns the log entry the message created, the event's
        own before a zone's, or None when it created none.
        """
        try:
            message = json.loads(payload)
            if message.get("type") not in ("new", "update", "end"):
                return None
            kind = message["type"]
            event = message["after"]
            label = event["label"].lower()
            event_id = event["id"]
            camera = event["camera"]
            start = float(event["start_time"])
            end = float(event.get("end_time") or start)
        except (ValueError, KeyError, TypeError, AttributeError):
            logger.warning("skipping a malformed frigate/events message")
            return None

        # an object may already be in a zone when it is first reported
        if kind == "new":
            return self._alert_zones(event, camera, label, start)

        self._index_sighting(event, camera, label, start, final=kind == "end")

        if kind == "update":
            if label == PERSON_LABEL:
                seen_again = self._check_seen_again(event, camera, start)
                face_hidden = self._check_face_hidden(event, camera, start)
                recognized = self._check_face_recognized(event, camera, start)
                # last, as the checks above may have found who this is
                zone = self._alert_zones(event, camera, label, start)
                return seen_again or face_hidden or recognized or zone
            zone = self._alert_zones(event, camera, label, start)
            # without the worker, plates are only read once the event ends
            if label in VEHICLE_LABELS and self.remote and self.remote.available:
                plate = self._read_plate(event, camera, start, label, final=False)
                return plate or zone
            return zone
        if label in VEHICLE_LABELS:
            entry = self._read_plate(event, camera, start, label)
            zone = self._alert_zones(event, camera, label, start)
            self._close_zones(event, label)
            self.gate.forget(event_id)
            return entry or zone

        category = category_for_label(label)
        if category is None:
            return None
        # end_time runs on for seconds after the last detection, frame_time does not
        last_seen = to_utc_timestamp(min(float(event.get("frame_time") or end), end))
        text = format_event_message(label, camera, start, end, self.tz)
        if text is None:
            return None
        entry = self.store.add(
            event_id=event_id,
            category=category,
            camera=camera,
            label=label,
            message=text,
            started_at_utc=to_utc_timestamp(start),
            ended_at_utc=to_utc_timestamp(end),
            snapshot_url=self._snapshot_path(event),
            metadata_json=json.dumps({"score": event.get("top_score")}),
            zones=event_zones(event),
        )
        if entry is not None:
            match = None
            if category == CATEGORY_PERSON:
                match = self._reidentify(
                    entry, event, last_seen_at_utc=last_seen, final=True
                )
            if match is not None and match.returning:
                entry = self.store.update(event_id, **self._as_seen_again(entry, match))
                assert entry is not None  # it was added just above
                self._announce_seen_again(entry, match)
            else:
                self._broadcast({"type": "log", "entry": entry})
            if category == CATEGORY_PERSON:
                self._check_face_hidden(event, camera, start)
        elif event_id in self._alerted_early:
            # logged while the person was still in view; now we know when they left
            self.store.update(event_id, ended_at_utc=to_utc_timestamp(end))
            self.store.end_sighting(event_id, last_seen)
            self._check_face_hidden(event, camera, start)
        self._early_tries.pop(event_id, None)
        self._alerted_early.discard(event_id)
        if category == CATEGORY_PERSON and self.face_hidden is not None:
            self.face_hidden.forget(event_id)
        if category == CATEGORY_PERSON:
            self._check_face_recognized(event, camera, start, final=True)
        zone = self._alert_zones(event, camera, label, start)
        self._close_zones(event, label)
        self._link_recognized(event_id)
        self._event_person.pop(event_id, None)
        self._faces.pop(event_id, None)
        self.gate.forget(event_id)
        return entry or zone


class MqttListener:
    """Consumes frigate/events in paho's own thread."""

    def __init__(
        self, service: AnalyticsService, host: str, port: int, topic: str
    ) -> None:
        self.connected = False
        self._service = service
        self._host = host
        self._port = port
        self._topic = topic
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message

    def start(self) -> None:
        # retries until the broker is up
        self._client.connect_async(self._host, self._port)
        self._client.loop_start()

    def stop(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()

    def _on_connect(
        self, client: Any, userdata: Any, flags: Any, reason: Any, *_: Any
    ) -> None:
        self.connected = True
        client.subscribe(self._topic)

    def _on_disconnect(
        self, client: Any, userdata: Any, flags: Any, reason: Any, *_: Any
    ) -> None:
        self.connected = False

    def _on_message(self, client: Any, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        try:
            self._service.ingest(msg.payload)
        except Exception:
            logger.exception("failed to handle a frigate/events message")


def create_app(
    store: LogStore | None = None,
    *,
    start_mqtt: bool | None = None,
    embed_person: EmbedPerson | None = None,
    face_hidden: FaceHiddenDetector | None = None,
    plate_recognizer: PlateRecognizer | None = None,
    get_image: GetImage | None = None,
    remote: RemoteInferenceClient | None = None,
    face_matcher: EnrolledFaceMatcher | None = None,
    get_crop: GetCrop | None = None,
) -> FastAPI:
    """Build the app. Settings come from the environment unless passed in.

    Without embed_person, face_hidden or plate_recognizer, each feature loads
    its model from the environment (REID_MODEL_PATH, FACE_HIDDEN_MODEL_PATH,
    PLATE_DETECTOR_PATH) and stays off if the weights are missing.

    With REMOTE_INFERENCE_URL, Re-ID and plates run on the GPU worker, falling
    back to those local models, and enrolled faces are recognized.

    Semantic search needs a worker too. Sightings are indexed as they arrive
    when the worker settings come from the environment, or with get_crop.

    Run it with: uvicorn app:create_app --factory
    """
    logging.basicConfig(level=logging.INFO)
    if start_mqtt is None:
        start_mqtt = os.environ.get("MQTT_ENABLED", "1") != "0"
    owns_store = store is None
    if store is None:
        store = LogStore(os.environ.get("DB_PATH", "/data/analytics.db"))
    frigate_url = os.environ.get("FRIGATE_API_URL", "http://frigate:5000")
    embedder: OSNetEmbedder | None = None
    if embed_person is None:
        embedder = OSNetEmbedder(os.environ.get("REID_MODEL_PATH", DEFAULT_MODEL_PATH))
    if face_hidden is None:
        face_hidden = FaceHiddenDetector(
            os.environ.get("FACE_HIDDEN_MODEL_PATH", DEFAULT_FACE_MODEL_PATH),
            min_person_height_px=int(
                os.environ.get("MIN_PERSON_HEIGHT_PX", DEFAULT_MIN_PERSON_HEIGHT_PX)
            ),
            confirm_frames=int(
                os.environ.get("FACE_HIDDEN_CONFIRM_FRAMES", DEFAULT_CONFIRM_FRAMES)
            ),
        )
    if not face_hidden.enabled:
        face_hidden = None
    if plate_recognizer is None:
        plate_recognizer = PlateRecognizer(
            os.environ.get("PLATE_DETECTOR_PATH", DEFAULT_DETECTOR_PATH),
            ocr_model=os.environ.get("PLATE_OCR_MODEL", DEFAULT_OCR_MODEL),
            ocr_onnx_path=os.environ.get("PLATE_OCR_ONNX_PATH") or None,
            ocr_config_path=os.environ.get("PLATE_OCR_CONFIG_PATH") or None,
        )
    if not plate_recognizer.enabled:
        plate_recognizer = None
    owns_remote = remote is None
    if remote is None:
        # the local models are what it falls back to
        remote = RemoteInferenceClient.from_env(
            local_reid=embedder.embed if embedder and embedder.enabled else None,
            local_face=make_local_face(face_hidden) if face_hidden else None,
            local_anpr=plate_recognizer.recognize if plate_recognizer else None,
        )
    # the worker can do Re-ID even where the edge has no weights for it
    if embedder is not None:
        if remote.enabled:
            embed_person = make_snapshot_embedder(remote, frigate_url)
        elif embedder.enabled:
            embed_person = make_snapshot_embedder(embedder, frigate_url)
    if face_matcher is None and remote.enabled:
        face_matcher = EnrolledFaceMatcher(
            remote,
            os.environ.get("ENROLLED_FACES_DIR", DEFAULT_ENROLLED_DIR),
            float(os.environ.get("FACE_MATCH_THRESHOLD", DEFAULT_MATCH_THRESHOLD)),
        )
    if get_image is None and (face_hidden or plate_recognizer or remote.enabled):
        get_image = make_image_source(frigate_url)
    # a caller that brings its own client also says where crops come from
    if get_crop is None and owns_remote:
        get_crop = make_crop_source(frigate_url)
    indexer = (
        SemanticIndexer(store, remote, get_crop)
        if get_crop is not None and remote.enabled
        else None
    )
    gate = TrackGate(
        float(os.environ.get("REMOTE_INFER_COOLDOWN_SEC") or DEFAULT_COOLDOWN_SEC)
    )
    matcher = None
    if embed_person is not None:
        window_sec = os.environ.get("REID_WINDOW_SEC")
        matcher = CrossCameraMatcher(
            store,
            window_minutes=(
                float(window_sec) / 60
                if window_sec
                else float(
                    os.environ.get("REID_WINDOW_MINUTES") or DEFAULT_WINDOW_MINUTES
                )
            ),
            threshold=float(os.environ.get("REID_THRESHOLD", DEFAULT_THRESHOLD)),
            face_threshold=float(
                os.environ.get("FACE_MATCH_THRESHOLD") or FACE_MATCH_THRESHOLD
            ),
            face_quality_min=float(
                os.environ.get("FACE_QUALITY_MIN") or FACE_QUALITY_MIN
            ),
            face_window_sec=float(
                os.environ.get("FACE_MATCH_WINDOW_SEC") or FACE_MATCH_WINDOW_SEC
            ),
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service: AnalyticsService = app.state.service
        service.loop = asyncio.get_running_loop()
        listener: MqttListener | None = None
        if start_mqtt:
            listener = MqttListener(
                service,
                os.environ.get("MQTT_HOST", "mqtt"),
                int(os.environ.get("MQTT_PORT", "1883")),
                os.environ.get("MQTT_TOPIC", "frigate/events"),
            )
            app.state.listener = listener
            listener.start()
        try:
            yield
        finally:
            if listener is not None:
                listener.stop()
            service.loop = None
            if indexer is not None:
                indexer.close()
            if owns_remote:
                remote.close()
            if owns_store:
                service.store.close()

    app = FastAPI(title="HighOnSwift analytics engine", lifespan=lifespan)
    app.state.service = AnalyticsService(
        store,
        AlertHub(),
        get_display_tz(),
        matcher,
        embed_person,
        face_hidden,
        plate_recognizer,
        get_image,
        remote,
        face_matcher,
        gate,
        indexer,
    )
    app.state.listener = None

    @app.get("/api/analytics/health")
    def health() -> dict[str, Any]:
        listener: MqttListener | None = app.state.listener
        return {
            "status": "ok",
            "mqtt_connected": bool(listener and listener.connected),
        }

    @app.get("/api/analytics/logs")
    def logs(
        category: str | None = Query(
            default=None,
            pattern="^(person|animal|face_hidden|face_recognized|vehicle_plate|"
            "cross_camera|zone)$",
        ),
        camera: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        rows = app.state.service.store.query(
            category=category, camera=camera, limit=limit, offset=offset
        )
        return {"logs": rows}

    @app.get("/api/analytics/plates")
    def plates(
        plate: str | None = Query(default=None, max_length=32),
        camera: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        """Number plate sightings, newest first. plate matches part of a plate."""
        store = app.state.service.store
        rows = store.query_plates(
            plate=plate, camera=camera, limit=limit, offset=offset
        )
        return {"plates": with_zones(store, rows)}

    @app.get("/api/analytics/journeys")
    def journeys(
        limit: int = Query(default=50, ge=1, le=200),
        active_minutes: int | None = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        """People seen on two or more cameras, most recently active first."""
        service: AnalyticsService = app.state.service
        since = (
            to_utc_timestamp(time.time() - active_minutes * 60)
            if active_minutes is not None
            else None
        )
        rows = service.store.journeys(limit=limit, active_since_utc=since)
        return {
            "journeys": [
                describe_journey(row["person_id"], row["sightings"], service.tz)
                for row in rows
            ]
        }

    @app.get("/api/analytics/persons/{person_id}/sightings")
    def person_sightings(person_id: str) -> dict[str, Any]:
        """Every sighting of one person, newest first and the first one last."""
        service: AnalyticsService = app.state.service
        sightings = service.store.get_person_sightings(person_id, service.tz)
        if not sightings:
            raise HTTPException(status_code=404, detail="Unknown person")
        return {
            "person_id": person_id,
            "total_sightings": len(sightings),
            "sightings": with_zones(service.store, sightings),
        }

    @app.get("/api/analytics/persons/{person_id}/timeline")
    def person_timeline(
        person_id: str, anchor_event_id: str | None = None
    ) -> dict[str, Any]:
        """A person's sightings oldest first, placed around the one clicked."""
        service: AnalyticsService = app.state.service
        sightings = service.store.get_person_timeline(person_id)
        if not sightings:
            raise HTTPException(status_code=404, detail="Unknown person")
        anchor = None
        if anchor_event_id is not None:
            # a log entry such as "<event>:face_hidden" stands for its event
            wanted = anchor_event_id.split(":")[0]
            anchor = next(
                (i for i, s in enumerate(sightings) if s["event_id"] == wanted), None
            )
            if anchor is None:
                raise HTTPException(
                    status_code=404, detail="Not a sighting of this person"
                )
        for index, sighting in enumerate(sightings):
            sighting["is_selected"] = index == anchor
            sighting["position"] = (
                None
                if anchor is None
                else "before"
                if index < anchor
                else "after"
                if index > anchor
                else "selected"
            )
        return {
            "person_id": person_id,
            "total_sightings": len(sightings),
            "sightings": with_zones(service.store, sightings),
        }

    def search_sightings(
        q: str,
        *,
        limit: int,
        min_score: float,
        camera: str | None = None,
        label: str | None = None,
        event_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        service: AnalyticsService = app.state.service
        if not q.strip():
            raise HTTPException(status_code=400, detail="The query is empty")
        text = service.remote.embed_text(q) if service.remote else None
        if text is None:
            raise HTTPException(
                status_code=503, detail="No GPU worker can embed the query"
            )
        matches = service.store.search_embeddings(
            text.vector,
            limit=limit,
            min_score=min_score,
            camera=camera,
            label=label,
            model=text.model,
            event_ids=event_ids,
        )
        return {
            "query": q,
            "model": text.model,
            "results": [
                {
                    **match,
                    "score": round(match["score"], 4),
                    "match_pct": match_pct(match["score"]),
                    **media_urls(match["event_id"]),
                }
                for match in matches
            ],
        }

    @app.get("/api/analytics/semantic/search")
    def semantic_search(
        q: str = Query(min_length=1, max_length=500),
        limit: int = Query(default=20, ge=1, le=100),
        camera: str | None = None,
        label: str | None = None,
        min_score: float = Query(default=DEFAULT_MIN_SCORE, ge=-1.0, le=1.0),
    ) -> dict[str, Any]:
        """Sightings that look like the words in q, best match first."""
        return search_sightings(
            q, limit=limit, min_score=min_score, camera=camera, label=label
        )

    @app.post("/api/analytics/semantic/search")
    def semantic_search_within(body: SemanticSearchWithin) -> dict[str, Any]:
        """The same search among the events given, such as those a filter kept."""
        return search_sightings(
            body.q,
            limit=body.limit,
            min_score=body.min_score,
            event_ids=body.event_ids,
        )

    @app.post("/api/analytics/semantic/backfill")
    def semantic_backfill(
        limit: int = Query(default=1000, ge=1, le=10000),
    ) -> dict[str, int]:
        """Index logged events that have no vector yet, newest first.

        limit caps the vectors made in one call. remaining counts what is left,
        including events whose snapshot Frigate no longer has.
        """
        if indexer is None:
            raise HTTPException(status_code=503, detail="No GPU worker is configured")
        indexed = no_snapshot = failed = in_a_row = 0
        for sighting in app.state.service.store.unindexed_sightings():
            outcome = indexer.index(sighting)
            if outcome == "indexed":
                indexed += 1
                in_a_row = 0
            elif outcome == "no_snapshot":
                no_snapshot += 1
            else:
                failed += 1
                in_a_row += 1
            if indexed >= limit or in_a_row >= BACKFILL_MAX_FAILURES:
                break
        if failed and not indexed:
            raise HTTPException(
                status_code=503, detail="No GPU worker can embed the snapshots"
            )
        return {
            "indexed": indexed,
            "no_snapshot": no_snapshot,
            "failed": failed,
            "remaining": len(app.state.service.store.unindexed_sightings()),
        }

    @app.websocket("/ws/alerts")
    async def alerts(websocket: WebSocket) -> None:
        hub: AlertHub = app.state.service.hub
        await hub.connect(websocket)
        try:
            # clients only listen; this returns when they disconnect
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            hub.disconnect(websocket)

    return app
