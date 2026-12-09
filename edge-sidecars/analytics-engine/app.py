"""Analytics engine: turns Frigate events into readable logs and live alerts."""

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import tzinfo
from typing import Any

import numpy as np
import paho.mqtt.client as mqtt
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from formatter import (
    CATEGORY_PERSON,
    category_for_label,
    format_event_message,
    get_display_tz,
    to_utc_timestamp,
)
from reid import (
    DEFAULT_MODEL_PATH,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_MINUTES,
    CrossCameraMatcher,
    MatchResult,
    OSNetEmbedder,
    describe_journey,
    make_snapshot_embedder,
)
from store import LogRow, LogStore

EmbedPerson = Callable[[LogRow], np.ndarray | None]

logger = logging.getLogger("analytics-engine")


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
    ) -> None:
        self.store = store
        self.hub = hub
        self.tz = tz
        # Re-ID runs only with both: embed_person gives a log entry's embedding
        self.matcher = matcher
        self.embed_person = embed_person
        # set while the app runs, so MQTT's thread can reach the event loop
        self.loop: asyncio.AbstractEventLoop | None = None

    def _broadcast(self, message: dict[str, Any]) -> None:
        if self.loop is not None:
            asyncio.run_coroutine_threadsafe(self.hub.broadcast(message), self.loop)

    def track_person(self, embedding: Any, entry: LogRow) -> MatchResult | None:
        """Link a person's log entry to a global person id.

        Broadcasts a cross_camera alert when a known person shows up on a
        different camera than where they were last seen.
        """
        if self.matcher is None:
            return None
        result = self.matcher.observe(
            embedding,
            camera=entry["camera"],
            event_id=entry["event_id"],
            seen_at_utc=entry["started_at_utc"],
            snapshot_url=entry["snapshot_url"],
        )
        if result is not None and result.cross_camera:
            journey = describe_journey(
                result.person_id, self.store.person_sightings(result.person_id), self.tz
            )
            self._broadcast(
                {
                    "type": "cross_camera",
                    "person_id": result.person_id,
                    "camera": entry["camera"],
                    "previous_camera": result.previous_camera,
                    "event_id": entry["event_id"],
                    "seen_at_utc": entry["started_at_utc"],
                    "similarity": round(result.similarity or 0.0, 4),
                    "summary": journey["summary"],
                    "hops": journey["hops"],
                }
            )
        return result

    def _reidentify(self, entry: LogRow) -> None:
        if self.matcher is None or self.embed_person is None:
            return
        try:
            embedding = self.embed_person(entry)
            if embedding is not None:
                self.track_person(embedding, entry)
        except Exception:
            # the log entry is already stored and sent
            logger.exception("Re-ID failed for event %s", entry["event_id"])

    def ingest(self, payload: bytes | str) -> LogRow | None:
        """Handle one frigate/events message.

        Only finished person and animal events are logged, each event once.
        Returns the new entry, or None when the message was skipped.
        """
        try:
            message = json.loads(payload)
            if message.get("type") != "end":
                return None
            event = message["after"]
            label = event["label"]
            category = category_for_label(label)
            if category is None:
                return None
            start = float(event["start_time"])
            end = float(event.get("end_time") or start)
            event_id = event["id"]
            camera = event["camera"]
        except (ValueError, KeyError, TypeError, AttributeError):
            logger.warning("skipping a malformed frigate/events message")
            return None

        text = format_event_message(label, camera, start, end, self.tz)
        if text is None:
            return None
        entry = self.store.add(
            event_id=event_id,
            category=category,
            camera=camera,
            label=label.lower(),
            message=text,
            started_at_utc=to_utc_timestamp(start),
            ended_at_utc=to_utc_timestamp(end),
            snapshot_url=(
                f"/api/events/{event_id}/snapshot.jpg"
                if event.get("has_snapshot")
                else None
            ),
            metadata_json=json.dumps(
                {
                    "score": event.get("top_score"),
                    "zones": event.get("entered_zones") or [],
                }
            ),
        )
        if entry is not None:
            self._broadcast({"type": "log", "entry": entry})
            if category == CATEGORY_PERSON:
                self._reidentify(entry)
        return entry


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
) -> FastAPI:
    """Build the app. Settings come from the environment unless passed in.

    Without embed_person, Re-ID uses the OSNet model at REID_MODEL_PATH and
    stays off if the weights are missing.

    Run it with: uvicorn app:create_app --factory
    """
    logging.basicConfig(level=logging.INFO)
    if start_mqtt is None:
        start_mqtt = os.environ.get("MQTT_ENABLED", "1") != "0"
    owns_store = store is None
    if store is None:
        store = LogStore(os.environ.get("DB_PATH", "/data/analytics.db"))
    if embed_person is None:
        embedder = OSNetEmbedder(os.environ.get("REID_MODEL_PATH", DEFAULT_MODEL_PATH))
        if embedder.enabled:
            embed_person = make_snapshot_embedder(
                embedder, os.environ.get("FRIGATE_API_URL", "http://frigate:5000")
            )
    matcher = None
    if embed_person is not None:
        matcher = CrossCameraMatcher(
            store,
            window_minutes=float(
                os.environ.get("REID_WINDOW_MINUTES", DEFAULT_WINDOW_MINUTES)
            ),
            threshold=float(os.environ.get("REID_THRESHOLD", DEFAULT_THRESHOLD)),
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
            if owns_store:
                service.store.close()

    app = FastAPI(title="HighOnSwift analytics engine", lifespan=lifespan)
    app.state.service = AnalyticsService(
        store, AlertHub(), get_display_tz(), matcher, embed_person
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
        category: str | None = Query(default=None, pattern="^(person|animal)$"),
        camera: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        rows = app.state.service.store.query(
            category=category, camera=camera, limit=limit, offset=offset
        )
        return {"logs": rows}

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
