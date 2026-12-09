"""Analytics engine: turns Frigate events into readable logs and live alerts."""

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import tzinfo
from typing import Any

import paho.mqtt.client as mqtt
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from formatter import (
    category_for_label,
    format_event_message,
    get_display_tz,
    to_utc_timestamp,
)
from store import LogRow, LogStore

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
        self, store: LogStore, hub: AlertHub, tz: tzinfo | None = None
    ) -> None:
        self.store = store
        self.hub = hub
        self.tz = tz
        # set while the app runs, so MQTT's thread can reach the event loop
        self.loop: asyncio.AbstractEventLoop | None = None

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
        if entry is not None and self.loop is not None:
            asyncio.run_coroutine_threadsafe(
                self.hub.broadcast({"type": "log", "entry": entry}), self.loop
            )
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
) -> FastAPI:
    """Build the app. Settings come from the environment unless passed in.

    Run it with: uvicorn app:create_app --factory
    """
    logging.basicConfig(level=logging.INFO)
    if start_mqtt is None:
        start_mqtt = os.environ.get("MQTT_ENABLED", "1") != "0"
    owns_store = store is None
    if store is None:
        store = LogStore(os.environ.get("DB_PATH", "/data/analytics.db"))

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
    app.state.service = AnalyticsService(store, AlertHub(), get_display_tz())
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
