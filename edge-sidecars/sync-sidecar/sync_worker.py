"""Forwards Frigate tracked object events from the edge box to the cloud portal.

Events arrive over MQTT and are queued on the SSD with a small best shot crop,
then uploaded over mutual TLS. An event leaves the queue only after the cloud
answers 2xx, so nothing is lost while the uplink is down. The same event can be
uploaded more than once (when its zones change, and again when it ends), so the
cloud must treat event_id as an upsert key.
"""

import io
import json
import logging
import os
import random
import signal
import threading
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, fields
from enum import Enum
from typing import Any

import paho.mqtt.client as mqtt
import requests
from event_schema import build_edge_event
from PIL import Image
from priority_queue import QueuedEvent, SQLitePriorityQueue

logger = logging.getLogger("sync_worker")

CROP_MAX_BYTES = 24_000
CROP_QUALITIES = (75, 60, 45, 30)
CROP_SCALE_STEP = 0.75
CROP_MIN_SIDE = 64
JPEG_START = b"\xff\xd8\xff"

# the same request may succeed later, so these are retried with backoff
TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


def _encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def compress_jpeg(data: bytes, max_bytes: int = CROP_MAX_BYTES) -> bytes:
    """Re-encode an image as a JPEG of at most max_bytes, lowering quality first
    and then scale. JPEGs already small enough are returned unchanged.

    Raises:
        OSError: data is not an image Pillow can read
    """
    if len(data) <= max_bytes and data.startswith(JPEG_START):
        return data

    with Image.open(io.BytesIO(data)) as source:
        image = source.convert("RGB")

    while True:
        for quality in CROP_QUALITIES:
            encoded = _encode_jpeg(image, quality)
            if len(encoded) <= max_bytes:
                return encoded

        width, height = image.size
        if min(width, height) <= CROP_MIN_SIDE:
            return encoded

        image = image.resize(
            (
                max(1, int(width * CROP_SCALE_STEP)),
                max(1, int(height * CROP_SCALE_STEP)),
            ),
            Image.Resampling.LANCZOS,
        )


class CropFetcher:
    """Downloads best shot crops from Frigate's internal API."""

    def __init__(
        self,
        api_url: str,
        session: requests.Session | None = None,
        max_bytes: int = CROP_MAX_BYTES,
        timeout: float = 5.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.session = session or requests.Session()
        self.max_bytes = max_bytes
        self.timeout = timeout

    def fetch(self, crop_url: str) -> bytes | None:
        """The crop for an event's crop_url, or None when Frigate has none.

        An event without a crop is still worth sending, so failures are only logged.
        """
        try:
            response = self.session.get(self.api_url + crop_url, timeout=self.timeout)
            response.raise_for_status()
            return compress_jpeg(response.content, self.max_bytes)
        except (requests.RequestException, OSError) as error:
            logger.warning("No crop from %s: %s", crop_url, error)
            return None


class EventIngester:
    """Turns frigate/events MQTT messages into queued edge events."""

    def __init__(
        self,
        queue: SQLitePriorityQueue,
        fetcher: CropFetcher,
        site_id: str,
        box_id: str,
    ) -> None:
        self.queue = queue
        self.fetcher = fetcher
        self.site_id = site_id
        self.box_id = box_id

    @staticmethod
    def should_forward(message: dict[str, Any]) -> bool:
        before = message.get("before") or {}
        after = message.get("after") or {}

        if after.get("false_positive"):
            return False

        if message.get("type") != "update":
            return True

        # updates arrive many times a second, so only forward the ones that
        # make the object real or change its priority
        return bool(before.get("false_positive")) or (
            (before.get("entered_zones") or []) != (after.get("entered_zones") or [])
        )

    def handle_message(self, raw: bytes) -> str | None:
        """Queue the event in a frigate/events message.

        Returns:
            The queued event id, or None when the message was skipped.
        """
        try:
            message = json.loads(raw)
            if not self.should_forward(message):
                return None
            event = build_edge_event(message["after"], self.site_id, self.box_id)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            logger.warning("Skipping unreadable frigate/events message: %s", error)
            return None

        crop = self.fetcher.fetch(event.crop_url)
        evicted = self.queue.enqueue(
            event.event_id, event.priority, event.model_dump_json(), crop
        )

        if evicted:
            logger.warning(
                "Queue full, dropped %d events: %s", len(evicted), ", ".join(evicted)
            )

        return event.event_id


class Backoff:
    """Exponential backoff with jitter, so a fleet of boxes does not retry in step
    after a cloud outage."""

    def __init__(
        self,
        base: float = 1.0,
        cap: float = 300.0,
        rand: Callable[[], float] = random.random,
    ) -> None:
        self.base = base
        self.cap = cap
        self.rand = rand
        self.failures = 0

    def next_delay(self) -> float:
        # the exponent is bounded so a long outage cannot overflow the float
        delay = min(self.cap, self.base * 2 ** min(self.failures, 30))
        self.failures += 1
        return delay * (0.5 + self.rand() / 2)

    def reset(self) -> None:
        self.failures = 0


class Outcome(Enum):
    DELIVERED = "delivered"
    TRANSIENT = "transient"
    REJECTED = "rejected"


def create_cloud_session(
    client_cert: str, client_key: str, ca_bundle: str
) -> requests.Session:
    """A session that proves the box's identity and trusts only the portal's CA."""
    session = requests.Session()
    session.cert = (client_cert, client_key)
    session.verify = ca_bundle
    return session


class Uploader:
    """Sends queued events to the cloud and removes them once accepted."""

    def __init__(
        self,
        queue: SQLitePriorityQueue,
        session: requests.Session,
        url: str,
        backoff: Backoff | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.queue = queue
        self.session = session
        self.url = url
        self.backoff = backoff or Backoff()
        self.timeout = timeout

    def upload(self, event: QueuedEvent) -> Outcome:
        files: dict[str, tuple[str | None, str | bytes, str]] = {
            "event": (None, event.payload_json, "application/json")
        }
        if event.crop_bytes:
            files["crop"] = ("crop.jpg", event.crop_bytes, "image/jpeg")

        try:
            response = self.session.post(self.url, files=files, timeout=self.timeout)
        except requests.RequestException as error:
            logger.warning("Upload of %s failed: %s", event.id, error)
            return Outcome.TRANSIENT

        if 200 <= response.status_code < 300:
            return Outcome.DELIVERED

        if response.status_code in TRANSIENT_STATUSES:
            logger.warning(
                "Cloud answered HTTP %d for %s", response.status_code, event.id
            )
            return Outcome.TRANSIENT

        logger.error(
            "Cloud rejected %s with HTTP %d (attempt %d)",
            event.id,
            response.status_code,
            event.retry_count + 1,
        )
        return Outcome.REJECTED

    def drain_once(self, limit: int = 10) -> bool:
        """Send the next batch, CRITICAL first.

        Returns:
            Whether the cloud took any event. False means back off before trying
            again: the cloud is down, or it rejected the whole batch.
        """
        delivered = False

        for event in self.queue.peek_batch(limit):
            outcome = self.upload(event)

            if outcome is Outcome.DELIVERED:
                self.queue.ack([event.id])
                delivered = True
                continue

            self.queue.mark_retry(event.id)

            # the rest of the batch would fail the same way
            if outcome is Outcome.TRANSIENT:
                return False

        return delivered

    def run(self, stop: threading.Event, idle_seconds: float = 2.0) -> None:
        while not stop.is_set():
            if len(self.queue) == 0:
                stop.wait(idle_seconds)
            elif self.drain_once():
                self.backoff.reset()
            else:
                stop.wait(self.backoff.next_delay())


def create_mqtt_client(
    ingester: EventIngester, topic: str, client_id: str
) -> mqtt.Client:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)

    def on_connect(
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any,
    ) -> None:
        if reason_code.is_failure:
            logger.error("MQTT connection refused: %s", reason_code)
            return

        # subscribing here restores the subscription after every reconnect
        client.subscribe(topic, qos=1)

    def on_message(client: mqtt.Client, userdata: Any, message: Any) -> None:
        # an exception here would stop paho's network thread
        try:
            ingester.handle_message(message.payload)
        except Exception:
            logger.exception("Failed to queue an event")

    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(min_delay=1, max_delay=60)
    return client


@dataclass(frozen=True)
class Settings:
    """Read from environment variables of the same name in upper case."""

    site_id: str
    box_id: str
    cloud_events_url: str
    client_cert: str
    client_key: str
    ca_bundle: str
    queue_path: str = "/data/outbox.db"
    queue_max_items: int = 100_000
    queue_max_bytes: int = 1_000_000_000
    mqtt_host: str = "127.0.0.1"
    mqtt_port: int = 1883
    mqtt_topic: str = "frigate/events"
    frigate_api_url: str = "http://127.0.0.1:5000"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        values: dict[str, Any] = {}
        missing = []

        for field in fields(cls):
            raw = env.get(field.name.upper())
            if raw:
                values[field.name] = int(raw) if field.type is int else raw
            elif field.default is MISSING:
                missing.append(field.name.upper())

        if missing:
            raise ValueError(f"Missing settings: {', '.join(missing)}")

        if not values["cloud_events_url"].startswith("https://"):
            raise ValueError("CLOUD_EVENTS_URL must be an https:// URL")

        return cls(**values)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = Settings.from_env()

    for path in (settings.client_cert, settings.client_key, settings.ca_bundle):
        if not os.path.isfile(path):
            raise SystemExit(f"mTLS file not found: {path}")

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    with SQLitePriorityQueue(
        settings.queue_path, settings.queue_max_items, settings.queue_max_bytes
    ) as queue:
        ingester = EventIngester(
            queue,
            CropFetcher(settings.frigate_api_url),
            settings.site_id,
            settings.box_id,
        )
        client = create_mqtt_client(
            ingester, settings.mqtt_topic, f"highonswift-sync-{settings.box_id}"
        )
        client.connect_async(settings.mqtt_host, settings.mqtt_port)
        client.loop_start()

        try:
            Uploader(
                queue,
                create_cloud_session(
                    settings.client_cert, settings.client_key, settings.ca_bundle
                ),
                settings.cloud_events_url,
            ).run(stop)
        finally:
            client.disconnect()
            # waits for the network thread, so nothing writes to the closing queue
            client.loop_stop()


if __name__ == "__main__":
    main()
