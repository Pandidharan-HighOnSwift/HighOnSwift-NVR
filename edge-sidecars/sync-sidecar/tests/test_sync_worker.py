import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import requests
from PIL import Image

SIDECAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIDECAR))
# the sidecar image copies the shared event schema next to the worker
sys.path.insert(0, str(SIDECAR.parents[1] / "frigate" / "highonswift"))

from priority_queue import SQLitePriorityQueue  # noqa: E402
from sync_worker import (  # noqa: E402
    CROP_MAX_BYTES,
    Backoff,
    CropFetcher,
    EventIngester,
    Settings,
    Uploader,
    compress_jpeg,
    create_cloud_session,
    create_mqtt_client,
)

CLOUD_URL = "https://portal.example.test/v1/events"


def jpeg(width: int, height: int, quality: int = 95) -> bytes:
    """Random noise, the hardest kind of image to compress."""
    pixels = random.Random(width * height).randbytes(width * height * 3)
    buffer = io.BytesIO()
    Image.frombytes("RGB", (width, height), pixels).save(
        buffer, format="JPEG", quality=quality
    )
    return buffer.getvalue()


def response(status: int, content: bytes = b"") -> MagicMock:
    mock = MagicMock(status_code=status, content=content)
    if status >= 400:
        mock.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status}")
    return mock


def frigate_event(
    track_id: str = "1765085666.123-abc123",
    zones: tuple[str, ...] = (),
    false_positive: bool = False,
) -> dict:
    return {
        "id": track_id,
        "camera": "front_gate",
        "label": "person",
        "top_score": 0.91,
        "start_time": 1765085666.123,
        "entered_zones": list(zones),
        "false_positive": false_positive,
    }


def mqtt_message(kind: str, after: dict, before: dict | None = None) -> bytes:
    return json.dumps(
        {"type": kind, "before": before or after, "after": after}
    ).encode()


class QueueTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "outbox.db"
        self.queue = self.open_queue()

    def open_queue(self) -> SQLitePriorityQueue:
        queue = SQLitePriorityQueue(self.path)
        self.addCleanup(queue.close)
        return queue

    def add(self, event_id: str, priority: str = "NORMAL", second: int = 1) -> None:
        self.queue.enqueue(
            event_id,
            priority,
            json.dumps({"event_id": event_id}),
            b"\xff\xd8crop",
            f"2026-12-07T05:00:{second:02d}.000Z",
        )

    def ids(self, queue: SQLitePriorityQueue | None = None) -> list[str]:
        # an empty queue is falsy, so no "queue or self.queue"
        queue = self.queue if queue is None else queue
        return [event.id for event in queue.peek_batch(100)]


class TestCropCompression(unittest.TestCase):
    def test_large_crop_is_compressed_under_the_limit(self) -> None:
        original = jpeg(1280, 720)
        self.assertGreater(len(original), 10 * CROP_MAX_BYTES)

        compressed = compress_jpeg(original)

        self.assertLessEqual(len(compressed), CROP_MAX_BYTES)
        with Image.open(io.BytesIO(compressed)) as image:
            self.assertEqual(image.format, "JPEG")
            # scaled down without changing the shape
            self.assertAlmostEqual(image.width / image.height, 1280 / 720, places=1)

    def test_small_crop_is_unchanged(self) -> None:
        small = jpeg(40, 60, quality=50)

        self.assertIs(compress_jpeg(small), small)

    def test_custom_limit(self) -> None:
        self.assertLessEqual(len(compress_jpeg(jpeg(640, 480), 8_000)), 8_000)

    def test_fetcher_compresses_frigate_snapshot(self) -> None:
        session = MagicMock()
        session.get.return_value = response(200, jpeg(1280, 720))
        crop_url = "/api/events/1765085666.123-abc123/snapshot.jpg?crop=1"

        crop = CropFetcher("http://127.0.0.1:5000/", session).fetch(crop_url)

        session.get.assert_called_once_with(
            "http://127.0.0.1:5000" + crop_url, timeout=5.0
        )
        self.assertLessEqual(len(crop), CROP_MAX_BYTES)

    def test_fetcher_returns_none_without_a_snapshot(self) -> None:
        for answer in (
            response(404),
            response(200, b"not an image"),
            requests.ConnectionError("refused"),
        ):
            with self.subTest(answer=answer):
                session = MagicMock()
                session.get.side_effect = [answer]

                with self.assertLogs("sync_worker", "WARNING"):
                    crop = CropFetcher("http://127.0.0.1:5000", session).fetch("/x")

                self.assertIsNone(crop)


class TestUploader(QueueTestCase):
    def uploader(self, *answers: object) -> tuple[Uploader, MagicMock]:
        session = MagicMock()
        session.post.side_effect = list(answers)
        return Uploader(self.queue, session, CLOUD_URL), session

    def test_ack_on_200_removes_events(self) -> None:
        self.add("n1", "NORMAL", 1)
        self.add("c1", "CRITICAL", 2)
        uploader, session = self.uploader(response(200), response(201))

        self.assertTrue(uploader.drain_once())

        self.assertEqual(self.ids(), [])
        self.assertEqual(self.ids(self.open_queue()), [])
        sent = [
            json.loads(call.kwargs["files"]["event"][1])["event_id"]
            for call in session.post.call_args_list
        ]
        self.assertEqual(sent, ["c1", "n1"])

    def test_upload_sends_payload_and_crop(self) -> None:
        self.add("n1")
        uploader, session = self.uploader(response(200))

        uploader.drain_once()

        url = session.post.call_args.args[0]
        files = session.post.call_args.kwargs["files"]
        self.assertEqual(url, CLOUD_URL)
        self.assertEqual(
            files["event"], (None, '{"event_id": "n1"}', "application/json")
        )
        self.assertEqual(files["crop"], ("crop.jpg", b"\xff\xd8crop", "image/jpeg"))

    def test_503_keeps_event_queued_across_restart(self) -> None:
        self.add("c1", "CRITICAL", 1)
        self.add("n1", "NORMAL", 2)
        uploader, session = self.uploader(response(503))

        with self.assertLogs("sync_worker", "WARNING"):
            self.assertFalse(uploader.drain_once())

        # the cloud is down, so the rest of the batch is not attempted
        self.assertEqual(session.post.call_count, 1)

        # as after a sidecar restart
        self.queue.close()
        reopened = self.open_queue()
        events = reopened.peek_batch()
        self.assertEqual([event.id for event in events], ["c1", "n1"])
        self.assertEqual([event.retry_count for event in events], [1, 0])

        session = MagicMock()
        session.post.return_value = response(200)
        self.assertTrue(Uploader(reopened, session, CLOUD_URL).drain_once())
        self.assertEqual(self.ids(reopened), [])

    def test_transient_failures_are_retried(self) -> None:
        for answer in (
            response(429),
            response(500),
            requests.ConnectionError("no route to host"),
            requests.Timeout("timed out"),
        ):
            with self.subTest(answer=answer):
                self.add("c1", "CRITICAL")
                uploader, _ = self.uploader(answer)

                with self.assertLogs("sync_worker", "WARNING"):
                    self.assertFalse(uploader.drain_once())

                self.assertEqual(self.ids(), ["c1"])
                self.queue.ack(["c1"])

    def test_rejected_event_stays_queued_and_does_not_block_the_batch(self) -> None:
        self.add("c1", "CRITICAL", 1)
        self.add("n1", "NORMAL", 2)
        uploader, session = self.uploader(response(400), response(200))

        with self.assertLogs("sync_worker", "ERROR"):
            self.assertTrue(uploader.drain_once())

        self.assertEqual(session.post.call_count, 2)
        [event] = self.queue.peek_batch()
        self.assertEqual((event.id, event.retry_count), ("c1", 1))

    def test_batch_rejected_entirely_asks_for_backoff(self) -> None:
        self.add("c1")
        uploader, _ = self.uploader(response(403))

        with self.assertLogs("sync_worker", "ERROR"):
            self.assertFalse(uploader.drain_once())

    def test_run_backs_off_while_the_cloud_is_down(self) -> None:
        self.add("c1", "CRITICAL")
        uploader, _ = self.uploader(response(503), response(503), response(200))
        uploader.backoff = Backoff(rand=lambda: 1.0)
        stop = MagicMock()
        stop.is_set.side_effect = lambda: len(self.queue) == 0

        with self.assertLogs("sync_worker", "WARNING"):
            uploader.run(stop)

        self.assertEqual(
            [call.args[0] for call in stop.wait.call_args_list], [1.0, 2.0]
        )
        self.assertEqual(uploader.backoff.failures, 0)

    def test_cloud_session_uses_mtls(self) -> None:
        session = create_cloud_session(
            "/certs/client.crt", "/certs/client.key", "/certs/ca.crt"
        )

        self.assertEqual(session.cert, ("/certs/client.crt", "/certs/client.key"))
        self.assertEqual(session.verify, "/certs/ca.crt")


class TestBackoff(unittest.TestCase):
    def test_doubles_up_to_the_cap_and_resets(self) -> None:
        backoff = Backoff(base=1, cap=10, rand=lambda: 1.0)

        self.assertEqual([backoff.next_delay() for _ in range(6)], [1, 2, 4, 8, 10, 10])

        backoff.reset()
        self.assertEqual(backoff.next_delay(), 1)

    def test_jitter_stays_within_half_and_full_delay(self) -> None:
        self.assertEqual(Backoff(base=8, rand=lambda: 0.0).next_delay(), 4)

    def test_long_outage_does_not_overflow(self) -> None:
        backoff = Backoff(cap=300, rand=lambda: 1.0)
        backoff.failures = 5000

        self.assertEqual(backoff.next_delay(), 300)


class TestMqttIngest(QueueTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.fetcher = MagicMock()
        self.fetcher.fetch.return_value = b"\xff\xd8crop"
        ingester = EventIngester(self.queue, self.fetcher, "site-1", "box-7")
        self.client = create_mqtt_client(
            ingester, "frigate/events", "highonswift-sync-box-7"
        )

    def deliver(self, payload: bytes) -> None:
        self.client.on_message(self.client, None, SimpleNamespace(payload=payload))

    def test_subscribes_on_connect(self) -> None:
        client = MagicMock()

        self.client.on_connect(
            client, None, None, SimpleNamespace(is_failure=False), None
        )

        client.subscribe.assert_called_once_with("frigate/events", qos=1)

    def test_new_event_is_queued_with_crop(self) -> None:
        self.deliver(mqtt_message("new", frigate_event()))

        [event] = self.queue.peek_batch()
        payload = json.loads(event.payload_json)
        self.assertEqual(event.id, "box-7:1765085666.123-abc123")
        self.assertEqual(event.priority, "NORMAL")
        self.assertEqual(event.crop_bytes, b"\xff\xd8crop")
        self.assertEqual(payload["site_id"], "site-1")
        self.assertEqual(payload["timestamp_utc"], "2025-12-07T05:34:26.123Z")
        self.fetcher.fetch.assert_called_once_with(payload["crop_url"])

    def test_false_positives_and_plain_updates_are_skipped(self) -> None:
        self.deliver(mqtt_message("new", frigate_event(false_positive=True)))
        self.deliver(mqtt_message("update", frigate_event()))

        self.assertEqual(self.ids(), [])
        self.fetcher.fetch.assert_not_called()

    def test_entering_an_intrusion_zone_makes_the_event_critical(self) -> None:
        self.deliver(mqtt_message("new", frigate_event()))
        self.deliver(
            mqtt_message(
                "update",
                frigate_event(zones=("intrusion_backyard",)),
                before=frigate_event(),
            )
        )

        [event] = self.queue.peek_batch()
        self.assertEqual(event.priority, "CRITICAL")

    def test_event_end_is_forwarded(self) -> None:
        self.deliver(mqtt_message("end", frigate_event()))

        self.assertEqual(self.ids(), ["box-7:1765085666.123-abc123"])

    def test_unreadable_messages_do_not_stop_the_consumer(self) -> None:
        for payload in (b"not json", b"[]", json.dumps({"type": "new"}).encode()):
            with self.subTest(payload=payload):
                with self.assertLogs("sync_worker", "WARNING"):
                    self.deliver(payload)

        self.assertEqual(self.ids(), [])


class TestSettings(unittest.TestCase):
    REQUIRED = {
        "SITE_ID": "site-1",
        "BOX_ID": "box-7",
        "CLOUD_EVENTS_URL": CLOUD_URL,
        "CLIENT_CERT": "/certs/client.crt",
        "CLIENT_KEY": "/certs/client.key",
        "CA_BUNDLE": "/certs/ca.crt",
    }

    def test_reads_environment_with_defaults(self) -> None:
        settings = Settings.from_env({**self.REQUIRED, "MQTT_PORT": "8883"})

        self.assertEqual(settings.mqtt_port, 8883)
        self.assertEqual(settings.frigate_api_url, "http://127.0.0.1:5000")
        self.assertEqual(settings.mqtt_topic, "frigate/events")

    def test_rejects_missing_settings_and_plain_http(self) -> None:
        with self.assertRaisesRegex(ValueError, "SITE_ID"):
            Settings.from_env({**self.REQUIRED, "SITE_ID": ""})

        with self.assertRaisesRegex(ValueError, "https"):
            Settings.from_env({**self.REQUIRED, "CLOUD_EVENTS_URL": "http://portal"})


if __name__ == "__main__":
    unittest.main()
