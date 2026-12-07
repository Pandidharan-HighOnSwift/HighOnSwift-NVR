import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from priority_queue import SQLitePriorityQueue  # noqa: E402


def at(second: int) -> str:
    return f"2026-12-07T05:00:{second:02d}.000Z"


def payload(event_id: str) -> str:
    return json.dumps({"event_id": event_id})


class QueueTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "outbox.db"

    def open(self, **limits: int) -> SQLitePriorityQueue:
        queue = SQLitePriorityQueue(self.path, **limits)
        self.addCleanup(queue.close)
        return queue

    def add(
        self,
        queue: SQLitePriorityQueue,
        event_id: str,
        priority: str,
        second: int,
        crop: bytes | None = None,
    ) -> list[str]:
        return queue.enqueue(event_id, priority, payload(event_id), crop, at(second))

    def ids(self, queue: SQLitePriorityQueue) -> list[str]:
        return [event.id for event in queue.peek_batch(limit=100)]


class TestPersistence(QueueTestCase):
    def test_uses_wal_mode(self) -> None:
        self.open()

        with sqlite3.connect(self.path) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]

        self.assertEqual(mode, "wal")

    def test_events_survive_reopen(self) -> None:
        queue = self.open()
        self.add(queue, "n1", "NORMAL", 1, crop=b"\xff\xd8jpeg")
        self.add(queue, "c1", "CRITICAL", 2)
        queue.mark_retry("n1")
        queue.close()

        events = self.open().peek_batch()

        self.assertEqual([event.id for event in events], ["c1", "n1"])
        self.assertEqual(events[0].priority, "CRITICAL")
        self.assertEqual(events[0].created_at_utc, at(2))
        self.assertIsNone(events[0].crop_bytes)
        self.assertEqual(events[1].payload_json, payload("n1"))
        self.assertEqual(events[1].crop_bytes, b"\xff\xd8jpeg")
        self.assertEqual(events[1].retry_count, 1)

    def test_committed_events_are_visible_without_close(self) -> None:
        # as after a crash: the writer never closes its connection
        writer = self.open()
        self.add(writer, "c1", "CRITICAL", 1)

        self.assertEqual(self.ids(self.open()), ["c1"])

    def test_acked_events_stay_removed_after_reopen(self) -> None:
        queue = self.open()
        self.add(queue, "n1", "NORMAL", 1)
        self.add(queue, "n2", "NORMAL", 2)

        self.assertEqual(queue.ack(["n1", "unknown"]), 1)
        queue.close()

        self.assertEqual(self.ids(self.open()), ["n2"])


class TestSendOrder(QueueTestCase):
    def test_critical_events_come_first_then_oldest(self) -> None:
        queue = self.open()
        self.add(queue, "n_old", "NORMAL", 1)
        self.add(queue, "c_new", "CRITICAL", 4)
        self.add(queue, "n_new", "NORMAL", 3)
        self.add(queue, "c_old", "CRITICAL", 2)

        self.assertEqual(self.ids(queue), ["c_old", "c_new", "n_old", "n_new"])

    def test_same_timestamp_keeps_insertion_order(self) -> None:
        queue = self.open()
        for event_id in ("a", "b", "c"):
            self.add(queue, event_id, "NORMAL", 1)

        self.assertEqual(self.ids(queue), ["a", "b", "c"])

    def test_peek_batch_limits_and_keeps_events(self) -> None:
        queue = self.open()
        for second in range(15):
            self.add(queue, f"n{second}", "NORMAL", second)

        first = queue.peek_batch()

        self.assertEqual(len(first), 10)
        self.assertEqual(
            [event.id for event in queue.peek_batch(limit=2)], ["n0", "n1"]
        )
        self.assertEqual(len(queue), 15)

    def test_ack_moves_the_queue_forward(self) -> None:
        queue = self.open()
        self.add(queue, "c1", "CRITICAL", 1)
        self.add(queue, "n1", "NORMAL", 2)

        queue.ack([event.id for event in queue.peek_batch(limit=1)])

        self.assertEqual(self.ids(queue), ["n1"])

    def test_retry_keeps_the_event_in_place(self) -> None:
        queue = self.open()
        self.add(queue, "c1", "CRITICAL", 1)
        self.add(queue, "c2", "CRITICAL", 2)

        self.assertEqual(queue.mark_retry("c1"), 1)
        self.assertEqual(queue.mark_retry("c1"), 2)
        self.assertIsNone(queue.mark_retry("unknown"))
        self.assertEqual(self.ids(queue), ["c1", "c2"])

    def test_update_of_queued_event_keeps_its_place(self) -> None:
        queue = self.open()
        self.add(queue, "e1", "NORMAL", 1)
        self.add(queue, "e2", "NORMAL", 2)
        queue.mark_retry("e1")

        # the event entered an intrusion zone after it was queued
        queue.enqueue("e1", "CRITICAL", '{"zones": ["intrusion"]}', b"crop", at(9))

        event = queue.peek_batch()[0]
        self.assertEqual(event.id, "e1")
        self.assertEqual(event.priority, "CRITICAL")
        self.assertEqual(event.created_at_utc, at(1))
        self.assertEqual(event.crop_bytes, b"crop")
        self.assertEqual(event.retry_count, 1)
        self.assertEqual(len(queue), 2)


class TestEviction(QueueTestCase):
    def test_oldest_normal_events_are_dropped_first(self) -> None:
        queue = self.open(max_items=3)
        self.add(queue, "n1", "NORMAL", 1)
        self.add(queue, "c1", "CRITICAL", 2)
        self.add(queue, "n2", "NORMAL", 3)

        self.assertEqual(self.add(queue, "n3", "NORMAL", 4), ["n1"])
        self.assertEqual(self.add(queue, "c2", "CRITICAL", 5), ["n2"])
        self.assertEqual(self.add(queue, "c3", "CRITICAL", 6), ["n3"])
        self.assertEqual(self.ids(queue), ["c1", "c2", "c3"])

    def test_critical_events_are_dropped_only_when_no_normal_is_left(self) -> None:
        queue = self.open(max_items=2)
        self.add(queue, "c1", "CRITICAL", 1)
        self.add(queue, "c2", "CRITICAL", 2)

        # a new normal event is the only one that may go
        self.assertEqual(self.add(queue, "n1", "NORMAL", 3), ["n1"])
        self.assertEqual(self.ids(queue), ["c1", "c2"])

        self.assertEqual(self.add(queue, "c3", "CRITICAL", 4), ["c1"])
        self.assertEqual(self.ids(queue), ["c2", "c3"])

    def test_eviction_follows_age_not_insertion_order(self) -> None:
        queue = self.open(max_items=2)
        self.add(queue, "n_new", "NORMAL", 5)
        self.add(queue, "n_old", "NORMAL", 1)

        self.assertEqual(self.add(queue, "n_mid", "NORMAL", 3), ["n_old"])

    def test_byte_limit_drops_normal_events_fifo(self) -> None:
        crop = b"x" * 1000
        # room for three events with crops
        queue = self.open(max_bytes=3 * (1000 + len(payload("n1"))))
        self.add(queue, "n1", "NORMAL", 1, crop)
        self.add(queue, "c1", "CRITICAL", 2, crop)
        self.add(queue, "n2", "NORMAL", 3, crop)

        self.assertEqual(self.add(queue, "c2", "CRITICAL", 4, crop), ["n1"])
        self.assertEqual(self.add(queue, "c3", "CRITICAL", 5, crop), ["n2"])
        self.assertEqual(self.ids(queue), ["c1", "c2", "c3"])

    def test_one_large_event_can_drop_several_normal_events(self) -> None:
        queue = self.open(max_bytes=500)
        for second in range(4):
            self.add(queue, f"n{second}", "NORMAL", second, b"x" * 80)

        evicted = self.add(queue, "c1", "CRITICAL", 9, b"x" * 300)

        self.assertEqual(evicted, ["n0", "n1", "n2"])
        self.assertEqual(self.ids(queue), ["c1", "n3"])

    def test_limits_hold_after_reopen(self) -> None:
        queue = self.open(max_items=2)
        self.add(queue, "n1", "NORMAL", 1)
        self.add(queue, "n2", "NORMAL", 2)
        queue.close()

        reopened = self.open(max_items=2)

        self.assertEqual(self.add(reopened, "c1", "CRITICAL", 3), ["n1"])

    def test_event_larger_than_the_byte_limit_is_rejected(self) -> None:
        queue = self.open(max_bytes=100)
        self.add(queue, "n1", "NORMAL", 1)

        with self.assertRaises(ValueError):
            self.add(queue, "c1", "CRITICAL", 2, b"x" * 200)

        self.assertEqual(self.ids(queue), ["n1"])


class TestValidation(QueueTestCase):
    def test_rejects_bad_input(self) -> None:
        queue = self.open()

        for kwargs in (
            {"priority": "HIGH"},
            {"created_at_utc": "2026-12-07T05:00:01+00:00"},
            {"created_at_utc": "2026-12-07T05:00:01Z"},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                queue.enqueue(
                    **{
                        "event_id": "e1",
                        "priority": "NORMAL",
                        "payload_json": "{}",
                        **kwargs,
                    }
                )

        with self.assertRaises(ValueError):
            queue.peek_batch(limit=0)

        self.assertEqual(len(queue), 0)

    def test_rejects_bad_limits(self) -> None:
        for limits in ({"max_items": 0}, {"max_bytes": -1}):
            with self.subTest(**limits), self.assertRaises(ValueError):
                SQLitePriorityQueue(self.path, **limits)

    def test_default_timestamp_is_utc_with_z(self) -> None:
        queue = self.open()
        queue.enqueue("e1", "NORMAL", "{}")

        self.assertRegex(
            queue.peek_batch()[0].created_at_utc,
            r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$",
        )


if __name__ == "__main__":
    unittest.main()
