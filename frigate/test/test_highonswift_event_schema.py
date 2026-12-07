import json
import os
import time
import unittest
from datetime import UTC, datetime

from pydantic import ValidationError

from frigate.highonswift.event_schema import (
    EdgeEventPayload,
    build_edge_event,
    classify_priority,
    to_utc_timestamp,
)

# 2026-12-07T05:34:26.123Z
START_TIME = datetime(2026, 12, 7, 5, 34, 26, 123000, tzinfo=UTC).timestamp()


def frigate_event(**overrides: object) -> dict:
    """A tracked object event, as the camera processor publishes it."""
    event = {
        "id": f"{START_TIME}-a1b2c3",
        "camera": "front_gate",
        "frame_time": START_TIME + 4,
        "label": "person",
        "sub_label": None,
        "score": 0.62,
        "top_score": 0.87,
        "false_positive": False,
        "start_time": START_TIME,
        "end_time": None,
        "box": (100, 200, 300, 600),
        "current_zones": ["driveway"],
        "entered_zones": ["driveway"],
        "has_clip": True,
        "has_snapshot": True,
        "attributes": {},
    }
    event.update(overrides)
    return event


class TestSerialization(unittest.TestCase):
    def test_payload_fields(self) -> None:
        payload = build_edge_event(frigate_event(), "site-01", "box-07")

        self.assertEqual(
            json.loads(payload.model_dump_json()),
            {
                "event_id": f"box-07:{START_TIME}-a1b2c3",
                "site_id": "site-01",
                "box_id": "box-07",
                "camera_id": "front_gate",
                "track_id": f"{START_TIME}-a1b2c3",
                "label": "person",
                "score": 0.87,
                "priority": "NORMAL",
                "zones": ["driveway"],
                "timestamp_utc": "2026-12-07T05:34:26.123Z",
                "crop_url": f"/api/events/{START_TIME}-a1b2c3/snapshot.jpg"
                "?crop=1&bbox=0&timestamp=0&height=320&quality=70",
            },
        )

    def test_round_trips_through_json(self) -> None:
        payload = build_edge_event(frigate_event(), "site-01", "box-07")

        self.assertEqual(
            EdgeEventPayload.model_validate_json(payload.model_dump_json()), payload
        )

    def test_no_zones(self) -> None:
        for zones in ([], None):
            payload = build_edge_event(
                frigate_event(entered_zones=zones), "site-01", "box-07"
            )

            self.assertEqual(payload.zones, [])
            self.assertEqual(payload.priority, "NORMAL")

    def test_zones_keep_entry_order_once_each(self) -> None:
        payload = build_edge_event(
            frigate_event(entered_zones=["street", "driveway", "street"]),
            "site-01",
            "box-07",
        )

        self.assertEqual(payload.zones, ["street", "driveway"])

    def test_track_id_is_escaped_in_crop_url(self) -> None:
        payload = build_edge_event(frigate_event(id="a/b c"), "site-01", "box-07")

        self.assertTrue(payload.crop_url.startswith("/api/events/a%2Fb%20c/"))

    def test_rejects_unknown_and_invalid_fields(self) -> None:
        fields = build_edge_event(frigate_event(), "site-01", "box-07").model_dump()

        for change in (
            {"extra": 1},
            {"score": 1.2},
            {"priority": "HIGH"},
            {"site_id": ""},
            {"timestamp_utc": "2026-12-07T05:34:26.123+00:00"},
            {"timestamp_utc": "2026-12-07T05:34:26Z"},
        ):
            with self.subTest(change), self.assertRaises(ValidationError):
                EdgeEventPayload(**{**fields, **change})

    def test_missing_event_field(self) -> None:
        event = frigate_event()
        del event["start_time"]

        with self.assertRaises(KeyError):
            build_edge_event(event, "site-01", "box-07")


class TestUtcTimestamp(unittest.TestCase):
    def test_formats_as_utc_with_z(self) -> None:
        self.assertEqual(to_utc_timestamp(0), "1970-01-01T00:00:00.000Z")
        self.assertEqual(to_utc_timestamp(START_TIME), "2026-12-07T05:34:26.123Z")

    def test_ignores_local_timezone(self) -> None:
        if not hasattr(time, "tzset"):
            self.skipTest("time.tzset is not available on this platform")

        original = os.environ.get("TZ")

        try:
            for zone in ("Asia/Kolkata", "America/Los_Angeles", "UTC"):
                os.environ["TZ"] = zone
                time.tzset()

                with self.subTest(zone):
                    self.assertEqual(
                        to_utc_timestamp(START_TIME), "2026-12-07T05:34:26.123Z"
                    )
        finally:
            if original is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original

            time.tzset()

    def test_rounds_down_to_milliseconds(self) -> None:
        self.assertEqual(to_utc_timestamp(1.9999), "1970-01-01T00:00:01.999Z")


class TestPriority(unittest.TestCase):
    def test_critical_zones(self) -> None:
        for zone in (
            "intrusion",
            "backyard_intrusion",
            "Intrusion Zone",
            "line_crossing",
            "line-crossing-gate",
            "LineCrossing",
            "fire",
            "fire_zone_kitchen",
        ):
            with self.subTest(zone):
                self.assertEqual(classify_priority([zone]), "CRITICAL")

    def test_normal_zones(self) -> None:
        for zone in (
            "driveway",
            "fireplace",
            "crossing",
            "line",
            "pipeline_crossing",
            "intrusions_log",
        ):
            with self.subTest(zone):
                self.assertEqual(classify_priority([zone]), "NORMAL")

    def test_any_critical_zone_makes_event_critical(self) -> None:
        payload = build_edge_event(
            frigate_event(entered_zones=["driveway", "perimeter_intrusion"]),
            "site-01",
            "box-07",
        )

        self.assertEqual(payload.priority, "CRITICAL")


if __name__ == "__main__":
    unittest.main()
