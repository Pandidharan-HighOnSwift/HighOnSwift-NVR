"""Tests for the analytics engine: log formatting, storage, API and alerts."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app  # noqa: E402
from formatter import (  # noqa: E402
    ANIMAL_LABELS,
    format_animal_message,
    format_event_message,
    format_person_message,
    get_display_tz,
)
from store import LogStore  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")


def epoch(*args: int) -> float:
    return datetime(*args, tzinfo=UTC).timestamp()


def end_message(
    event_id: str,
    label: str = "person",
    camera: str = "front_door",
    start: float | None = None,
    end: float | None = None,
    msg_type: str = "end",
    zones: tuple[str, ...] = ("porch",),
) -> str:
    start = start if start is not None else epoch(2026, 12, 9, 8, 30, 0)
    end = end if end is not None else start + 75
    return json.dumps(
        {
            "type": msg_type,
            "before": {},
            "after": {
                "id": event_id,
                "camera": camera,
                "label": label,
                "start_time": start,
                "end_time": end,
                "top_score": 0.91,
                "entered_zones": list(zones),
                "has_snapshot": True,
            },
        }
    )


@pytest.fixture
def store():
    log_store = LogStore(":memory:")
    yield log_store
    log_store.close()


@pytest.fixture
def client(store):
    app = create_app(store, start_mqtt=False)
    with TestClient(app) as test_client:
        yield test_client


# formatting


def test_person_message_is_exact():
    start = epoch(2026, 12, 9, 8, 30, 0)  # 14:00:00 IST
    message = format_person_message("front_door", start, start + 75, IST)
    assert message == (
        "Person detected at front_door from 14:00:00 to 14:01:15 on 09 Dec 2026"
    )


@pytest.mark.parametrize("label", sorted(ANIMAL_LABELS))
def test_animal_message_is_exact_for_every_animal(label):
    start = epoch(2026, 1, 5, 20, 15, 5)  # 01:45:05 IST on 06 Jan
    message = format_animal_message(label, "backyard", start, start + 3600, IST)
    assert message == (
        f"Animal ({label}) detected at backyard "
        "from 01:45:05 to 02:45:05 on 06 Jan 2026"
    )


def test_date_is_the_start_date_in_local_time():
    # 18:30 UTC is already the next day in Kolkata
    start = epoch(2026, 12, 9, 18, 30, 0)
    message = format_person_message("gate", start, start + 10, IST)
    assert message.endswith("from 00:00:00 to 00:00:10 on 10 Dec 2026")


def test_time_window_follows_the_requested_timezone():
    start = epoch(2026, 12, 9, 8, 30, 0)
    message = format_person_message("gate", start, start + 60, ZoneInfo("UTC"))
    assert message.endswith("from 08:30:00 to 08:31:00 on 09 Dec 2026")


def test_display_timezone_defaults_to_kolkata_and_follows_tz(monkeypatch):
    monkeypatch.delenv("TZ", raising=False)
    assert str(get_display_tz()) == "Asia/Kolkata"
    monkeypatch.setenv("TZ", "UTC")
    assert str(get_display_tz()) == "UTC"


def test_event_message_skips_labels_that_are_not_logged():
    start = epoch(2026, 12, 9, 8, 30, 0)
    assert format_event_message("car", "driveway", start, start + 5, IST) is None
    assert format_event_message("Person", "driveway", start, start + 5, IST)


# storage


def entry(event_id: str, category: str, camera: str, started: str) -> dict:
    return {
        "event_id": event_id,
        "category": category,
        "camera": camera,
        "label": "person" if category == "person" else "dog",
        "message": f"message {event_id}",
        "started_at_utc": started,
        "ended_at_utc": started,
    }


def test_store_persists_in_wal_mode_and_survives_reopening(tmp_path):
    path = tmp_path / "analytics.db"
    first = LogStore(path)
    assert first.journal_mode() == "wal"
    added = first.add(
        **entry("e1", "person", "front", "2026-12-09T08:30:00.000Z"),
        snapshot_url="/api/events/e1/snapshot.jpg",
        metadata_json='{"score": 0.9}',
    )
    first.close()

    second = LogStore(path)
    rows = second.query()
    second.close()
    assert rows == [added]
    assert rows[0]["snapshot_url"] == "/api/events/e1/snapshot.jpg"
    assert rows[0]["metadata_json"] == '{"score": 0.9}'


def test_store_ignores_an_event_logged_twice(store):
    row = entry("e1", "person", "front", "2026-12-09T08:30:00.000Z")
    assert store.add(**row) is not None
    assert store.add(**row) is None
    assert len(store.query()) == 1


def test_store_filters_by_category_and_camera(store):
    store.add(**entry("e1", "person", "front", "2026-12-09T08:00:00.000Z"))
    store.add(**entry("e2", "animal", "front", "2026-12-09T09:00:00.000Z"))
    store.add(**entry("e3", "person", "back", "2026-12-09T10:00:00.000Z"))

    assert [r["event_id"] for r in store.query()] == ["e3", "e2", "e1"]
    assert [r["event_id"] for r in store.query(category="person")] == ["e3", "e1"]
    assert [r["event_id"] for r in store.query(camera="front")] == ["e2", "e1"]
    both = store.query(category="person", camera="front")
    assert [r["event_id"] for r in both] == ["e1"]
    assert store.query(category="animal", camera="back") == []
    assert [r["event_id"] for r in store.query(limit=1, offset=1)] == ["e2"]


# API


def test_health(client):
    response = client.get("/api/analytics/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "mqtt_connected": False}


def test_logs_endpoint_returns_and_filters_ingested_events(client):
    service = client.app.state.service
    service.ingest(end_message("p1", "person", "front_door"))
    service.ingest(
        end_message("a1", "dog", "backyard", start=epoch(2026, 12, 9, 9, 0, 0))
    )

    logs = client.get("/api/analytics/logs").json()["logs"]
    detections = [log for log in logs if log["category"] != "zone"]
    assert [log["event_id"] for log in detections] == ["a1", "p1"]
    assert {log["event_id"] for log in logs if log["category"] == "zone"} == {
        "a1:zone:porch",
        "p1:zone:porch",
    }
    person = detections[1]
    assert person["category"] == "person"
    assert person["started_at_utc"] == "2026-12-09T08:30:00.000Z"
    assert person["ended_at_utc"] == "2026-12-09T08:31:15.000Z"
    assert person["snapshot_url"] == "/api/events/p1/snapshot.jpg"
    assert json.loads(person["metadata_json"]) == {"score": 0.91}
    assert person["zones"] == ["porch"]
    assert person["message"] == (
        "Person detected at front_door from 14:00:00 to 14:01:15 on 09 Dec 2026"
    )

    animals = client.get("/api/analytics/logs", params={"category": "animal"})
    assert [log["event_id"] for log in animals.json()["logs"]] == ["a1"]
    cameras = client.get("/api/analytics/logs", params={"camera": "front_door"})
    assert {log["event_id"] for log in cameras.json()["logs"]} == {
        "p1",
        "p1:zone:porch",
    }


def test_logs_endpoint_rejects_an_unknown_category(client):
    response = client.get("/api/analytics/logs", params={"category": "car"})
    assert response.status_code == 422


def test_ingest_skips_unfinished_unlogged_and_malformed_events(client):
    service = client.app.state.service
    assert service.ingest(end_message("n1", msg_type="new", zones=())) is None
    assert service.ingest(end_message("u1", msg_type="update", zones=())) is None
    assert service.ingest(end_message("c1", label="car", zones=())) is None
    assert service.ingest("not json") is None
    assert service.ingest(json.dumps({"type": "end", "after": {}})) is None
    assert client.get("/api/analytics/logs").json() == {"logs": []}


# alerts


def test_websocket_receives_new_log_entries(client):
    with client.websocket_connect("/ws/alerts") as websocket:
        # the hello means this client is registered for every later entry
        assert websocket.receive_json() == {"type": "connected"}

        service = client.app.state.service
        person = end_message("p1", "person", "front_door", zones=())
        service.ingest(person)
        # a repeat of the same event is not broadcast again
        assert service.ingest(person) is None
        service.ingest(end_message("a1", "cat", "garage", zones=()))

        first = websocket.receive_json()
        second = websocket.receive_json()

    assert first["type"] == "log"
    assert first["entry"]["event_id"] == "p1"
    assert first["entry"]["message"].startswith("Person detected at front_door")
    assert second["entry"]["event_id"] == "a1"
    assert second["entry"]["message"].startswith("Animal (cat) detected at garage")
