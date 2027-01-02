"""Zone alerts: stored, returned by the API, and broadcast."""

import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app, format_zone_message  # noqa: E402
from store import LogStore  # noqa: E402

START = 1_797_000_000.0


@pytest.fixture
def store() -> Any:
    log_store = LogStore(":memory:")
    yield log_store
    log_store.close()


@pytest.fixture
def client(store: LogStore) -> Any:
    # a body embedding for every person, so that each one is given an id
    app = create_app(
        store,
        start_mqtt=False,
        embed_person=lambda entry: np.asarray([1.0, 0.0], dtype=np.float32),
    )
    with TestClient(app) as test_client:
        yield test_client


def message(kind: str, label: str, event_id: str = "event-1", **fields: Any) -> str:
    after = {
        "id": event_id,
        "label": label,
        "camera": "gate",
        "start_time": START,
        "end_time": START + 8 if kind == "end" else None,
        "frame_time": START + 4,
        "has_snapshot": False,
        "false_positive": False,
        "entered_zones": [],
        "current_zones": [],
        **fields,
    }
    return json.dumps({"type": kind, "before": after, "after": after})


def logs(client: TestClient, **params: str) -> list[dict[str, Any]]:
    return client.get("/api/analytics/logs", params=params).json()["logs"]


@pytest.mark.parametrize(
    ("label", "zone", "alert"),
    [
        ("person", "restricted_area", "Person entered Restricted Area"),
        ("dog", "back_yard", "Dog entered Back Yard"),
        ("cat", "back_yard", "Cat entered Back Yard"),
        ("car", "gate_zone", "Vehicle entered Gate Zone"),
        ("motorcycle", "gate_zone", "Vehicle entered Gate Zone"),
        ("bus", "gate_zone", "Vehicle entered Gate Zone"),
        ("truck", "gate_zone", "Vehicle entered Gate Zone"),
    ],
)
def test_entering_a_zone_alerts_at_once(
    client: TestClient, label: str, zone: str, alert: str
) -> None:
    service = client.app.state.service

    with client.websocket_connect("/ws/alerts") as socket:
        assert socket.receive_json() == {"type": "connected"}
        service.ingest(message("update", label, entered_zones=[zone]))
        sent = socket.receive_json()

    assert sent["type"] == "zone_alert"
    assert sent["message"] == alert
    assert sent["zones"] == [zone]
    [entry] = logs(client, category="zone")
    assert entry["message"] == alert
    assert entry["zones"] == [zone]
    assert entry["label"] == label
    assert entry["started_at_utc"].endswith("Z")


@pytest.mark.parametrize("label", ["person", "dog"])
def test_the_finished_event_keeps_its_zones(client: TestClient, label: str) -> None:
    service = client.app.state.service
    service.ingest(message("update", label, entered_zones=["yard"]))

    with client.websocket_connect("/ws/alerts") as socket:
        socket.receive_json()
        service.ingest(message("end", label, entered_zones=["yard", "porch"]))
        sent = [socket.receive_json(), socket.receive_json()]

    # every alert carries zones: the finished event, and the zone it entered last
    by_type = {alert["type"]: alert for alert in sent}
    assert by_type["log"]["zones"] == ["yard", "porch"]
    assert by_type["log"]["entry"]["zones"] == ["yard", "porch"]
    assert by_type["zone_alert"]["zones"] == ["porch"]
    [event] = [row for row in logs(client) if row["event_id"] == "event-1"]
    assert event["category"] == ("person" if label == "person" else "animal")
    assert event["zones"] == ["yard", "porch"]
    assert len(logs(client, category="zone")) == 2


def test_a_person_is_named_once_they_are_known(client: TestClient) -> None:
    service = client.app.state.service
    service.ingest(message("update", "person", entered_zones=["restricted_area"]))
    assert logs(client)[0]["message"] == "Person entered Restricted Area"

    service.ingest(message("end", "person", entered_zones=["restricted_area"]))

    [zone] = logs(client, category="zone")
    assert zone["message"] == "Person #P-001 entered Restricted Area"
    assert json.loads(zone["metadata_json"])["person_id"] == "P-001"
    person = client.get("/api/analytics/persons/P-001/sightings").json()
    assert person["sightings"][0]["zones"] == ["restricted_area"]
    timeline = client.get("/api/analytics/persons/P-001/timeline").json()
    assert timeline["sightings"][0]["zones"] == ["restricted_area"]


def test_each_zone_is_alerted_once_per_event(client: TestClient) -> None:
    service = client.app.state.service
    for _ in range(3):
        service.ingest(message("update", "car", current_zones=["gate"]))
    service.ingest(
        message("update", "car", entered_zones=["gate"], current_zones=["drive"])
    )
    service.ingest(message("end", "car", entered_zones=["gate", "drive"]))

    assert sorted(row["message"] for row in logs(client)) == [
        "Vehicle entered Drive",
        "Vehicle entered Gate",
    ]


def test_an_object_new_in_a_zone_alerts(client: TestClient) -> None:
    client.app.state.service.ingest(message("new", "truck", current_zones=["gate"]))

    assert [row["message"] for row in logs(client)] == ["Vehicle entered Gate"]


@pytest.mark.parametrize(
    ("label", "fields"),
    [
        ("person", {}),
        ("package", {"entered_zones": ["gate"]}),
        ("car", {"entered_zones": ["gate"], "false_positive": True}),
        ("car", {"entered_zones": None, "current_zones": None}),
    ],
)
def test_no_zone_no_alert(
    client: TestClient, label: str, fields: dict[str, Any]
) -> None:
    client.app.state.service.ingest(message("update", label, **fields))

    assert logs(client, category="zone") == []


def test_an_older_database_gains_the_zones_column(tmp_path: Path) -> None:
    path = tmp_path / "analytics.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE event_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "event_id TEXT NOT NULL UNIQUE, category TEXT NOT NULL, camera TEXT NOT NULL, "
        "label TEXT NOT NULL, message TEXT NOT NULL, started_at_utc TEXT NOT NULL, "
        "ended_at_utc TEXT NOT NULL, snapshot_url TEXT, "
        "metadata_json TEXT NOT NULL DEFAULT '{}')"
    )
    old.execute(
        "INSERT INTO event_logs (event_id, category, camera, label, message, "
        "started_at_utc, ended_at_utc) VALUES ('old', 'person', 'gate', 'person', "
        "'Person detected', '2026-12-01T10:00:00.000Z', '2026-12-01T10:00:05.000Z')"
    )
    old.commit()
    old.close()

    store = LogStore(path)

    [row] = store.query()
    assert (row["event_id"], row["zones"]) == ("old", [])
    assert store.zones_for(["old", "unknown"]) == {"old": [], "unknown": []}
    store.close()


def test_the_message_names_the_subject_and_zone() -> None:
    assert format_zone_message("person", "loading_bay", "P-004") == (
        "Person #P-004 entered Loading Bay"
    )
    assert format_zone_message("car", "gate_zone") == "Vehicle entered Gate Zone"
