"""Tests for cross-camera Re-ID, using synthetic embeddings (no model needed)."""

import io
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app  # noqa: E402
from reid import (  # noqa: E402
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_MINUTES,
    CrossCameraMatcher,
    OSNetEmbedder,
    cosine_similarity,
    describe_journey,
    l2_normalize,
)
from store import LogStore  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
DIMENSIONS = 64


def unit_vector(seed: int) -> np.ndarray:
    return l2_normalize(np.random.default_rng(seed).normal(size=DIMENSIONS))


def same_person(base: np.ndarray, seed: int) -> np.ndarray:
    """A slightly different view of the same person: a nearby unit vector."""
    noise = np.random.default_rng(seed).normal(size=DIMENSIONS)
    return l2_normalize(base + 0.1 * l2_normalize(noise))


def utc(*args: int) -> str:
    moment = datetime(*args, tzinfo=UTC)
    return moment.isoformat(timespec="milliseconds").removesuffix("+00:00") + "Z"


@pytest.fixture
def store():
    log_store = LogStore(":memory:")
    yield log_store
    log_store.close()


@pytest.fixture
def matcher(store):
    return CrossCameraMatcher(store)


# the synthetic vectors really are what the tests say they are


def test_synthetic_embeddings_are_unit_norm_and_separated():
    base = unit_vector(1)
    assert np.linalg.norm(base) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(base, same_person(base, 2)) > 0.9
    assert abs(cosine_similarity(base, unit_vector(3))) < DEFAULT_THRESHOLD


def test_defaults_are_30_minutes_and_065():
    assert DEFAULT_WINDOW_MINUTES == 30
    assert DEFAULT_THRESHOLD == 0.65


# matching


def test_same_person_on_two_cameras_shares_an_id_and_has_a_two_hop_journey(
    store, matcher
):
    base = unit_vector(1)
    first = matcher.observe(
        base, camera="cam1", event_id="e1", seen_at_utc=utc(2026, 12, 9, 4, 44, 2)
    )
    second = matcher.observe(
        same_person(base, 2),
        camera="cam2",
        event_id="e2",
        seen_at_utc=utc(2026, 12, 9, 4, 45, 18),
        snapshot_url="/api/events/e2/snapshot.jpg",
    )

    assert first.person_id == "P-001"
    assert first.is_new and not first.cross_camera
    assert second.person_id == "P-001"
    assert not second.is_new
    assert second.previous_camera == "cam1"
    assert second.cross_camera
    assert second.similarity > 0.9

    journey = store.journeys()
    assert len(journey) == 1
    described = describe_journey(
        "P-001", journey[0]["sightings"], tz=IST
    )  # 04:44:02Z is 10:14:02 in Kolkata
    assert [hop["camera"] for hop in described["hops"]] == ["cam1", "cam2"]
    assert described["summary"] == ("Person #P-001: cam1 (10:14:02) → cam2 (10:15:18)")
    assert described["last_seen_at_utc"] == utc(2026, 12, 9, 4, 45, 18)


def test_distinct_people_get_separate_ids(store, matcher):
    first = matcher.observe(
        unit_vector(1),
        camera="cam1",
        event_id="e1",
        seen_at_utc=utc(2026, 12, 9, 4, 0, 0),
    )
    second = matcher.observe(
        unit_vector(3),
        camera="cam2",
        event_id="e2",
        seen_at_utc=utc(2026, 12, 9, 4, 1, 0),
    )

    assert (first.person_id, second.person_id) == ("P-001", "P-002")
    assert second.is_new and not second.cross_camera
    assert store.journeys() == []


def test_sightings_outside_the_window_do_not_merge(store, matcher):
    base = unit_vector(1)
    matcher.observe(
        base, camera="cam1", event_id="e1", seen_at_utc=utc(2026, 12, 9, 4, 0, 0)
    )
    late = matcher.observe(
        base, camera="cam2", event_id="e2", seen_at_utc=utc(2026, 12, 9, 4, 31, 0)
    )

    assert late.person_id == "P-002"
    assert late.is_new and not late.cross_camera
    assert store.journeys() == []


def test_a_sighting_inside_the_window_merges(store, matcher):
    base = unit_vector(1)
    matcher.observe(
        base, camera="cam1", event_id="e1", seen_at_utc=utc(2026, 12, 9, 4, 0, 0)
    )
    inside = matcher.observe(
        base, camera="cam2", event_id="e2", seen_at_utc=utc(2026, 12, 9, 4, 29, 0)
    )
    assert inside.person_id == "P-001"


def test_the_window_is_configurable(store):
    short = CrossCameraMatcher(store, window_minutes=5)
    base = unit_vector(1)
    short.observe(
        base, camera="cam1", event_id="e1", seen_at_utc=utc(2026, 12, 9, 4, 0, 0)
    )
    result = short.observe(
        base, camera="cam2", event_id="e2", seen_at_utc=utc(2026, 12, 9, 4, 6, 0)
    )
    assert result.person_id == "P-002"


@pytest.mark.parametrize(
    ("similarity", "person_id"),
    [(0.60, "P-002"), (0.64, "P-002"), (0.65, "P-001"), (0.70, "P-001")],
)
def test_threshold_decides_between_a_match_and_a_new_person(
    matcher, similarity, person_id
):
    def vector(cosine: float) -> np.ndarray:
        # unit vector with the given cosine similarity to [1, 0, ...]
        padded = np.zeros(DIMENSIONS, dtype=np.float32)
        padded[0] = cosine
        padded[1] = (1 - cosine**2) ** 0.5
        return padded

    matcher.observe(
        vector(1.0), camera="cam1", event_id="e1", seen_at_utc=utc(2026, 12, 9, 4, 0, 0)
    )
    result = matcher.observe(
        vector(similarity),
        camera="cam2",
        event_id="e2",
        seen_at_utc=utc(2026, 12, 9, 4, 1, 0),
    )

    assert result.person_id == person_id


def test_the_best_match_wins_when_several_people_are_close(store, matcher):
    alice, bob = unit_vector(1), unit_vector(3)
    matcher.observe(
        alice, camera="cam1", event_id="a1", seen_at_utc=utc(2026, 12, 9, 4, 0, 0)
    )
    matcher.observe(
        bob, camera="cam1", event_id="b1", seen_at_utc=utc(2026, 12, 9, 4, 1, 0)
    )
    result = matcher.observe(
        same_person(bob, 5),
        camera="cam2",
        event_id="b2",
        seen_at_utc=utc(2026, 12, 9, 4, 2, 0),
    )
    assert result.person_id == "P-002"


def test_the_same_camera_again_is_not_a_cross_camera_hop(store, matcher):
    base = unit_vector(1)
    matcher.observe(
        base, camera="cam1", event_id="e1", seen_at_utc=utc(2026, 12, 9, 4, 0, 0)
    )
    again = matcher.observe(
        base, camera="cam1", event_id="e2", seen_at_utc=utc(2026, 12, 9, 4, 2, 0)
    )

    assert again.person_id == "P-001"
    assert not again.cross_camera
    assert store.journeys() == []
    sightings = store.person_sightings("P-001")
    assert len(sightings) == 2
    # two sightings in a row on one camera are one hop
    assert len(describe_journey("P-001", sightings, tz=IST)["hops"]) == 1


def test_going_back_to_a_camera_is_a_new_hop(store, matcher):
    base = unit_vector(1)
    for index, camera in enumerate(["cam1", "cam2", "cam1"]):
        result = matcher.observe(
            base,
            camera=camera,
            event_id=f"e{index}",
            seen_at_utc=utc(2026, 12, 9, 4, index, 0),
        )
    assert result.cross_camera
    journey = describe_journey("P-001", store.person_sightings("P-001"), tz=IST)
    assert [hop["camera"] for hop in journey["hops"]] == ["cam1", "cam2", "cam1"]


def test_an_event_is_stored_once_and_bad_embeddings_are_skipped(store, matcher):
    kwargs = {"camera": "cam1", "seen_at_utc": utc(2026, 12, 9, 4, 0, 0)}
    assert matcher.observe(unit_vector(1), event_id="e1", **kwargs) is not None
    assert matcher.observe(unit_vector(1), event_id="e1", **kwargs) is None
    assert matcher.observe(np.zeros(DIMENSIONS), event_id="e2", **kwargs) is None
    nan = np.full(DIMENSIONS, np.nan)
    assert matcher.observe(nan, event_id="e3", **kwargs) is None
    assert len(store.person_sightings("P-001")) == 1


def test_identities_and_sightings_persist(tmp_path):
    path = tmp_path / "analytics.db"
    first = LogStore(path)
    CrossCameraMatcher(first).observe(
        unit_vector(1),
        camera="cam1",
        event_id="e1",
        seen_at_utc=utc(2026, 12, 9, 4, 0, 0),
        snapshot_url="/api/events/e1/snapshot.jpg",
    )
    first.close()

    second = LogStore(path)
    result = CrossCameraMatcher(second).observe(
        unit_vector(1),
        camera="cam2",
        event_id="e2",
        seen_at_utc=utc(2026, 12, 9, 4, 5, 0),
    )
    person = second.get_person("P-001")
    second.close()

    assert result.person_id == "P-001"
    assert result.cross_camera
    assert person["last_camera"] == "cam2"
    assert person["created_at_utc"] == utc(2026, 12, 9, 4, 0, 0)


def test_journeys_are_ordered_by_most_recent_activity(store, matcher):
    old, recent = unit_vector(1), unit_vector(3)
    for person, (base, start) in enumerate([(old, 0), (recent, 10)]):
        matcher.observe(
            base,
            camera="cam1",
            event_id=f"a{person}",
            seen_at_utc=utc(2026, 12, 9, 4, start, 0),
        )
        matcher.observe(
            base,
            camera="cam2",
            event_id=f"b{person}",
            seen_at_utc=utc(2026, 12, 9, 4, start + 1, 0),
        )

    journeys = store.journeys()
    assert [j["person_id"] for j in journeys] == ["P-002", "P-001"]
    assert store.journeys(limit=1)[0]["person_id"] == "P-002"
    cutoff = utc(2026, 12, 9, 4, 5, 0)
    assert [j["person_id"] for j in store.journeys(active_since_utc=cutoff)] == [
        "P-002"
    ]


# the embedder


def png(color: tuple[int, int, int], size: tuple[int, int] = (40, 90)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeSession:
    """Stands in for onnxruntime.InferenceSession."""

    class _Input:
        name = "images"

    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self.fed: dict | None = None

    def get_inputs(self):
        return [self._Input()]

    def run(self, names, feeds):
        self.fed = feeds
        return [self.output]


def test_embedder_disables_itself_when_the_weights_are_missing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="analytics-engine.reid"):
        embedder = OSNetEmbedder(tmp_path / "osnet_x0_25.onnx")

    assert not embedder.enabled
    assert embedder.embed(png((10, 20, 30))) is None
    assert "Re-ID is disabled" in caplog.text
    assert "osnet_x0_25.onnx" in caplog.text


def test_embedder_disables_itself_when_the_weights_are_unreadable(tmp_path, caplog):
    broken = tmp_path / "osnet_x0_25.onnx"
    broken.write_bytes(b"not an onnx model")
    with caplog.at_level(logging.WARNING, logger="analytics-engine.reid"):
        embedder = OSNetEmbedder(broken)

    assert not embedder.enabled
    assert "Re-ID is disabled" in caplog.text


def test_preprocess_gives_a_normalized_128x256_rgb_tensor():
    tensor = OSNetEmbedder.preprocess(png((255, 255, 255)))
    assert tensor.shape == (1, 3, 256, 128)
    assert tensor.dtype == np.float32
    # white is (1 - mean) / std in each channel
    expected = [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225]
    assert tensor[0, :, 100, 60] == pytest.approx(expected, abs=1e-4)


def test_embed_returns_a_unit_norm_1d_float32_vector():
    session = FakeSession(np.array([[3.0, 0.0, 4.0]], dtype=np.float32))
    embedder = OSNetEmbedder("unused.onnx", session=session)

    embedding = embedder.embed(png((200, 10, 10)))

    assert embedder.enabled
    assert embedding.shape == (3,)
    assert embedding.dtype == np.float32
    assert embedding == pytest.approx([0.6, 0.0, 0.8])
    assert session.fed["images"].shape == (1, 3, 256, 128)


class FixedBatchSession(FakeSession):
    """An export that only takes 16 images at a time."""

    class _Input:
        name = "images"
        shape = [16, 3, 256, 128]


def test_embed_pads_to_a_models_fixed_batch_size():
    output = np.ones((16, 3), dtype=np.float32)
    output[0] = [3.0, 0.0, 4.0]
    session = FixedBatchSession(output)

    embedding = OSNetEmbedder("unused.onnx", session=session).embed(png((9, 9, 9)))

    assert session.fed["images"].shape == (16, 3, 256, 128)
    # only the first row is the person
    assert embedding == pytest.approx([0.6, 0.0, 0.8])


def test_embed_survives_an_unreadable_image():
    embedder = OSNetEmbedder("unused.onnx", session=FakeSession(np.ones((1, 3))))
    assert embedder.embed(b"not an image") is None


# the app: journeys API and cross_camera alerts


def end_message(event_id: str, camera: str, start: float, label: str = "person") -> str:
    return json.dumps(
        {
            "type": "end",
            "before": {},
            "after": {
                "id": event_id,
                "camera": camera,
                "label": label,
                "start_time": start,
                "end_time": start + 20,
                "top_score": 0.9,
                "entered_zones": [],
                "has_snapshot": True,
            },
        }
    )


@pytest.fixture
def vectors():
    base = unit_vector(1)
    return {
        "p1": base,
        "p2": same_person(base, 2),
        "p3": unit_vector(3),
        "p4": same_person(base, 4),
    }


@pytest.fixture
def client(store, vectors):
    app = create_app(
        store,
        start_mqtt=False,
        embed_person=lambda entry: vectors.get(entry["event_id"]),
    )
    with TestClient(app) as test_client:
        yield test_client


def test_websocket_gets_a_cross_camera_alert_for_a_known_person(client):
    service = client.app.state.service
    start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()

    with client.websocket_connect("/ws/alerts") as websocket:
        assert websocket.receive_json() == {"type": "connected"}

        service.ingest(end_message("p1", "cam1", start))
        assert websocket.receive_json()["entry"]["event_id"] == "p1"

        service.ingest(end_message("p2", "cam2", start + 76))
        # one alert for the returning person, not an ordinary one as well
        alert = websocket.receive_json()
        service.ingest(end_message("d1", "cam3", start + 90, label="dog"))
        assert websocket.receive_json()["entry"]["event_id"] == "d1"

    assert alert["type"] == "cross_camera"
    assert alert["person_id"] == "P-001"
    assert alert["camera"] == "cam2"
    assert alert["previous_camera"] == "cam1"
    assert alert["previous_seen_at_utc"] == utc(2026, 12, 9, 4, 44, 2)
    assert alert["event_id"] == "p2"
    assert alert["similarity"] > 0.9
    assert [hop["camera"] for hop in alert["hops"]] == ["cam1", "cam2"]
    assert alert["summary"].startswith("Person #P-001: cam1 (")
    assert "→ cam2 (" in alert["summary"]
    assert alert["entry"]["category"] == "cross_camera"


def test_a_returning_person_is_logged_as_seen_again(client):
    service = client.app.state.service
    start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()
    service.ingest(end_message("p1", "cam1", start))
    entry = service.ingest(end_message("p2", "cam2", start + 76))

    assert entry["category"] == "cross_camera"
    assert entry["message"].startswith("Person #P-001 seen again at cam2 at ")
    assert ", previously at cam1 at " in entry["message"]
    metadata = json.loads(entry["metadata_json"])
    assert metadata["person_id"] == "P-001"
    assert metadata["previous_camera"] == "cam1"
    assert metadata["previous_snapshot_url"] == "/api/events/p1/snapshot.jpg"
    assert metadata["similarity"] > 0.9
    assert metadata["score"] == 0.9

    def logged(category):
        response = client.get("/api/analytics/logs", params={"category": category})
        return [log["event_id"] for log in response.json()["logs"]]

    assert logged("cross_camera") == ["p2"]
    # still a person
    assert logged("person") == ["p2", "p1"]


def update_message(event_id: str, camera: str, start: float, seconds: float) -> str:
    return json.dumps(
        {
            "type": "update",
            "before": {},
            "after": {
                "id": event_id,
                "camera": camera,
                "label": "person",
                "start_time": start,
                "frame_time": start + seconds,
                "end_time": None,
                "top_score": 0.8,
                "entered_zones": [],
                "has_snapshot": True,
                "snapshot": {"frame_time": start + seconds},
            },
        }
    )


def test_a_known_person_is_announced_while_still_in_view(client):
    service = client.app.state.service
    start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()
    service.ingest(end_message("p1", "cam1", start))

    with client.websocket_connect("/ws/alerts") as websocket:
        websocket.receive_json()
        # too soon to judge
        assert service.ingest(update_message("p2", "cam2", start + 60, 1)) is None
        entry = service.ingest(update_message("p2", "cam2", start + 60, 3))
        alert = websocket.receive_json()
        # announced once, however long they stay
        assert service.ingest(update_message("p2", "cam2", start + 60, 9)) is None
        assert service.ingest(end_message("p2", "cam2", start + 60)) is None
        service.ingest(end_message("d1", "cam3", start + 90, label="dog"))
        assert websocket.receive_json()["entry"]["event_id"] == "d1"

    assert entry["category"] == "cross_camera"
    assert alert["type"] == "cross_camera"
    assert alert["previous_camera"] == "cam1"
    logs = client.get("/api/analytics/logs", params={"category": "person"}).json()
    assert [log["event_id"] for log in logs["logs"]] == ["p2", "p1"]
    # the end of the event fills in when they left
    assert logs["logs"][0]["ended_at_utc"] == utc(2026, 12, 9, 4, 45, 22)


def test_a_stranger_in_view_waits_for_the_event_to_end(client):
    service = client.app.state.service
    start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()
    service.ingest(end_message("p1", "cam1", start))

    assert service.ingest(update_message("p3", "cam2", start + 60, 3)) is None
    entry = service.ingest(end_message("p3", "cam2", start + 60))

    assert entry["category"] == "person"
    assert entry["message"].startswith("Person detected at cam2 from ")


def test_no_alert_for_a_new_person_or_the_same_camera(client):
    service = client.app.state.service
    start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()

    with client.websocket_connect("/ws/alerts") as websocket:
        websocket.receive_json()
        service.ingest(end_message("p1", "cam1", start))
        service.ingest(end_message("p3", "cam2", start + 10))  # someone else
        service.ingest(end_message("p4", "cam1", start + 20))  # p1 again, same camera
        # a car is not a person, so it is logged but never re-identified
        service.ingest(end_message("c1", "cam3", start + 30, label="car"))
        service.ingest(end_message("d1", "cam3", start + 40, label="dog"))
        messages = [websocket.receive_json() for _ in range(4)]

    assert [m["type"] for m in messages] == ["log"] * 4
    assert [m["entry"]["event_id"] for m in messages] == ["p1", "p3", "p4", "d1"]
    assert client.get("/api/analytics/journeys").json() == {"journeys": []}


def test_journeys_endpoint_lists_cross_camera_journeys(client):
    service = client.app.state.service
    start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()
    service.ingest(end_message("p1", "cam1", start))
    service.ingest(end_message("p2", "cam2", start + 76))
    service.ingest(end_message("p3", "cam3", start + 90))

    body = client.get("/api/analytics/journeys").json()

    assert len(body["journeys"]) == 1
    journey = body["journeys"][0]
    assert journey["person_id"] == "P-001"
    assert [hop["camera"] for hop in journey["hops"]] == ["cam1", "cam2"]
    assert journey["hops"][1]["snapshot_url"] == "/api/events/p2/snapshot.jpg"
    assert journey["summary"].startswith("Person #P-001: cam1 (")
    assert journey["last_seen_at_utc"] == utc(2026, 12, 9, 4, 45, 18)


def test_journeys_endpoint_can_limit_to_active_people(client):
    service = client.app.state.service
    old = datetime(2020, 1, 1, 4, 0, 0, tzinfo=UTC).timestamp()
    service.ingest(end_message("p1", "cam1", old))
    service.ingest(end_message("p2", "cam2", old + 60))
    assert len(client.get("/api/analytics/journeys").json()["journeys"]) == 1

    active = client.get("/api/analytics/journeys", params={"active_minutes": 60})
    assert active.json() == {"journeys": []}
    assert client.get("/api/analytics/journeys", params={"limit": 0}).status_code == 422


def test_a_fresh_journey_is_active(store, vectors):
    vectors["f1"] = vectors["p1"]
    vectors["f2"] = vectors["p2"]
    app = create_app(
        store,
        start_mqtt=False,
        embed_person=lambda entry: vectors.get(entry["event_id"]),
    )
    now = time.time()
    with TestClient(app) as client:
        service = client.app.state.service
        service.ingest(end_message("f1", "cam1", now - 120))
        service.ingest(end_message("f2", "cam2", now - 60))
        active = client.get("/api/analytics/journeys", params={"active_minutes": 60})

    assert [j["person_id"] for j in active.json()["journeys"]] == ["P-001"]


def test_a_failing_embedder_never_loses_the_log_entry(store):
    def broken(entry):
        raise RuntimeError("model crashed")

    app = create_app(store, start_mqtt=False, embed_person=broken)
    with TestClient(app) as client:
        start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()
        entry = client.app.state.service.ingest(end_message("p1", "cam1", start))
        logs = client.get("/api/analytics/logs").json()["logs"]

    assert entry is not None
    assert [log["event_id"] for log in logs] == ["p1"]


def test_without_weights_or_an_embedder_reid_stays_off(store, monkeypatch, tmp_path):
    monkeypatch.setenv("REID_MODEL_PATH", str(tmp_path / "missing.onnx"))
    app = create_app(store, start_mqtt=False)
    with TestClient(app) as client:
        service = client.app.state.service
        start = datetime(2026, 12, 9, 4, 44, 2, tzinfo=UTC).timestamp()
        service.ingest(end_message("p1", "cam1", start))
        service.ingest(end_message("p2", "cam2", start + 60))
        assert service.matcher is None
        assert len(client.get("/api/analytics/logs").json()["logs"]) == 2
        assert client.get("/api/analytics/journeys").json() == {"journeys": []}
