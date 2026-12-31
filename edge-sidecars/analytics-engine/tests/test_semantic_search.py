"""Semantic search: the vector store, the worker calls, indexing and the API."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app, match_pct  # noqa: E402
from remote_client import RemoteInferenceClient  # noqa: E402
from store import LogStore  # noqa: E402

MODEL = "google/siglip2-base-patch16-224"


def unit(*values: float) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def at(cosine: float) -> np.ndarray:
    """A unit vector with this cosine similarity to (1, 0, 0)."""
    return unit(cosine, float(np.sqrt(1.0 - cosine**2)), 0.0)


QUERY = unit(1.0, 0.0, 0.0)


@pytest.fixture
def store() -> Any:
    log_store = LogStore(":memory:")
    yield log_store
    log_store.close()


def save(store: LogStore, event_id: str, vector: Any, **fields: Any) -> None:
    store.save_embedding(
        event_id=event_id,
        camera=fields.pop("camera", "cam1"),
        label=fields.pop("label", "person"),
        timestamp_utc=fields.pop("timestamp_utc", "2026-12-09T12:00:00.000Z"),
        model=fields.pop("model", MODEL),
        embedding=vector,
        **fields,
    )


def add_sighting(store: LogStore, person_id: str, event_id: str, time: str) -> None:
    store.add_sighting(
        person_id=person_id,
        camera="cam1",
        event_id=event_id,
        seen_at_utc=f"2026-12-09T{time}:00.000Z",
        embedding_blob=unit(1.0, 0.0).tobytes(),
        matched_by="reid",
    )


def three_sightings(store: LogStore) -> str:
    """A person at 12:00, 09:30 and 15:15, stored out of order."""
    person_id = store.create_person("2026-12-09T09:30:00.000Z", "cam1")
    add_sighting(store, person_id, "noon", "12:00")
    add_sighting(store, person_id, "morning", "09:30")
    add_sighting(store, person_id, "afternoon", "15:15")
    return person_id


def client_for(
    store: LogStore,
    handler: Any,
    get_crop: Any = lambda event_id: b"jpeg",
) -> TestClient:
    remote = RemoteInferenceClient(
        "https://worker.example", transport=httpx.MockTransport(handler)
    )
    app = create_app(store, start_mqtt=False, remote=remote, get_crop=get_crop)
    return TestClient(app)


def embedding_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200, json={"embedding": QUERY.tolist(), "dim": 3, "model": MODEL}
    )


def test_search_ranks_the_best_match_first(store: LogStore) -> None:
    save(store, "weak", at(0.2))
    save(store, "exact", QUERY)
    save(store, "close", at(0.8))
    save(store, "unrelated", at(0.01))

    matches = store.search_embeddings(QUERY)

    assert [m["event_id"] for m in matches] == ["exact", "close", "weak"]
    scores = [m["score"] for m in matches]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == pytest.approx(1.0, abs=1e-6)
    assert [m["event_id"] for m in store.search_embeddings(QUERY, limit=2)] == [
        "exact",
        "close",
    ]


def test_search_filters_by_camera_label_model_and_score(store: LogStore) -> None:
    save(store, "person", at(0.9))
    save(store, "car", at(0.8), label="car", camera="cam2")
    save(store, "other-model", QUERY, model="google/siglip-base-patch16-224")
    save(store, "other-size", unit(1.0, 0.0))

    def found(**options: Any) -> list[str]:
        return [
            m["event_id"]
            for m in store.search_embeddings(QUERY, model=MODEL, **options)
        ]

    assert found() == ["person", "car"]
    assert found(camera="cam2") == ["car"]
    assert found(label="person") == ["person"]
    assert found(min_score=0.85) == ["person"]


def test_saving_an_event_again_replaces_it(store: LogStore) -> None:
    save(store, "event", at(0.2), person_id="P-001")
    save(store, "event", at(0.9))

    matches = store.search_embeddings(QUERY)

    assert len(matches) == 1
    assert matches[0]["score"] == pytest.approx(0.9, abs=1e-6)
    # a save that does not know the person keeps the one already stored
    assert matches[0]["person_id"] == "P-001"


@pytest.mark.parametrize("embedded_first", [True, False])
def test_the_person_is_recorded_in_either_order(
    store: LogStore, embedded_first: bool
) -> None:
    person_id = store.create_person("2026-12-09T12:00:00.000Z", "cam1")
    if embedded_first:
        save(store, "event", QUERY)
    add_sighting(store, person_id, "event", "12:00")
    if not embedded_first:
        save(store, "event", QUERY)

    assert store.search_embeddings(QUERY)[0]["person_id"] == person_id


def test_empty_store_and_empty_query_find_nothing(store: LogStore) -> None:
    assert store.search_embeddings(QUERY) == []
    save(store, "event", QUERY)
    assert store.search_embeddings([]) == []
    assert store.search_embeddings([0.0, 0.0, 0.0]) == []
    with pytest.raises(ValueError):
        save(store, "zero", [0.0, 0.0, 0.0])


def test_timeline_is_oldest_first_around_the_anchor(store: LogStore) -> None:
    person_id = three_sightings(store)
    client = client_for(store, embedding_reply)

    response = client.get(
        f"/api/analytics/persons/{person_id}/timeline",
        params={"anchor_event_id": "noon"},
    )

    assert response.status_code == 200
    sightings = response.json()["sightings"]
    assert [s["event_id"] for s in sightings] == ["morning", "noon", "afternoon"]
    assert [s["position"] for s in sightings] == ["before", "selected", "after"]
    assert [s["is_selected"] for s in sightings] == [False, True, False]
    assert sightings[1]["match_source"] == "Re-ID"
    assert sightings[1]["snapshot_url"] == "/api/events/noon/snapshot.jpg"
    assert sightings[1]["clip_url"] == "/api/events/noon/clip.mp4"
    assert all(s["timestamp_utc"].endswith("Z") for s in sightings)


def test_timeline_names_face_matches_and_rejects_strangers(store: LogStore) -> None:
    person_id = store.create_person("2026-12-09T10:00:00.000Z", "cam1")
    store.add_sighting(
        person_id=person_id,
        camera="cam1",
        event_id="face-only",
        seen_at_utc="2026-12-09T10:00:00.000Z",
        embedding_blob=b"",
        matched_by="new",
    )
    client = client_for(store, embedding_reply)
    url = f"/api/analytics/persons/{person_id}/timeline"

    body = client.get(url).json()

    assert body["sightings"][0]["match_source"] == "Face"
    assert body["sightings"][0]["position"] is None
    assert client.get(url, params={"anchor_event_id": "no"}).status_code == 404
    assert client.get("/api/analytics/persons/P-999/timeline").status_code == 404


def test_search_endpoint(store: LogStore) -> None:
    sent: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/infer/embed-text"
        sent.append(json.loads(request.content))
        return embedding_reply(request)

    save(store, "close", at(0.06))
    save(store, "exact", at(0.3))
    client = client_for(store, handler)

    body = client.get(
        "/api/analytics/semantic/search", params={"q": "a guy in red T-shirt"}
    ).json()

    assert sent == [{"query": "a guy in red T-shirt"}]
    assert [r["event_id"] for r in body["results"]] == ["exact", "close"]
    assert [r["match_pct"] for r in body["results"]] == [100, 40]
    assert body["results"][0]["clip_url"] == "/api/events/exact/clip.mp4"
    assert match_pct(-0.1) == 0


def test_search_within_the_events_a_filter_kept(store: LogStore) -> None:
    save(store, "best", QUERY)
    save(store, "kept", at(0.8))
    save(store, "kept-weaker", at(0.5))
    client = client_for(store, embedding_reply)
    url = "/api/analytics/semantic/search"

    def found(event_ids: list[str], **body: Any) -> list[str]:
        response = client.post(
            url, json={"q": "a red car", "event_ids": event_ids, **body}
        )
        assert response.status_code == 200
        return [r["event_id"] for r in response.json()["results"]]

    wanted = ["kept-weaker", "kept", "never-indexed"]
    assert found(wanted) == ["kept", "kept-weaker"]
    assert found(wanted, limit=1) == ["kept"]
    # a filter that kept nothing must not fall back to searching everything
    assert found([]) == []
    assert client.post(url, json={"q": "a red car"}).status_code == 422
    blank = client.post(url, json={"q": "  ", "event_ids": ["best"]})
    assert blank.status_code == 400


def test_search_endpoint_rejects_an_empty_query(store: LogStore) -> None:
    client = client_for(store, embedding_reply)
    url = "/api/analytics/semantic/search"

    assert client.get(url).status_code == 422
    assert client.get(url, params={"q": ""}).status_code == 422
    assert client.get(url, params={"q": "   "}).status_code == 400


def test_search_endpoint_without_a_worker(store: LogStore) -> None:
    client = client_for(store, lambda request: httpx.Response(503))

    response = client.get("/api/analytics/semantic/search", params={"q": "a car"})

    assert response.status_code == 503


def test_backfill_indexes_each_event_once(store: LogStore) -> None:
    for event_id in ("seen", "seen:face_hidden", "gone"):
        store.add(
            event_id=event_id,
            category="person",
            camera="cam1",
            label="person",
            message="",
            started_at_utc="2026-12-09T12:00:00.000Z",
            ended_at_utc="2026-12-09T12:00:05.000Z",
        )
    client = client_for(
        store,
        embedding_reply,
        get_crop=lambda event_id: b"jpeg" if event_id == "seen" else None,
    )
    url = "/api/analytics/semantic/backfill"

    first = client.post(url).json()
    second = client.post(url).json()

    assert first == {"indexed": 1, "no_snapshot": 1, "failed": 0, "remaining": 1}
    assert second == {"indexed": 0, "no_snapshot": 1, "failed": 0, "remaining": 1}
    assert [m["event_id"] for m in store.search_embeddings(QUERY)] == ["seen"]


def message(kind: str, seconds: float) -> str:
    start = datetime(2026, 12, 9, 12, tzinfo=UTC).timestamp()
    after = {
        "id": "walker",
        "label": "person",
        "camera": "cam1",
        "start_time": start,
        "frame_time": start + seconds,
        "end_time": start + seconds if kind == "end" else None,
        "has_snapshot": True,
    }
    return json.dumps({"type": kind, "after": after})


def test_a_live_event_is_embedded_once(store: LogStore) -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/infer/embed-image":
            return embedding_reply(request)
        return httpx.Response(503)

    client = client_for(store, handler)
    service = client.app.state.service

    # too early, then the first good snapshot, then more updates and the end
    for kind, seconds in (
        ("update", 0.5),
        ("update", 3.0),
        ("update", 3.2),
        ("update", 4.0),
        ("end", 6.0),
    ):
        service.ingest(message(kind, seconds))
    service.indexer.wait()

    assert paths.count("/infer/embed-image") == 1
    matches = store.search_embeddings(QUERY)
    assert [m["event_id"] for m in matches] == ["walker"]
    assert matches[0]["timestamp_utc"] == "2026-12-09T12:00:00.000Z"
    service.indexer.close()
