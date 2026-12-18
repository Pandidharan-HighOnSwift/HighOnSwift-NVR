"""Hybrid Re-ID: the face first, the body as fallback."""

import json
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import AlertHub, AnalyticsService, create_app  # noqa: E402
from face_matcher import FaceMatch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from formatter import to_utc_timestamp  # noqa: E402
from reid import CrossCameraMatcher  # noqa: E402
from store import LogStore  # noqa: E402

BASE = datetime(2026, 12, 18, 10, 0, 0, tzinfo=UTC).timestamp()
FACE_DIM = 128
BODY_DIM = 512


def at(seconds: float) -> str:
    return to_utc_timestamp(BASE + seconds)


def axis(index: int, dim: int, drift: float = 0.0, towards: int = 1) -> np.ndarray:
    """A unit vector along one axis. Different axes are unrelated (cosine 0).

    drift tilts it a little towards another axis, as a second photo would.
    """
    vector = np.zeros(dim, dtype=np.float32)
    vector[index] = 1.0
    vector[(index + towards) % dim] = drift
    return vector / np.linalg.norm(vector)


def face(index: int, drift: float = 0.0) -> np.ndarray:
    return axis(index, FACE_DIM, drift)


def body(index: int, drift: float = 0.0) -> np.ndarray:
    return axis(index, BODY_DIM, drift)


@pytest.fixture()
def store() -> Any:
    log_store = LogStore(":memory:")
    yield log_store
    log_store.close()


@pytest.fixture()
def matcher(store: LogStore) -> CrossCameraMatcher:
    return CrossCameraMatcher(store)


def see(
    matcher: CrossCameraMatcher,
    event_id: str,
    camera: str,
    seconds: float,
    *,
    body_embedding: np.ndarray | None = None,
    face_embedding: np.ndarray | None = None,
    face_score: float | None = None,
    lasts: float = 5.0,
    **options: Any,
) -> Any:
    return matcher.observe(
        body_embedding,
        camera=camera,
        event_id=event_id,
        seen_at_utc=at(seconds),
        last_seen_at_utc=at(seconds + lasts),
        face_embedding=face_embedding,
        face_score=face_score,
        **options,
    )


def test_clear_face_links_the_same_person_across_cameras_despite_the_body(
    matcher: CrossCameraMatcher,
) -> None:
    # a close-up on one camera, the whole body in other clothes on the other
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.92,
    )
    second = see(
        matcher,
        "e2",
        "gate",
        120,
        body_embedding=body(7),  # nothing like the first body
        face_embedding=face(0, drift=0.1),
        face_score=0.88,
    )

    assert first.matched_by == "new" and first.is_new
    assert second.person_id == first.person_id
    assert second.matched_by == "face"
    assert second.cross_camera and second.returning
    assert second.total_sightings == 2


def test_no_visible_face_falls_back_to_the_body(
    store: LogStore, matcher: CrossCameraMatcher
) -> None:
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
    )
    second = see(matcher, "e2", "gate", 120, body_embedding=body(0, drift=0.1))

    assert second.person_id == first.person_id
    assert second.matched_by == "reid"
    sightings = store.get_person_sightings(first.person_id)
    assert [s["matched_by"] for s in sightings] == ["reid", "new"]


def test_an_unclear_face_falls_back_to_the_body_and_is_not_matched_on(
    matcher: CrossCameraMatcher,
) -> None:
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
    )
    # a blurry face of someone else is ignored, the body decides
    second = see(
        matcher,
        "e2",
        "gate",
        60,
        body_embedding=body(0, drift=0.1),
        face_embedding=face(5),
        face_score=0.4,
    )

    assert second.person_id == first.person_id
    assert second.matched_by == "reid"


def test_a_face_adds_to_a_person_first_seen_by_body_only(
    matcher: CrossCameraMatcher,
) -> None:
    first = see(matcher, "e1", "porch", 0, body_embedding=body(0))
    # now with a face too: no face is stored yet, so the body links them
    second = see(
        matcher,
        "e2",
        "gate",
        60,
        body_embedding=body(0, drift=0.1),
        face_embedding=face(3),
        face_score=0.9,
    )
    # later only the face is seen
    third = see(
        matcher, "e3", "yard", 300, face_embedding=face(3, drift=0.1), face_score=0.9
    )

    assert second.person_id == first.person_id and second.matched_by == "reid"
    assert third.person_id == first.person_id and third.matched_by == "face"


def test_a_clear_face_that_differs_is_not_overruled_by_a_similar_body(
    matcher: CrossCameraMatcher,
) -> None:
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
    )
    # same clothes, another face: someone else
    second = see(
        matcher,
        "e2",
        "gate",
        60,
        body_embedding=body(0, drift=0.05),
        face_embedding=face(9),
        face_score=0.9,
    )

    assert second.person_id != first.person_id
    assert second.matched_by == "new"


def test_faces_are_remembered_for_a_day_but_bodies_for_half_an_hour(
    matcher: CrossCameraMatcher,
) -> None:
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
    )
    three_hours = 3 * 3600
    by_body = see(
        matcher, "e2", "gate", three_hours, body_embedding=body(0, drift=0.05)
    )
    by_face = see(
        matcher,
        "e3",
        "yard",
        three_hours + 600,
        face_embedding=face(0, drift=0.05),
        face_score=0.9,
    )

    assert by_body.person_id != first.person_id
    assert by_face.person_id == first.person_id and by_face.matched_by == "face"


def test_same_camera_repeat_and_cross_camera_link_to_one_person_newest_first(
    store: LogStore, matcher: CrossCameraMatcher
) -> None:
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
    )
    repeat = see(
        matcher,
        "e2",
        "porch",
        600,  # a new track on the same camera, long after the first ended
        face_embedding=face(0, drift=0.1),
        face_score=0.9,
    )
    elsewhere = see(
        matcher,
        "e3",
        "gate",
        900,
        body_embedding=body(0, drift=0.1),
    )
    store.set_display_name(first.person_id, "Asha")

    assert repeat.person_id == first.person_id
    assert repeat.returning and not repeat.cross_camera
    assert elsewhere.person_id == first.person_id and elsewhere.cross_camera
    assert elsewhere.total_sightings == 3

    app = create_app(store, start_mqtt=False, embed_person=lambda entry: None)
    with TestClient(app) as client:
        response = client.get(f"/api/analytics/persons/{first.person_id}/sightings")
    assert response.status_code == 200
    data = response.json()
    assert data["total_sightings"] == 3
    sightings = data["sightings"]
    assert [s["event_id"] for s in sightings] == ["e3", "e2", "e1"]
    assert [s["camera"] for s in sightings] == ["gate", "porch", "porch"]
    assert [s["matched_by"] for s in sightings] == ["reid", "face", "new"]
    assert {s["display_name"] for s in sightings} == {"Asha"}


def test_a_low_quality_face_never_changes_the_stored_face(
    store: LogStore, matcher: CrossCameraMatcher
) -> None:
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
    )
    # linked by the body. The face is kept with its score but is not averaged in
    blurry = see(
        matcher,
        "e2",
        "gate",
        60,
        body_embedding=body(0, drift=0.1),
        face_embedding=face(4),
        face_score=0.5,
    )
    assert blurry.person_id == first.person_id and blurry.matched_by == "reid"
    stored = store.recent_sightings(at(-1))
    assert [row["face_score"] for row in stored] == [0.9, 0.5]
    assert all(row["face_embedding_blob"] for row in stored)

    # a clear face like the blurry one does not match the person...
    stranger = see(matcher, "e3", "yard", 120, face_embedding=face(4), face_score=0.9)
    # ...and one like the first still does
    returning = see(
        matcher,
        "e4",
        "yard",
        400,
        face_embedding=face(0, drift=0.1),
        face_score=0.9,
    )

    assert stranger.person_id != first.person_id
    assert returning.person_id == first.person_id and returning.matched_by == "face"


def test_two_people_on_screen_together_are_never_merged(
    matcher: CrossCameraMatcher,
) -> None:
    first = see(
        matcher,
        "e1",
        "porch",
        0,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
        lasts=30,
    )
    # while the first is still there: the same face and body again, a second person
    second = see(
        matcher,
        "e2",
        "porch",
        2,
        body_embedding=body(0),
        face_embedding=face(0),
        face_score=0.9,
        lasts=10,
    )
    # a body-only look-alike at the same time is not merged either
    third = see(matcher, "e3", "porch", 4, body_embedding=body(0), lasts=10)

    assert first.person_id != second.person_id
    assert third.person_id not in (first.person_id, second.person_id)
    assert second.matched_by == third.matched_by == "new"


def test_an_event_is_stored_once_and_unusable_embeddings_are_skipped(
    matcher: CrossCameraMatcher,
) -> None:
    assert see(matcher, "e1", "porch", 0, body_embedding=body(0)) is not None
    assert see(matcher, "e1", "porch", 0, body_embedding=body(0)) is None
    assert see(matcher, "e2", "porch", 60) is None
    zero = np.zeros(BODY_DIM, dtype=np.float32)
    assert see(matcher, "e3", "porch", 60, body_embedding=zero) is None


def test_returning_only_stores_nothing_for_someone_new(
    store: LogStore, matcher: CrossCameraMatcher
) -> None:
    assert (
        see(matcher, "e1", "porch", 0, body_embedding=body(0), returning_only=True)
        is None
    )
    assert not store.has_sighting("e1")


def test_an_older_database_is_upgraded_without_losing_data(tmp_path: Path) -> None:
    path = tmp_path / "analytics.db"
    old = sqlite3.connect(path)
    old.executescript(
        """
        CREATE TABLE person_identities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT UNIQUE,
            created_at_utc TEXT NOT NULL,
            last_seen_at_utc TEXT NOT NULL,
            last_camera TEXT NOT NULL
        );
        CREATE TABLE person_sightings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            camera TEXT NOT NULL,
            event_id TEXT NOT NULL UNIQUE,
            seen_at_utc TEXT NOT NULL,
            embedding_blob BLOB NOT NULL,
            snapshot_url TEXT,
            ended_at_utc TEXT
        );
        """
    )
    old.execute(
        "INSERT INTO person_identities (person_id, created_at_utc, "
        "last_seen_at_utc, last_camera) VALUES ('P-001', ?, ?, 'porch')",
        (at(0), at(0)),
    )
    old.execute(
        "INSERT INTO person_sightings (person_id, camera, event_id, seen_at_utc, "
        "embedding_blob, ended_at_utc) VALUES ('P-001', 'porch', 'old', ?, ?, ?)",
        (at(0), body(0).tobytes(), at(5)),
    )
    old.commit()
    old.close()

    for _ in range(2):  # opening it again changes nothing
        upgraded = LogStore(path)
        sightings = upgraded.get_person_sightings("P-001")
        person = upgraded.get_person("P-001")
        upgraded.close()
        assert [s["event_id"] for s in sightings] == ["old"]
        assert sightings[0]["matched_by"] is None
        assert sightings[0]["display_name"] is None
        assert person is not None and person["display_name"] is None

    reopened = LogStore(path)
    reopened.set_display_name("P-001", "Asha")
    assert reopened.get_person_sightings("P-001")[0]["display_name"] == "Asha"
    reopened.close()


class FakeRemote:
    """The GPU worker, which sees the same face in every crop it is sent."""

    enabled = True
    available = True

    def __init__(self, embedding: np.ndarray, score: float) -> None:
        self.result = SimpleNamespace(
            embedding=embedding, face_score=score, remote=True, face_detected=True
        )

    def infer_face(self, crop: Any) -> Any:
        return self.result


class FakeEnrolled:
    def profiles(self) -> list[Any]:
        return []  # nobody to announce, only to name

    def match(self, embedding: np.ndarray) -> FaceMatch:
        return FaceMatch("Asha", 0.9)


def frigate_end(event_id: str, camera: str, start: float) -> str:
    return json.dumps(
        {
            "type": "end",
            "after": {
                "id": event_id,
                "label": "person",
                "camera": camera,
                "start_time": BASE + start,
                "end_time": BASE + start + 8,
                "frame_time": BASE + start + 7,
                "has_snapshot": True,
                "top_score": 0.9,
                "entered_zones": [],
            },
        }
    )


def test_a_returning_person_is_announced_with_their_name_and_sighting_count(
    store: LogStore,
) -> None:
    service = AnalyticsService(
        store,
        AlertHub(),
        UTC,
        CrossCameraMatcher(store),
        embed_person=lambda entry: body(0),
        get_image=lambda event_id: np.zeros((20, 10, 3), dtype=np.uint8),
        remote=FakeRemote(face(0), 0.95),  # type: ignore[arg-type]
        face_matcher=FakeEnrolled(),  # type: ignore[arg-type]
    )

    first = service.ingest(frigate_end("e1", "porch", 0))
    same_camera = service.ingest(frigate_end("e2", "porch", 300))
    other_camera = service.ingest(frigate_end("e3", "gate", 600))

    assert first is not None and first["category"] == "person"
    for entry, count, camera in (
        (same_camera, 2, "porch"),
        (other_camera, 3, "gate"),
    ):
        assert entry is not None
        assert entry["category"] == "cross_camera" and entry["camera"] == camera
        metadata = json.loads(entry["metadata_json"])
        assert metadata["person_id"] == "P-001"
        assert metadata["display_name"] == "Asha"
        assert metadata["matched_by"] == "face"
        assert metadata["total_sightings"] == count
