"""Tests for the GPU worker client, its rate limiting and face matching."""

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anpr import PlateReading  # noqa: E402
from app import create_app  # noqa: E402
from face_matcher import (  # noqa: E402
    REFRESH_SEC,
    UNKNOWN,
    EnrolledFaceMatcher,
    as_person_crop,
)
from formatter import format_face_recognized_message  # noqa: E402
from remote_client import (  # noqa: E402
    LOCAL_TIMEOUT_SEC,
    RETRY_AFTER_SEC,
    RemoteInferenceClient,
    TrackGate,
)
from store import LogStore  # noqa: E402

URL = "https://pod-8000.proxy.runpod.net"
START = datetime(2026, 12, 9, 8, 30, 0, tzinfo=UTC).timestamp()  # 14:00 IST
ALICE = [1.0, 0.0, 0.0, 0.0]
BOB = [0.0, 1.0, 0.0, 0.0]
STRANGER = [0.0, 0.0, 1.0, 0.0]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        "TZ",
        "REMOTE_INFERENCE_URL",
        "REMOTE_INFERENCE_API_KEY",
        "LOCAL_WORKER_URL",
        "REMOTE_INFER_COOLDOWN_SEC",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def store():
    log_store = LogStore(":memory:")
    yield log_store
    log_store.close()


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakeWorker:
    """A mocked GPU worker, recording the requests it gets."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.face_embedding: list[float] | None = ALICE
        self.plate: str | None = "TN 09 AB 1234"
        # None, as from a worker that does not say which Re-ID model it runs
        self.reid_model: str | None = None
        self.reid_embedding = [3.0, 4.0]
        self.status = 200
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("unreachable", request=request)
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "no"})
        answers: dict[str, dict[str, Any]] = {
            "/infer/reid": {"embedding": self.reid_embedding, "dim": 2},
            "/infer/face": {
                "face_hidden": self.face_embedding is None,
                "face_detected": self.face_embedding is not None,
                "face_score": 0.9,
                "face_embedding": self.face_embedding,
            },
            "/infer/anpr": {
                "plate": self.plate,
                "raw_text": "TN09AB1234" if self.plate else None,
                "confidence": 0.8,
            },
        }
        if self.reid_model:
            answers["/infer/reid"]["model"] = self.reid_model
        return httpx.Response(200, json=answers[request.url.path])

    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]


def client_for(worker: FakeWorker, **options: Any) -> RemoteInferenceClient:
    return RemoteInferenceClient(
        URL, "secret", transport=httpx.MockTransport(worker), **options
    )


def image(height: int = 200, width: int = 80) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


LOCAL = {
    "local_reid": lambda data: np.array([0.0, 1.0], dtype=np.float32),
    "local_face": lambda crop: [0.7],
    "local_anpr": lambda img: PlateReading("KA 01 CD 5678", "KA01CD5678", 0.5),
}


# the client


def test_remote_calls_send_the_key_and_parse_the_answers():
    worker = FakeWorker()
    client = client_for(worker)

    embedding = client.infer_reid(b"jpeg")
    face = client.infer_face(image(300))
    plate = client.infer_anpr(image())

    assert embedding == pytest.approx([0.6, 0.8])  # normalized
    assert face.remote and face.face_detected and face.face_score == 0.9
    assert face.embedding == pytest.approx(ALICE)
    assert plate.remote
    assert plate.reading == PlateReading("TN 09 AB 1234", "TN09AB1234", 0.8)
    assert worker.paths() == ["/infer/reid", "/infer/face", "/infer/anpr"]
    for request in worker.requests:
        assert request.url.scheme == "https"
        assert request.headers["X-API-Key"] == "secret"
        assert b"image/jpeg" in request.read()
    assert b'name="person_height_px"' in worker.requests[1].read()


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("REMOTE_INFERENCE_URL", f"{URL}/")
    client = RemoteInferenceClient.from_env()

    assert client.enabled and client.base_url == URL
    assert client._workers[0].http.timeout == httpx.Timeout(5.0)


def test_an_answer_without_a_plate_does_not_fall_back():
    worker = FakeWorker()
    worker.plate = None
    plate = client_for(worker, **LOCAL).infer_anpr(image())

    assert plate.remote and plate.reading is None


def assert_answered_locally(client: RemoteInferenceClient) -> None:
    assert client.infer_reid(b"jpeg") == pytest.approx([0.0, 1.0])
    face = client.infer_face(image())
    assert not face.remote and face.face_detected and face.embedding is None
    plate = client.infer_anpr(image())
    assert not plate.remote and plate.reading.plate == "KA 01 CD 5678"


def test_an_unreachable_worker_falls_back_and_is_left_alone_a_while(caplog):
    worker, clock = FakeWorker(), Clock()
    worker.down = True
    client = client_for(worker, clock=clock, **LOCAL)

    with caplog.at_level(logging.WARNING):
        assert_answered_locally(client)

    assert worker.paths() == ["/infer/reid"]  # the others did not wait for it
    assert "using local inference" in caplog.text
    assert client.enabled and not client.available

    worker.down = False
    clock.now += RETRY_AFTER_SEC
    assert client.infer_reid(b"jpeg") == pytest.approx([0.6, 0.8])


def test_a_real_refused_connection_falls_back():
    client = RemoteInferenceClient("http://127.0.0.1:9", **LOCAL)

    assert_answered_locally(client)


@pytest.mark.parametrize("status", [500, 502, 503, 401])
def test_an_error_status_falls_back(status, caplog):
    worker = FakeWorker()
    worker.status = status
    client = client_for(worker, **LOCAL)

    with caplog.at_level(logging.WARNING):
        assert_answered_locally(client)

    assert f"answered {status}" in caplog.text
    # one endpoint failing does not stop the others being tried
    assert len(worker.requests) == 3


def test_without_a_url_everything_is_local(caplog):
    with caplog.at_level(logging.WARNING):
        client = RemoteInferenceClient("", **LOCAL)

    assert not client.enabled and not client.available
    assert "REMOTE_INFERENCE_URL is not set" in caplog.text
    assert_answered_locally(client)


def test_without_any_model_there_is_no_answer():
    client = RemoteInferenceClient(None)

    assert client.infer_reid(b"jpeg") is None
    assert client.infer_face(image()) is None
    assert client.infer_anpr(image()).reading is None


# the worker on this machine, behind the Pod

LOCAL_URL = "http://gpu-worker:8000"


class Workers:
    """A Pod and a local worker behind one mocked transport."""

    def __init__(self) -> None:
        self.pod = FakeWorker()
        self.local = FakeWorker()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        here = request.url.host == "gpu-worker"
        return (self.local if here else self.pod)(request)

    def client(self, url: str | None = URL, **options: Any) -> RemoteInferenceClient:
        return RemoteInferenceClient(
            url,
            "secret",
            fallback_url=LOCAL_URL,
            transport=httpx.MockTransport(self),
            **options,
        )


def test_the_local_worker_is_left_alone_while_the_pod_answers():
    workers = Workers()

    assert workers.client().infer_reid(b"jpeg") == pytest.approx([0.6, 0.8])
    assert workers.local.requests == []


@pytest.mark.parametrize("status", [404, 502, 503])
def test_the_local_worker_takes_over_from_an_inactive_pod(status):
    workers, clock = Workers(), Clock()
    workers.pod.status = status
    client = workers.client(clock=clock)

    for _ in range(3):
        assert client.infer_reid(b"jpeg") == pytest.approx([0.6, 0.8])

    assert len(workers.pod.requests) == 1  # not asked again for a while
    assert len(workers.local.requests) == 3

    workers.pod.status = 200
    clock.now += RETRY_AFTER_SEC
    client.infer_reid(b"jpeg")
    assert len(workers.pod.requests) == 2
    assert len(workers.local.requests) == 3


def test_the_local_worker_takes_over_from_an_unreachable_pod():
    workers, clock = Workers(), Clock()
    workers.pod.down = True
    client = workers.client(clock=clock)

    face = client.infer_face(image(300))
    plate = client.infer_anpr(image())

    assert face.remote and face.embedding == pytest.approx(ALICE)
    assert plate.remote
    assert client.available
    assert workers.pod.paths() == ["/infer/face"]


def test_the_api_key_is_not_sent_to_the_local_worker():
    workers = Workers()
    workers.pod.down = True
    workers.client().infer_reid(b"jpeg")

    assert workers.pod.requests[0].headers["X-API-Key"] == "secret"
    assert "X-API-Key" not in workers.local.requests[0].headers


def test_the_local_worker_alone_is_enough(monkeypatch):
    workers = Workers()
    client = workers.client(None)

    assert client.enabled and client.available
    assert client.infer_reid(b"jpeg") == pytest.approx([0.6, 0.8])
    assert workers.pod.requests == []

    monkeypatch.setenv("LOCAL_WORKER_URL", f"{LOCAL_URL}/")
    assert RemoteInferenceClient.from_env().fallback_url == LOCAL_URL


def test_the_local_worker_gets_longer_to_warm_up():
    pod, local = Workers().client()._workers

    assert pod.http.timeout == httpx.Timeout(5.0)
    assert local.http.timeout == httpx.Timeout(LOCAL_TIMEOUT_SEC)


def test_without_either_worker_the_in_process_models_answer():
    workers = Workers()
    workers.pod.down = workers.local.down = True
    client = workers.client(**LOCAL)

    assert_answered_locally(client)
    assert client.enabled and not client.available


# rate limiting


def test_the_gate_limits_calls_per_track():
    clock = Clock()
    gate = TrackGate(3.0, clock)

    assert gate.ready("face", "a", 1.0)
    assert not gate.ready("face", "a", 2.0)  # cooling down
    assert gate.ready("anpr", "a", 1.0) and gate.ready("face", "b", 1.0)
    assert gate.ready("face", "a", 2.0, final=True)
    gate.seen("face", "a", 2.0)
    clock.now += 3.0
    assert not gate.ready("face", "a", 2.0)  # the same snapshot
    assert gate.ready("face", "a", 3.0)
    gate.done("face", "a")
    clock.now += 100
    assert not gate.ready("face", "a", 4.0, final=True)
    gate.forget("a")
    assert gate.ready("face", "a", 4.0)


def message(
    event_id: str,
    *,
    kind: str = "update",
    label: str = "person",
    camera: str = "gate",
    moment: float = START,
) -> str:
    return json.dumps(
        {
            "type": kind,
            "after": {
                "id": event_id,
                "camera": camera,
                "label": label,
                "start_time": START,
                "end_time": moment if kind == "end" else None,
                "frame_time": moment,
                "has_snapshot": True,
                "snapshot": {"frame_time": moment},
            },
        }
    )


@pytest.fixture
def faces_dir(tmp_path):
    np.save(tmp_path / "Alice.npy", np.array(ALICE, dtype=np.float32))
    return tmp_path


def build_app(store, worker, faces_dir, clock):
    remote = client_for(worker, clock=clock)
    app = create_app(
        store,
        start_mqtt=False,
        embed_person=lambda entry: None,
        remote=remote,
        face_matcher=EnrolledFaceMatcher(remote, faces_dir, clock=clock),
        get_image=lambda event_id: image(),
    )
    app.state.service.gate = TrackGate(3.0, clock)
    return app


def test_a_live_stream_does_not_call_the_worker_on_every_update(store, faces_dir):
    worker, clock = FakeWorker(), Clock()
    worker.face_embedding = STRANGER
    with TestClient(build_app(store, worker, faces_dir, clock)) as client:
        service = client.app.state.service
        for tick in range(10):  # 10 updates, 0.5 s apart
            clock.now = 1000 + tick * 0.5
            service.ingest(message("p1", moment=START + tick))

    assert worker.paths() == ["/infer/face"] * 2  # at 0 s and 3 s


def test_a_recognized_person_is_logged_once_and_not_sent_again(store, faces_dir):
    worker, clock = FakeWorker(), Clock()
    with TestClient(build_app(store, worker, faces_dir, clock)) as client:
        service = client.app.state.service
        with client.websocket_connect("/ws/alerts") as websocket:
            websocket.receive_json()
            entry = service.ingest(message("p1", moment=START + 5))
            alert = websocket.receive_json()
        clock.now += 10
        service.ingest(message("p1", moment=START + 15))
        service.ingest(message("p1", kind="end", moment=START + 20))
        logs = client.get(
            "/api/analytics/logs", params={"category": "face_recognized"}
        ).json()["logs"]

    assert entry["message"] == (
        "Person (Alice) recognized at gate at 14:00:05 on 09 Dec 2026"
    )
    assert entry["started_at_utc"] == "2026-12-09T08:30:05.000Z"
    assert alert == {
        "type": "face_recognized",
        "name": "Alice",
        "entry": entry,
        "zones": [],
    }
    # once the event ended and the person was known, the entry was linked to them
    linked = json.loads(logs[0]["metadata_json"])
    assert linked.pop("person_id") == "P-001"
    assert linked == json.loads(entry["metadata_json"])
    assert logs == [{**entry, "metadata_json": logs[0]["metadata_json"]}]
    assert worker.paths() == ["/infer/face"]


def test_a_track_gets_a_last_face_check_when_it_ends(store, faces_dir):
    worker, clock = FakeWorker(), Clock()
    worker.face_embedding = None
    with TestClient(build_app(store, worker, faces_dir, clock)) as client:
        service = client.app.state.service
        service.ingest(message("p1", moment=START + 1))
        worker.face_embedding = ALICE
        service.ingest(message("p1", kind="end", moment=START + 2))
        logs = client.get("/api/analytics/logs").json()["logs"]

    assert "face_recognized" in [log["category"] for log in logs]
    assert worker.paths() == ["/infer/face"] * 2


def test_no_face_is_sent_when_nobody_is_enrolled(store, tmp_path):
    worker, clock = FakeWorker(), Clock()
    with TestClient(build_app(store, worker, tmp_path, clock)) as client:
        client.app.state.service.ingest(message("p1"))

    assert worker.requests == []


def test_plates_are_not_read_again_once_one_is_found(store, tmp_path):
    worker, clock = FakeWorker(), Clock()
    worker.plate = None
    with TestClient(build_app(store, worker, tmp_path, clock)) as client:
        service = client.app.state.service
        car = {"label": "car"}
        assert service.ingest(message("v1", moment=START, **car)) is None
        service.ingest(message("v1", moment=START + 1, **car))  # cooling down
        worker.plate = "TN 09 AB 1234"
        clock.now += 3
        entry = service.ingest(message("v1", moment=START + 3, **car))
        clock.now += 10
        service.ingest(message("v1", moment=START + 13, **car))
        service.ingest(message("v1", kind="end", moment=START + 14, **car))

        assert entry["category"] == "vehicle_plate"
        assert worker.paths() == ["/infer/anpr"] * 2

        # a looping clip brings the car back as a new event
        service.ingest(message("v2", moment=START + 30, **car))

    assert worker.paths() == ["/infer/anpr"] * 3


def test_an_unchanged_snapshot_is_not_sent_twice(store, tmp_path):
    worker, clock = FakeWorker(), Clock()
    worker.plate = None
    with TestClient(build_app(store, worker, tmp_path, clock)) as client:
        service = client.app.state.service
        for _ in range(3):  # a parked car, its best snapshot unchanged
            service.ingest(message("v1", label="car"))
            clock.now += 5

    assert worker.paths() == ["/infer/anpr"]


def test_cross_camera_tries_wait_for_the_cooldown(store, tmp_path):
    worker, clock = FakeWorker(), Clock()
    remote = client_for(worker, clock=clock)
    asked: list[str] = []

    def embed_person(entry):
        asked.append(entry["event_id"])
        return remote.infer_reid(b"jpeg")

    app = create_app(
        store,
        start_mqtt=False,
        embed_person=embed_person,
        remote=remote,
        face_matcher=EnrolledFaceMatcher(remote, tmp_path, clock=clock),
        get_image=lambda event_id: None,
    )
    app.state.service.gate = TrackGate(3.0, clock)
    with TestClient(app) as client:
        service = client.app.state.service
        for tick in range(8):  # 1 s apart, past the 2 s before matching starts
            clock.now = 1000 + tick
            service.ingest(message("p1", moment=START + 2 + tick))

    assert len(asked) == 3  # at 0, 3 and 6 s


# face matching


def test_known_faces_are_named_and_others_are_unknown(faces_dir):
    np.save(faces_dir / "Bob.npy", np.array(BOB, dtype=np.float32))
    matcher = EnrolledFaceMatcher(RemoteInferenceClient(None), faces_dir)

    assert matcher.match(np.array([0.9, 0.1, 0.0, 0.0])).name == "Alice"
    assert matcher.match(np.array(BOB)).name == "Bob"
    assert matcher.match(np.array(STRANGER)).name == UNKNOWN
    # 0.45 is enough, just under it is not
    for similarity, name in ((0.46, "Alice"), (0.44, UNKNOWN)):
        probe = np.array([similarity, 0.0, np.sqrt(1 - similarity**2), 0.0])
        assert matcher.match(probe).name == name


def test_nobody_enrolled_is_unknown(tmp_path):
    matcher = EnrolledFaceMatcher(RemoteInferenceClient(None), tmp_path / "missing")

    assert matcher.match(np.array(ALICE)).name == UNKNOWN


def test_photos_are_enrolled_through_the_worker(tmp_path):
    Image.new("RGB", (200, 240)).save(tmp_path / "Priya.jpg")
    worker, clock = FakeWorker(), Clock()
    worker.down = True
    client = client_for(worker, clock=clock, local_face=lambda crop: [0.9])
    matcher = EnrolledFaceMatcher(client, tmp_path, clock=clock)

    assert matcher.match(np.array(ALICE)).name == UNKNOWN  # the worker is needed

    worker.down = False
    clock.now += max(REFRESH_SEC, RETRY_AFTER_SEC)
    assert matcher.match(np.array(ALICE)).name == "Priya"
    calls = len(worker.requests)
    clock.now += REFRESH_SEC
    matcher.profiles()
    assert len(worker.requests) == calls  # unchanged photos are not sent again

    (tmp_path / "Priya.jpg").unlink()
    clock.now += REFRESH_SEC
    assert matcher.match(np.array(ALICE)).name == UNKNOWN


def test_a_photo_without_a_face_is_not_sent_repeatedly(tmp_path, caplog):
    Image.new("RGB", (200, 240)).save(tmp_path / "Wall.jpg")
    worker, clock = FakeWorker(), Clock()
    worker.face_embedding = None
    matcher = EnrolledFaceMatcher(client_for(worker), tmp_path, clock=clock)

    with caplog.at_level(logging.WARNING):
        assert matcher.profiles() == []
    clock.now += REFRESH_SEC
    matcher.profiles()

    assert len(worker.requests) == 1
    assert "No face found in Wall.jpg" in caplog.text


def test_the_whole_photo_lands_in_the_workers_head_area():
    crop = as_person_crop(Image.new("RGB", (1280, 960), (255, 0, 0)))

    photo_height = 480  # shrunk to 640 wide
    assert crop.shape[1] == 640
    assert int(crop.shape[0] * 0.35) >= photo_height
    assert crop[photo_height - 1, 0].tolist() == [0, 0, 255]  # BGR


def test_face_recognized_message_is_exact():
    assert format_face_recognized_message(
        "Asha", "front_gate", START + 5, ZoneInfo("Asia/Kolkata")
    ) == ("Person (Asha) recognized at front_gate at 14:00:05 on 09 Dec 2026")


# embeddings from different models cannot be compared


def reid_worker(model: str | None, embedding: list[float]) -> FakeWorker:
    worker = FakeWorker()
    worker.reid_model, worker.reid_embedding = model, embedding
    return worker


@pytest.mark.parametrize("pod_model", [None, "osnet_x0_25"])
def test_a_pod_with_another_reid_model_is_passed_over(pod_model, caplog):
    workers, clock = Workers(), Clock()
    # an image from before models were named sends none, and ran osnet_x0_25
    workers.pod = reid_worker(pod_model, [1.0, 0.0])
    workers.local = reid_worker("osnet_ain_x1_0", [0.0, 1.0])
    client = workers.client(reid_model="osnet_ain_x1_0", clock=clock)

    with caplog.at_level(logging.WARNING, logger="analytics-engine.remote"):
        for _ in range(3):
            assert client.infer_reid(b"jpeg") == pytest.approx([0.0, 1.0])

    assert len(workers.pod.requests) == 1  # not asked again for a while
    assert "runs the Re-ID model osnet_x0_25, not osnet_ain_x1_0" in caplog.text
    # only Re-ID: it still reads the plates
    assert client.infer_anpr(image()).remote
    assert workers.pod.paths()[-1] == "/infer/anpr"


def test_no_embedding_comes_from_a_wrong_model_when_no_other_can():
    workers = Workers()
    workers.pod = reid_worker("osnet_x0_25", [1.0, 0.0])
    workers.local = reid_worker("osnet_x0_25", [1.0, 0.0])

    assert workers.client(reid_model="osnet_ain_x1_0").infer_reid(b"jpeg") is None


@pytest.mark.parametrize(
    ("model_path", "expected"),
    [(None, "osnet_x0_25"), ("/models/osnet_ain_x1_0.onnx", "osnet_ain_x1_0")],
)
def test_the_expected_reid_model_follows_the_model_path(
    monkeypatch, model_path, expected
):
    if model_path is None:
        monkeypatch.delenv("REID_MODEL_PATH", raising=False)
    else:
        monkeypatch.setenv("REID_MODEL_PATH", model_path)

    assert RemoteInferenceClient.from_env().reid_model == expected
