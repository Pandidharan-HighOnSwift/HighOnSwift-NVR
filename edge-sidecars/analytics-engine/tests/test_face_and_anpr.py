"""Tests for face-hidden detection and ANPR, with mocked detectors."""

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anpr import PlateReading, PlateRecognizer, normalize_plate  # noqa: E402
from app import create_app  # noqa: E402
from face_hidden import FaceHiddenDetector  # noqa: E402
from formatter import (  # noqa: E402
    format_face_hidden_message,
    format_vehicle_plate_message,
)
from store import LogStore  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")


def epoch(*args: int) -> float:
    return datetime(*args, tzinfo=UTC).timestamp()


START = epoch(2026, 12, 9, 8, 30, 0)  # 14:00:00 in Kolkata


@pytest.fixture(autouse=True)
def kolkata_time(monkeypatch):
    monkeypatch.delenv("TZ", raising=False)


@pytest.fixture
def store():
    log_store = LogStore(":memory:")
    yield log_store
    log_store.close()


# normalize_plate


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("TN09AB1234", "TN 09 AB 1234"),
        ("tn09ab1234", "TN 09 AB 1234"),
        ("  TN 09 AB 1234  ", "TN 09 AB 1234"),
        ("TN-09-AB-1234", "TN 09 AB 1234"),
        ("TN.09.AB.1234", "TN 09 AB 1234"),
        ("KA01A1234", "KA 01 A 1234"),
        ("MH12ABC1234", "MH 12 ABC 1234"),
        ("DL 01 CAB 1234", "DL 01 CAB 1234"),
        ("TS07EF9999", "TS 07 EF 9999"),
        ("TG09AB1234", "TG 09 AB 1234"),
        ("AP39UV4321", "AP 39 UV 4321"),
    ],
)
def test_normalize_plate_formats_valid_indian_plates(raw, expected):
    assert normalize_plate(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("22BH1234AB", "22 BH 1234 AB"),
        ("22 BH 1234 AB", "22 BH 1234 AB"),
        ("22-bh-1234-ab", "22 BH 1234 AB"),
        ("23BH5678C", "23 BH 5678 C"),
        ("21BH0001ZZ", "21 BH 0001 ZZ"),
    ],
)
def test_normalize_plate_formats_bharat_series_plates(raw, expected):
    assert normalize_plate(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # O read as 0, and the other way round, by position
        ("TNO9AB1234", "TN 09 AB 1234"),
        ("TN09AB123O", "TN 09 AB 1230"),
        ("TN09A81234", "TN 09 AB 1234"),
        # I read as 1
        ("TN09ABI234", "TN 09 AB 1234"),
        ("TN0IAB1234", "TN 01 AB 1234"),
        ("KAO1AB1234", "KA 01 AB 1234"),
        # state code letters read as digits
        ("0D01AB1234", "OD 01 AB 1234"),
        # Bharat series: year digits, the BH marker, the number
        ("2ZBH1234AB", "22 BH 1234 AB"),
        ("22BHI234AB", "22 BH 1234 AB"),
        ("228H1234AB", "22 BH 1234 AB"),
        ("22BH123OAB", "22 BH 1230 AB"),
    ],
)
def test_normalize_plate_fixes_ocr_confusions_by_position(raw, expected):
    assert normalize_plate(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "-- .. --",
        "HELLO WORLD",
        "hello",
        "12345",
        "1234567890",
        "ABCDEFGHIJ",
        "TN09AB12",  # too few digits
        "TN09AB1234EXTRA",  # too long
        "TN09ABCD1234",  # four series letters
        "TN09AB",
        "TN 1234",
        "XX09AB1234",  # not a state code
        "ZZ99ZZ9999",
        "TN00AB1234",  # no district 00
        "TN09AB0000",  # no number 0000
        "20BH1234AB",  # Bharat series began in 2021
        "22BH1234IO",  # no I or O in the Bharat series
        "22BH0000AB",
        "22BH1234ABC",
        "BH221234AB",
    ],
)
def test_normalize_plate_rejects_garbage(raw):
    assert normalize_plate(raw) is None


def test_normalize_plate_rejects_non_text():
    assert normalize_plate(None) is None  # type: ignore[arg-type]
    assert normalize_plate(1234567890) is None  # type: ignore[arg-type]


# exact log lines


def test_face_hidden_message_is_exact():
    assert format_face_hidden_message("front_gate", START + 5, IST) == (
        "Face hidden detected at front_gate at 14:00:05 on 09 Dec 2026"
    )


def test_vehicle_plate_message_is_exact():
    assert format_vehicle_plate_message("TN 09 AB 1234", "driveway", START, IST) == (
        "Vehicle No TN 09 AB 1234 sighted at driveway at 14:00:00 on 09 Dec 2026"
    )


def test_messages_use_the_local_date_and_follow_tz():
    # 18:30 UTC is already the next day in Kolkata
    late = epoch(2026, 12, 9, 18, 30, 0)
    assert format_face_hidden_message("gate", late, IST).endswith(
        "at 00:00:00 on 10 Dec 2026"
    )
    in_utc = format_vehicle_plate_message(
        "TN 09 AB 1234", "gate", late, ZoneInfo("UTC")
    )
    assert in_utc.endswith("at 18:30:00 on 09 Dec 2026")


# FaceHiddenDetector


class FakeFaces:
    """A mocked face detector that answers from a list, one call at a time."""

    def __init__(self, *answers: list[float]) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[int, ...]] = []

    def __call__(self, head: np.ndarray) -> list[float]:
        self.calls.append(head.shape)
        return self.answers.pop(0) if self.answers else []


def person(height: int, width: int = 80) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def detector(faces: FakeFaces, **kwargs) -> FaceHiddenDetector:
    return FaceHiddenDetector(detect_faces=faces, **kwargs)


def test_small_person_crops_are_ignored():
    faces = FakeFaces()
    hidden = detector(faces)

    results = [hidden.observe("t1", person(119)) for _ in range(5)]

    assert results == [False] * 5
    assert faces.calls == []  # never even checked


def test_a_crop_of_exactly_the_minimum_height_is_checked():
    faces = FakeFaces()
    hidden = detector(faces)
    hidden.observe("t1", person(120))
    assert len(faces.calls) == 1


def test_the_minimum_height_is_configurable():
    faces = FakeFaces()
    hidden = detector(faces, min_person_height_px=200)
    assert hidden.observe("t1", person(199)) is False
    assert faces.calls == []
    hidden.observe("t1", person(200))
    assert len(faces.calls) == 1


def test_large_crops_without_a_face_flag_only_after_two_in_a_row():
    faces = FakeFaces()
    hidden = detector(faces)

    assert hidden.observe("t1", person(300)) is False  # one is not enough
    assert hidden.observe("t1", person(300)) is True  # the second confirms
    assert hidden.observe("t1", person(300)) is False  # flagged once per track
    assert hidden.observe("t1", person(300)) is False


def test_confirm_frames_defaults_to_two_and_is_configurable():
    assert FaceHiddenDetector(detect_faces=FakeFaces()).confirm_frames == 2
    hidden = detector(FakeFaces(), confirm_frames=3)
    assert [hidden.observe("t1", person(300)) for _ in range(3)] == [
        False,
        False,
        True,
    ]


def test_a_visible_face_resets_the_count():
    faces = FakeFaces([], [0.95], [], [])
    hidden = detector(faces)

    results = [hidden.observe("t1", person(300)) for _ in range(4)]

    # no face, face (reset), no face, no face
    assert results == [False, False, False, True]


def test_face_score_must_reach_the_threshold():
    hidden = detector(FakeFaces([0.59], [0.59]))

    assert hidden.observe("t1", person(300)) is False  # 0.59 is no face
    assert hidden.observe("t1", person(300)) is True  # so this confirms
    # 0.6 reaches the threshold: a face, for another track
    other = detector(FakeFaces([0.6], [0.6]))
    assert [other.observe("t2", person(300)) for _ in range(2)] == [False, False]


def test_small_crops_between_checks_do_not_reset_or_count():
    hidden = detector(FakeFaces())
    assert hidden.observe("t1", person(300)) is False
    assert hidden.observe("t1", person(60)) is False  # ignored
    assert hidden.observe("t1", person(300)) is True  # still the second


def test_only_the_upper_35_percent_of_the_crop_is_checked():
    faces = FakeFaces()
    detector(faces).observe("t1", person(200, width=90))
    assert faces.calls == [(70, 90, 3)]


def test_tracks_are_counted_separately_and_can_be_forgotten():
    hidden = detector(FakeFaces())
    assert hidden.observe("a", person(300)) is False
    assert hidden.observe("b", person(300)) is False
    assert hidden.observe("a", person(300)) is True
    hidden.forget("b")
    assert hidden.observe("b", person(300)) is False  # starts over


def test_the_same_frame_is_not_counted_twice():
    hidden = detector(FakeFaces())
    assert hidden.observe("t1", person(300), frame_id=10.0) is False
    assert hidden.observe("t1", person(300), frame_id=10.0) is False  # same frame
    assert hidden.should_check("t1", 10.0) is False
    assert hidden.should_check("t1", 11.0) is True
    assert hidden.observe("t1", person(300), frame_id=11.0) is True
    assert hidden.should_check("t1", 12.0) is False  # already flagged


def test_a_failing_detector_neither_counts_nor_crashes():
    def broken(head):
        raise RuntimeError("model crashed")

    hidden = FaceHiddenDetector(detect_faces=broken)
    assert [hidden.observe("t1", person(300)) for _ in range(3)] == [False] * 3


def test_face_hidden_disables_itself_when_the_weights_are_missing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="analytics-engine.face_hidden"):
        hidden = FaceHiddenDetector(tmp_path / "yunet.onnx")

    assert not hidden.enabled
    assert hidden.observe("t1", person(300)) is False
    assert "Face-hidden detection is disabled" in caplog.text
    assert "yunet.onnx" in caplog.text


def test_face_hidden_disables_itself_when_the_weights_are_unreadable(tmp_path, caplog):
    broken = tmp_path / "yunet.onnx"
    broken.write_bytes(b"not an onnx model")
    with caplog.at_level(logging.WARNING, logger="analytics-engine.face_hidden"):
        hidden = FaceHiddenDetector(broken)
    assert not hidden.enabled
    assert "Face-hidden detection is disabled" in caplog.text


# PlateRecognizer


@pytest.mark.parametrize(
    ("color_mode", "pixel"),
    # a pure blue crop: blue last in RGB, and dark in grayscale
    [("rgb", [0, 0, 255]), ("grayscale", 29)],
)
def test_ocr_gets_crops_in_the_models_color_mode(monkeypatch, color_mode, pixel):
    sources: list[np.ndarray] = []

    class FakeOcr:
        config = SimpleNamespace(image_color_mode=color_mode)

        def __init__(self, model, device):
            pass

        def run_one(self, source):
            sources.append(source)
            return SimpleNamespace(plate="TN09AB1234")

    library = ModuleType("fast_plate_ocr")
    library.LicensePlateRecognizer = FakeOcr
    monkeypatch.setitem(sys.modules, "fast_plate_ocr", library)
    blue = np.full((100, 200, 3), (255, 0, 0), dtype=np.uint8)  # BGR

    recognizer = PlateRecognizer(detect_plates=lambda img: [(10, 20, 110, 60, 0.9)])

    assert recognizer.recognize(blue).plate == "TN 09 AB 1234"
    assert sources[0][0, 0].tolist() == pixel


def test_recognizer_reads_the_best_valid_plate():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    boxes = [(10, 20, 110, 60, 0.5), (150, 100, 250, 140, 0.9)]
    crops: list[tuple[int, ...]] = []
    texts = {"first": "garbage text", "second": "tn 09 ab 1234"}

    def read(crop):
        crops.append(crop.shape)
        return texts["second"] if len(crops) == 1 else texts["first"]

    recognizer = PlateRecognizer(detect_plates=lambda img: boxes, read_plate=read)
    reading = recognizer.recognize(image)

    assert recognizer.enabled
    assert reading == PlateReading("TN 09 AB 1234", "tn 09 ab 1234", 0.9)
    # the higher scoring box was tried first, with 5% padding around it
    assert crops == [(44, 110, 3)]


def test_recognizer_falls_back_to_the_next_plate_when_a_read_is_invalid():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    boxes = [(10, 20, 110, 60, 0.9), (150, 100, 250, 140, 0.6)]
    texts = iter(["XXXXXXXXXX", "KA01AB5678"])

    recognizer = PlateRecognizer(
        detect_plates=lambda img: boxes, read_plate=lambda crop: next(texts)
    )

    assert recognizer.recognize(image).plate == "KA 01 AB 5678"


def test_recognizer_ignores_weak_detections_and_unreadable_plates():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    reads: list[str] = []

    def read(crop):
        reads.append("read")
        return "TN09AB1234"

    weak = PlateRecognizer(
        detect_plates=lambda img: [(10, 20, 110, 60, 0.39)], read_plate=read
    )
    assert weak.recognize(image) is None
    assert reads == []  # below the 0.4 minimum, so never read

    none_found = PlateRecognizer(detect_plates=lambda img: [], read_plate=read)
    assert none_found.recognize(image) is None

    empty_text = PlateRecognizer(
        detect_plates=lambda img: [(10, 20, 110, 60, 0.9)],
        read_plate=lambda crop: None,
    )
    assert empty_text.recognize(image) is None


def test_recognizer_clips_boxes_to_the_image_and_skips_empty_ones():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    shapes: list[tuple[int, ...]] = []

    def read(crop):
        shapes.append(crop.shape)
        return None

    recognizer = PlateRecognizer(
        detect_plates=lambda img: [(-50, -50, 400, 400, 0.9), (50, 50, 50, 50, 0.8)],
        read_plate=read,
    )
    recognizer.recognize(image)

    assert shapes == [(100, 100, 3)]  # the empty box was never read


def test_recognizer_survives_a_failing_backend():
    def broken(image):
        raise RuntimeError("model crashed")

    recognizer = PlateRecognizer(detect_plates=broken, read_plate=lambda c: "x")
    assert recognizer.recognize(np.zeros((50, 50, 3), dtype=np.uint8)) is None


def test_recognizer_disables_itself_when_the_weights_are_missing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="analytics-engine.anpr"):
        recognizer = PlateRecognizer(tmp_path / "plate_detector.onnx")

    assert not recognizer.enabled
    assert recognizer.recognize(np.zeros((50, 50, 3), dtype=np.uint8)) is None
    assert "ANPR is disabled" in caplog.text
    assert "plate_detector.onnx" in caplog.text


def test_recognizer_disables_itself_when_the_ocr_weights_are_missing(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="analytics-engine.anpr"):
        recognizer = PlateRecognizer(
            detect_plates=lambda img: [],
            ocr_onnx_path=tmp_path / "ocr.onnx",
            ocr_config_path=tmp_path / "ocr.yaml",
        )
    assert not recognizer.enabled
    assert "OCR weights not found" in caplog.text


# the app: log lines, alerts and the plates API


def update_message(
    event_id: str,
    *,
    camera: str = "front_gate",
    label: str = "person",
    start: float = START,
    frame_time: float | None = None,
    kind: str = "update",
    has_snapshot: bool = True,
) -> str:
    frame_time = frame_time if frame_time is not None else start
    return json.dumps(
        {
            "type": kind,
            "before": {},
            "after": {
                "id": event_id,
                "camera": camera,
                "label": label,
                "start_time": start,
                "end_time": start + 20 if kind == "end" else None,
                "frame_time": frame_time,
                "top_score": 0.9,
                "entered_zones": [],
                "has_snapshot": has_snapshot,
                "snapshot": {"frame_time": frame_time},
            },
        }
    )


def vehicle(color: int) -> np.ndarray:
    """A vehicle image whose pixels say which plate the mocked OCR reads."""
    return np.full((120, 200, 3), color, dtype=np.uint8)


PLATE_BY_COLOR = {
    11: "TN09AB1234",
    12: "KA01CD5678",
    13: "TN09XY0001",
    14: "22BH1234AB",
    99: "NOT A PLATE",
}


def build_app(store, images, *, faces=None, plates=True):
    face_hidden = FaceHiddenDetector(detect_faces=faces or FakeFaces())
    recognizer = PlateRecognizer(
        detect_plates=lambda image: [(10, 10, 150, 60, 0.9)],
        read_plate=lambda crop: PLATE_BY_COLOR[int(crop[0, 0, 0])],
    )
    return create_app(
        store,
        start_mqtt=False,
        face_hidden=face_hidden,
        plate_recognizer=recognizer if plates else None,
        get_image=lambda event_id: images.get(event_id),
    )


def test_face_hidden_is_logged_and_pushed_after_confirmation(store):
    images = {"p1": person(300)}
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        with client.websocket_connect("/ws/alerts") as websocket:
            assert websocket.receive_json() == {"type": "connected"}

            first = service.ingest(update_message("p1", frame_time=START + 1))
            second = service.ingest(update_message("p1", frame_time=START + 5))
            alert = websocket.receive_json()

        logs = client.get(
            "/api/analytics/logs", params={"category": "face_hidden"}
        ).json()["logs"]

    assert first is None  # one snapshot is not enough
    assert second["category"] == "face_hidden"
    assert second["message"] == (
        "Face hidden detected at front_gate at 14:00:05 on 09 Dec 2026"
    )
    assert alert == {"type": "face_hidden", "entry": second, "zones": []}
    assert second["event_id"] == "p1:face_hidden"
    assert second["snapshot_url"] == "/api/events/p1/snapshot.jpg"
    assert [log["event_id"] for log in logs] == ["p1:face_hidden"]


def test_small_people_never_trigger_face_hidden(store):
    images = {"p1": person(100)}
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        for index in range(4):
            service.ingest(update_message("p1", frame_time=START + index))
        service.ingest(update_message("p1", kind="end", frame_time=START + 9))
        logs = client.get("/api/analytics/logs").json()["logs"]

    assert [log["category"] for log in logs] == ["person"]  # just the detection


def test_a_visible_face_prevents_face_hidden_in_the_app(store):
    faces = FakeFaces([], [0.9], [], [0.9])
    images = {"p1": person(300)}
    with TestClient(build_app(store, images, faces=faces)) as client:
        service = client.app.state.service
        results = [
            service.ingest(update_message("p1", frame_time=START + index))
            for index in range(4)
        ]
    assert results == [None] * 4


def test_the_same_snapshot_is_not_fetched_or_counted_twice(store):
    images = {"p1": person(300)}
    fetched: list[str] = []

    def get_image(event_id):
        fetched.append(event_id)
        return images[event_id]

    app = create_app(
        store,
        start_mqtt=False,
        face_hidden=FaceHiddenDetector(detect_faces=FakeFaces()),
        get_image=get_image,
    )
    with TestClient(app) as client:
        service = client.app.state.service
        for _ in range(3):
            assert service.ingest(update_message("p1", frame_time=START)) is None
        assert fetched == ["p1"]


def test_a_finished_person_event_gets_a_final_check(store):
    images = {"p1": person(300)}
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        with client.websocket_connect("/ws/alerts") as websocket:
            websocket.receive_json()
            service.ingest(update_message("p1", frame_time=START + 1))
            ended = service.ingest(
                update_message("p1", kind="end", frame_time=START + 9)
            )
            log = websocket.receive_json()
            alert = websocket.receive_json()

    assert ended["category"] == "person"  # the end still returns the detection
    assert log["type"] == "log"
    assert alert["type"] == "face_hidden"
    assert alert["entry"]["message"].endswith("at 14:00:09 on 09 Dec 2026")


def test_no_face_check_without_a_snapshot(store):
    images = {"p1": person(300)}
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        for index in range(3):
            message = update_message("p1", frame_time=START + index, has_snapshot=False)
            assert service.ingest(message) is None


@pytest.mark.parametrize("label", ["car", "motorcycle", "bus", "truck"])
def test_vehicle_plates_are_logged_and_pushed(store, label):
    images = {"v1": vehicle(11)}
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        with client.websocket_connect("/ws/alerts") as websocket:
            websocket.receive_json()
            entry = service.ingest(
                update_message("v1", camera="driveway", label=label, kind="end")
            )
            alert = websocket.receive_json()
        logs = client.get(
            "/api/analytics/logs", params={"category": "vehicle_plate"}
        ).json()["logs"]

    assert entry["message"] == (
        "Vehicle No TN 09 AB 1234 sighted at driveway at 14:00:00 on 09 Dec 2026"
    )
    assert entry["category"] == "vehicle_plate"
    assert entry["label"] == label
    assert alert == {
        "type": "vehicle_plate",
        "plate": "TN 09 AB 1234",
        "entry": entry,
        "zones": [],
    }
    assert logs == [entry]


def test_plates_endpoint_lists_and_filters_sightings(store):
    images = {
        "v1": vehicle(11),
        "v2": vehicle(12),
        "v3": vehicle(13),
        "v4": vehicle(14),
    }
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        service.ingest(update_message("v1", camera="driveway", label="car", kind="end"))
        service.ingest(
            update_message(
                "v2", camera="gate", label="truck", kind="end", start=START + 60
            )
        )
        service.ingest(
            update_message(
                "v3", camera="driveway", label="bus", kind="end", start=START + 120
            )
        )
        service.ingest(
            update_message(
                "v4", camera="gate", label="car", kind="end", start=START + 180
            )
        )

        def search(**params):
            body = client.get("/api/analytics/plates", params=params).json()
            return [row["plate"] for row in body["plates"]]

        everything = client.get("/api/analytics/plates").json()["plates"]
        assert search() == [
            "22 BH 1234 AB",
            "TN 09 XY 0001",
            "KA 01 CD 5678",
            "TN 09 AB 1234",
        ]
        assert search(plate="TN09") == ["TN 09 XY 0001", "TN 09 AB 1234"]
        assert search(plate="tn 09 ab") == ["TN 09 AB 1234"]  # case, spaces
        assert search(plate="1234") == ["22 BH 1234 AB", "TN 09 AB 1234"]
        assert search(plate="ka-01") == ["KA 01 CD 5678"]
        assert search(plate="ZZ99") == []
        assert search(camera="gate") == ["22 BH 1234 AB", "KA 01 CD 5678"]
        assert search(plate="TN09", camera="driveway") == [
            "TN 09 XY 0001",
            "TN 09 AB 1234",
        ]
        assert search(plate="TN09", camera="gate") == []
        assert search(limit=2) == ["22 BH 1234 AB", "TN 09 XY 0001"]
        assert search(limit=2, offset=2) == ["KA 01 CD 5678", "TN 09 AB 1234"]
        assert search(plate="   ") == search()  # blank means no search
        assert (
            client.get("/api/analytics/plates", params={"limit": 0}).status_code == 422
        )

    newest = everything[0]
    assert newest["event_id"] == "v4"
    assert newest["camera"] == "gate"
    assert newest["vehicle_label"] == "car"
    assert newest["seen_at_utc"] == "2026-12-09T08:33:00.000Z"
    assert newest["raw_text"] == "22BH1234AB"
    assert newest["confidence"] == 0.9
    assert newest["snapshot_url"] == "/api/events/v4/snapshot.jpg"


def test_a_vehicle_event_is_recorded_once(store):
    images = {"v1": vehicle(11)}
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        message = update_message("v1", label="car", kind="end")
        assert service.ingest(message) is not None
        assert service.ingest(message) is None
        assert len(client.get("/api/analytics/plates").json()["plates"]) == 1
        assert len(client.get("/api/analytics/logs").json()["logs"]) == 1


def test_unreadable_vehicles_leave_no_record(store):
    images = {"v1": vehicle(99)}  # OCR reads text that is not a plate
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        assert service.ingest(update_message("v1", label="car", kind="end")) is None
        # a vehicle without a snapshot, and one Frigate has no image for
        assert (
            service.ingest(
                update_message("v2", label="car", kind="end", has_snapshot=False)
            )
            is None
        )
        assert service.ingest(update_message("v3", label="car", kind="end")) is None
        assert client.get("/api/analytics/plates").json() == {"plates": []}
        assert client.get("/api/analytics/logs").json() == {"logs": []}


def test_vehicle_updates_do_not_read_plates(store):
    images = {"v1": vehicle(11)}
    with TestClient(build_app(store, images)) as client:
        service = client.app.state.service
        assert service.ingest(update_message("v1", label="car")) is None
        assert client.get("/api/analytics/plates").json() == {"plates": []}


def test_a_failing_plate_reader_never_breaks_ingest(store):
    def broken(image):
        raise RuntimeError("model crashed")

    app = create_app(
        store,
        start_mqtt=False,
        plate_recognizer=PlateRecognizer(
            detect_plates=lambda image: [(1, 1, 50, 50, 0.9)], read_plate=broken
        ),
        get_image=lambda event_id: vehicle(11),
    )
    with TestClient(app) as client:
        assert (
            client.app.state.service.ingest(
                update_message("v1", label="car", kind="end")
            )
            is None
        )


def test_without_models_both_features_stay_off(store, monkeypatch, tmp_path):
    monkeypatch.setenv("FACE_HIDDEN_MODEL_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("PLATE_DETECTOR_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("REID_MODEL_PATH", str(tmp_path / "missing.onnx"))
    with TestClient(create_app(store, start_mqtt=False)) as client:
        service = client.app.state.service
        assert service.face_hidden is None
        assert service.plates is None
        assert service.ingest(update_message("v1", label="car", kind="end")) is None
        assert service.ingest(update_message("p1")) is None
        assert client.get("/api/analytics/plates").json() == {"plates": []}


def test_the_logs_endpoint_accepts_the_new_categories_only(store):
    with TestClient(build_app(store, {})) as client:
        for category in ("face_hidden", "vehicle_plate", "person", "animal"):
            response = client.get("/api/analytics/logs", params={"category": category})
            assert response.status_code == 200
        assert (
            client.get("/api/analytics/logs", params={"category": "car"}).status_code
            == 422
        )
