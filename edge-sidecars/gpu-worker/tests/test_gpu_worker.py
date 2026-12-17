import io
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import models  # noqa: E402
from server import MAX_IMAGE_BYTES, create_app  # noqa: E402

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}
ENDPOINTS = ["/infer/detect", "/infer/reid", "/infer/face", "/infer/anpr"]
# a person filling the middle of the image, as the worker returns it
PERSON = [0, 0.9, 0.25, 0.25, 0.75, 0.75]


def jpeg(width: int = 64, height: int = 200) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(buffer, "JPEG")
    return buffer.getvalue()


def upload(data: bytes | None = None) -> dict[str, Any]:
    return {"file": ("crop.jpg", data or jpeg(), "image/jpeg")}


class FakeReId:
    loaded = True
    name = "osnet_x0_25"

    def embed(self, image: np.ndarray) -> list[float]:
        return [1.0] + [0.0] * 511


class FakeFace:
    loaded = True

    def __init__(self) -> None:
        self.heights: list[int | None] = []

    def analyze(
        self, image: np.ndarray, person_height_px: int | None = None
    ) -> models.FaceResult:
        self.heights.append(person_height_px)
        return models.FaceResult(False, True, 0.9, [1, 2, 3, 4], [0.0] * 128)


class FakeAnpr:
    loaded = True

    def recognize(self, image: np.ndarray) -> models.PlateResult:
        return models.PlateResult("TN 09 AB 1234", "TN09AB1234", 0.8)


class FakeDetect:
    loaded = True

    def __init__(self) -> None:
        self.thresholds: list[float] = []

    def detect(self, image: np.ndarray, score_threshold: float) -> list[list[float]]:
        self.thresholds.append(score_threshold)
        return [PERSON]


class FakeRegistry:
    def __init__(self) -> None:
        self.detect = FakeDetect()
        self.reid = FakeReId()
        self.face = FakeFace()
        self.anpr = FakeAnpr()

    def status(self) -> dict[str, Any]:
        entry = {"loaded": True, "provider": "CPUExecutionProvider"}
        return {"detect": entry, "reid": entry}


@pytest.fixture
def registry() -> FakeRegistry:
    return FakeRegistry()


@pytest.fixture
def client(registry: FakeRegistry) -> TestClient:
    return TestClient(create_app(registry, api_key=API_KEY))


@pytest.mark.parametrize("path", ENDPOINTS)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_missing_or_wrong_key_is_rejected(
    client: TestClient, path: str, headers: dict[str, str]
) -> None:
    assert client.post(path, files=upload(), headers=headers).status_code == 401


@pytest.mark.parametrize("path", ENDPOINTS)
def test_valid_key_is_accepted(client: TestClient, path: str) -> None:
    assert client.post(path, files=upload(), headers=AUTH).status_code == 200


def test_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_API_KEY", "from-env")
    client = TestClient(create_app(FakeRegistry()))

    assert client.post("/infer/reid", files=upload()).status_code == 401
    response = client.post(
        "/infer/reid", files=upload(), headers={"X-API-Key": "from-env"}
    )
    assert response.status_code == 200


def test_no_key_configured_leaves_the_api_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INFERENCE_API_KEY", raising=False)
    client = TestClient(create_app(FakeRegistry()))

    assert client.post("/infer/reid", files=upload()).status_code == 200


def test_health_needs_no_key(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["gpu_available"] == ("CUDAExecutionProvider" in body["providers"])
    assert body["models"]["reid"]["loaded"] is True
    assert body["models"]["detect"]["loaded"] is True


def test_detect(client: TestClient) -> None:
    body = client.post("/infer/detect", files=upload(), headers=AUTH).json()

    assert set(body) == {"detections", "count", "latency_ms"}
    assert body["detections"] == [PERSON]
    assert body["count"] == 1
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize(
    "data, expected", [({}, 0.2), ({"score_threshold": "0.6"}, 0.6)]
)
def test_detect_score_threshold_is_forwarded(
    client: TestClient,
    registry: FakeRegistry,
    data: dict[str, str],
    expected: float,
) -> None:
    client.post("/infer/detect", files=upload(), data=data, headers=AUTH)

    assert registry.detect.thresholds == [expected]


@pytest.mark.parametrize("threshold", ["-0.1", "1.5", "high"])
def test_detect_rejects_a_bad_threshold(client: TestClient, threshold: str) -> None:
    response = client.post(
        "/infer/detect",
        files=upload(),
        data={"score_threshold": threshold},
        headers=AUTH,
    )

    assert response.status_code == 422


class FakeYolox:
    """Raw YOLOX-s output holding the boxes asked for, in the stride 32 cells."""

    def __init__(self, boxes: list[tuple[int, int, int, float, float]]) -> None:
        # class, column, row, score, side in pixels
        self.boxes = boxes
        self.fed: np.ndarray | None = None

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="images", shape=[1, 3, 640, 640])]

    def get_providers(self) -> list[str]:
        return [models.CPU]

    def run(self, names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.fed = feed["images"]
        output = np.zeros((1, 8400, 85), dtype=np.float32)
        for class_id, column, row, score, side in self.boxes:
            # the stride 32 cells follow the 6400 of stride 8 and 1600 of stride 16
            anchor = output[0, 8000 + row * 20 + column]
            anchor[2:4] = np.log(side / 32)
            anchor[4] = 1.0
            anchor[5 + class_id] = score
        return [output]


def detect(boxes: list[tuple[int, int, int, float, float]], **options: Any) -> Any:
    model = models.DetectModel(FakeYolox(boxes))
    return model.detect(np.zeros((100, 200, 3), dtype=np.uint8), **options)


def test_detections_are_normalized_and_in_frigate_order() -> None:
    # centred on (5 * 32, 10 * 32), 64 pixels on each side, of 640
    (found,) = detect([(2, 5, 10, 0.9, 64)])

    class_id, score, *box = found
    assert class_id == 2 and score == pytest.approx(0.9)
    # y_min, x_min, y_max, x_max
    assert box == pytest.approx([0.45, 0.2, 0.55, 0.3])


def test_boxes_reaching_past_the_image_are_clipped() -> None:
    (found,) = detect([(0, 0, 19, 0.9, 320)])

    assert found[2:] == pytest.approx([0.7, 0.0, 1.0, 0.25])


def test_weak_and_overlapping_boxes_are_dropped() -> None:
    boxes = [
        (0, 5, 5, 0.9, 128),
        (0, 6, 5, 0.8, 128),  # mostly the same box as the one above
        (1, 15, 15, 0.3, 64),
        (2, 2, 17, 0.1, 64),
    ]

    assert [found[0] for found in detect(boxes)] == [0, 1]
    assert [found[0] for found in detect(boxes, score_threshold=0.5)] == [0]
    assert detect(boxes, score_threshold=0.95) == []


def test_only_the_20_best_detections_are_returned() -> None:
    boxes = [
        (0, column * 4, row * 3, 0.3 + 0.02 * (row * 5 + column), 32)
        for row in range(6)
        for column in range(5)
    ]

    scores = [found[1] for found in detect(boxes)]

    assert len(scores) == 20
    assert scores == sorted(scores, reverse=True)
    assert scores[-1] == pytest.approx(0.3 + 0.02 * 10)


def test_detector_is_fed_bgr_pixels_unscaled() -> None:
    session = FakeYolox([])
    image = np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)

    assert models.DetectModel(session).detect(image) == []
    assert session.fed is not None
    assert session.fed.shape == (1, 3, 640, 640)
    assert session.fed.dtype == np.float32
    assert session.fed[0, :, 0, 0].tolist() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize("setting", [None, "/elsewhere/yolox_m.onnx"])
def test_the_detection_model_path_can_be_chosen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, setting: str | None
) -> None:
    if setting is None:
        monkeypatch.delenv("DETECT_MODEL_PATH", raising=False)
    else:
        monkeypatch.setenv("DETECT_MODEL_PATH", setting)
    asked: list[Path] = []
    monkeypatch.setattr(models, "load_session", lambda path: asked.append(path))

    models.load_models(tmp_path)

    assert (Path(setting) if setting else tmp_path / "yolox_s.onnx") in asked


def test_health_reports_a_loaded_detector(tmp_path: Path) -> None:
    registry = models.load_models(tmp_path)
    registry.detect = models.DetectModel(FakeYolox([]))

    client = TestClient(create_app(registry, api_key=""))

    status = client.get("/health").json()["models"]["detect"]
    assert status == {"loaded": True, "provider": models.CPU}


def test_reid(client: TestClient) -> None:
    body = client.post("/infer/reid", files=upload(), headers=AUTH).json()

    assert body["dim"] == 512
    assert len(body["embedding"]) == 512
    assert body["model"] == "osnet_x0_25"
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize(
    ("setting", "loaded_file"),
    [(None, "osnet_x0_25.onnx"), ("osnet_ain_x1_0.onnx", "osnet_ain_x1_0.onnx")],
)
def test_the_reid_model_can_be_chosen(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    setting: str | None,
    loaded_file: str,
) -> None:
    if setting is None:
        monkeypatch.delenv("REID_MODEL_FILE", raising=False)
    else:
        monkeypatch.setenv("REID_MODEL_FILE", setting)
    asked: list[str] = []
    monkeypatch.setattr(models, "load_session", lambda path: asked.append(path.name))

    registry = models.load_models(tmp_path)

    assert loaded_file in asked
    assert registry.reid.name == loaded_file.removesuffix(".onnx")


def test_face(client: TestClient, registry: FakeRegistry) -> None:
    body = client.post(
        "/infer/face",
        files=upload(),
        data={"person_height_px": "300"},
        headers=AUTH,
    ).json()

    assert set(body) == {
        "face_hidden",
        "face_detected",
        "face_score",
        "face_embedding",
        "latency_ms",
    }
    assert body["face_detected"] is True
    assert len(body["face_embedding"]) == 128
    assert registry.face.heights == [300]


def test_anpr(client: TestClient) -> None:
    body = client.post("/infer/anpr", files=upload(), headers=AUTH).json()

    assert body["plate"] == "TN 09 AB 1234"
    assert body["raw_text"] == "TN09AB1234"
    assert body["confidence"] == 0.8


@pytest.mark.parametrize(
    "data, status",
    [(b"not an image", 400), (b"x" * (MAX_IMAGE_BYTES + 1), 413)],
)
def test_bad_upload(client: TestClient, data: bytes, status: int) -> None:
    response = client.post("/infer/reid", files=upload(data), headers=AUTH)

    assert response.status_code == status


def test_missing_weights_do_not_stop_the_server(tmp_path: Path) -> None:
    client = TestClient(create_app(models.load_models(tmp_path), api_key=""))

    status = client.get("/health").json()["models"]
    assert {entry["loaded"] for entry in status.values()} == {False}
    for path in ENDPOINTS:
        assert client.post(path, files=upload()).status_code == 503


@pytest.mark.parametrize("cuda_loads", [True, False])
def test_session_prefers_cuda_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cuda_loads: bool
) -> None:
    def session(path: str, providers: list[str]) -> Any:
        if not cuda_loads and models.CUDA in providers:
            raise RuntimeError("no CUDA")
        return SimpleNamespace(get_providers=lambda: providers)

    monkeypatch.setattr(
        models.onnxruntime,
        "get_available_providers",
        lambda: [models.CUDA, models.CPU],
    )
    monkeypatch.setattr(models.onnxruntime, "InferenceSession", session)
    weights = tmp_path / "model.onnx"
    weights.write_bytes(b"weights")

    loaded = models.load_session(weights)

    assert models.provider_of(loaded) == (models.CUDA if cuda_loads else models.CPU)


def test_local_ocr_weights_are_used_under_their_published_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    onnx_path = tmp_path / "cct_xs_v2_global.onnx"
    config_path = tmp_path / "cct_xs_v2_global_plate_config.yaml"
    onnx_path.write_bytes(b"weights")
    config_path.write_text("config")
    used: dict[str, Any] = {}

    class FakeOcr:
        config = SimpleNamespace(image_color_mode="rgb")
        model = SimpleNamespace(get_providers=lambda: [models.CPU])

        def __init__(self, **kwargs: Any) -> None:
            used.update(kwargs)

    library = ModuleType("fast_plate_ocr")
    library.LicensePlateRecognizer = FakeOcr
    monkeypatch.setitem(sys.modules, "fast_plate_ocr", library)

    read, provider = models.load_plate_reader(tmp_path)

    assert read is not None and provider == models.CPU
    assert used["onnx_model_path"] == onnx_path
    assert used["plate_config_path"] == config_path


class FakeYuNet:
    """Raw YuNet outputs with one face, in the stride 8 cell at column 2, row 1."""

    def __init__(self, score: float) -> None:
        self.score = score

    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="input", shape=[1, 3, 640, 640])]

    def run(self, names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        widths = {"cls": 1, "obj": 1, "bbox": 4, "kps": 10}
        outputs = {}
        for name in names:
            kind, stride = name.split("_")
            cells = (640 // int(stride)) ** 2
            outputs[name] = np.zeros((1, cells, widths[kind]), dtype=np.float32)
        cell = 640 // 8 + 2
        outputs["cls_8"][0, cell] = self.score
        outputs["obj_8"][0, cell] = self.score
        # exp(log 3) * 8 makes the box 24 pixels on each side
        outputs["bbox_8"][0, cell] = [0.0, 0.0, np.log(3), np.log(3)]
        outputs["kps_8"][0, cell] = [-1, -1, 1, -1, 0, 0, -1, 1, 1, 1]
        return [outputs[name] for name in names]


class FakeSFace:
    def get_inputs(self) -> list[Any]:
        return [SimpleNamespace(name="data")]

    def run(self, names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        assert feed["data"].shape == (1, 3, 112, 112)
        return [np.full((1, 128), 2.0, dtype=np.float32)]


def test_face_found_is_decoded_and_embedded() -> None:
    face = models.FaceModel(FakeYuNet(0.9), FakeSFace())
    image = np.zeros((200, 64, 3), dtype=np.uint8)

    result = face.analyze(image)

    assert result.face_detected and not result.face_hidden
    assert result.face_score == pytest.approx(0.9)
    # centred on (2 * 8, 1 * 8)
    assert result.bbox == pytest.approx([4, -4, 24, 24])
    assert np.linalg.norm(result.face_embedding) == pytest.approx(1.0)


def test_face_below_threshold_is_hidden() -> None:
    face = models.FaceModel(FakeYuNet(0.3), FakeSFace())

    result = face.analyze(np.zeros((200, 64, 3), dtype=np.uint8))

    assert result.face_hidden and not result.face_detected
    assert result.face_embedding is None


@pytest.mark.parametrize("image_height, stated", [(100, None), (200, 100)])
def test_small_person_is_not_judged(image_height: int, stated: int | None) -> None:
    face = models.FaceModel(None, None, min_person_height_px=120)

    result = face.analyze(np.zeros((image_height, 64, 3), dtype=np.uint8), stated)

    assert not result.face_hidden and not result.face_detected


class FakePlateDetector:
    def get_inputs(self) -> list[Any]:
        shape = [1, 3, 384, 384]
        return [SimpleNamespace(name="images", shape=shape, type="tensor(float)")]

    def run(self, names: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        # batch, box, class, score
        return [np.array([[0, 96, 96, 288, 192, 0, 0.8]], dtype=np.float32)]


@pytest.mark.parametrize(
    "text, plate, raw, confidence",
    [
        ("tn09ab1234", "TN 09 AB 1234", "tn09ab1234", 0.8),
        ("HELLO", None, "HELLO", 0.8),
        (None, None, None, 0.0),
    ],
)
def test_plate_reading(
    text: str | None, plate: str | None, raw: str | None, confidence: float
) -> None:
    anpr = models.AnprModel(FakePlateDetector(), lambda crop: text)

    result = anpr.recognize(np.zeros((100, 200, 3), dtype=np.uint8))

    assert (result.plate, result.raw_text) == (plate, raw)
    assert result.confidence == pytest.approx(confidence)
