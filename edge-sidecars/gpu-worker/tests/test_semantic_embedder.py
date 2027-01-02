"""The semantic embedder and its endpoints, with torch and the model faked."""

import contextlib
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

import semantic_embedder  # noqa: E402
from semantic_embedder import (  # noqa: E402
    DEFAULT_MODEL_ID,
    FALLBACK_MODEL_ID,
    SemanticEmbedder,
)
from server import MAX_IMAGE_BYTES, create_app  # noqa: E402

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}
DIM = 768


class FakeTensor:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def __getitem__(self, index: int) -> "FakeTensor":
        return FakeTensor(self.values[index])

    def detach(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.values


class FakeBatch(dict):
    def to(self, device: str) -> "FakeBatch":
        return self


class FakeModel:
    def __init__(self) -> None:
        self.device: str | None = None

    def float(self) -> "FakeModel":
        return self

    def to(self, device: str) -> "FakeModel":
        self.device = device
        return self

    def eval(self) -> "FakeModel":
        return self

    def get_image_features(self, **inputs: Any) -> FakeTensor:
        # bare, as transformers 4 returns it
        return FakeTensor(np.full((1, DIM), 3.0))

    def get_text_features(self, **inputs: Any) -> SimpleNamespace:
        # wrapped, as transformers 5 returns it
        return SimpleNamespace(pooler_output=FakeTensor(np.full((1, DIM), -2.0)))


class FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> FakeBatch:
        self.calls.append(kwargs)
        return FakeBatch()


class FakeLibraries:
    """Stand-ins for torch and transformers, recording what was loaded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.loaded: list[str] = []
        self.model = FakeModel()
        self.processor = FakeProcessor()
        self.fails = False

        self.torch = ModuleType("torch")
        self.torch.cuda = SimpleNamespace(is_available=lambda: False)
        self.torch.inference_mode = contextlib.nullcontext

        self.transformers = ModuleType("transformers")
        self.transformers.Siglip2Model = object
        self.transformers.AutoModel = SimpleNamespace(from_pretrained=self.load)
        self.transformers.AutoProcessor = SimpleNamespace(
            from_pretrained=lambda model_id: self.processor
        )

        monkeypatch.setitem(sys.modules, "torch", self.torch)
        monkeypatch.setitem(sys.modules, "transformers", self.transformers)

    def load(self, model_id: str) -> FakeModel:
        if self.fails:
            raise OSError("no network")
        self.loaded.append(model_id)
        return self.model


class EmptyRegistry:
    def status(self) -> dict[str, Any]:
        return {}


@pytest.fixture(autouse=True)
def no_model_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEMANTIC_MODEL_ID", raising=False)


@pytest.fixture
def libraries(monkeypatch: pytest.MonkeyPatch) -> FakeLibraries:
    return FakeLibraries(monkeypatch)


@pytest.fixture
def client(libraries: FakeLibraries) -> TestClient:
    app = create_app(EmptyRegistry(), api_key=API_KEY, embedder=SemanticEmbedder())
    return TestClient(app)


def picture(image_format: str = "JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 48), (10, 20, 30)).save(buffer, image_format)
    return buffer.getvalue()


def post_image(client: TestClient, data: bytes, headers: dict[str, str]) -> Any:
    files = {"file": ("crop", data, "application/octet-stream")}
    return client.post("/infer/embed-image", files=files, headers=headers)


def post_text(client: TestClient, query: str, headers: dict[str, str]) -> Any:
    return client.post("/infer/embed-text", json={"query": query}, headers=headers)


@pytest.mark.parametrize("image_format", ["JPEG", "PNG"])
def test_image_and_text_vectors_are_normalized_and_match(
    client: TestClient, image_format: str
) -> None:
    image = post_image(client, picture(image_format), AUTH)
    text = post_text(client, "a person in a red shirt", AUTH)

    for response in (image, text):
        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"embedding", "dim", "model"}
        assert body["dim"] == len(body["embedding"]) == DIM
        assert body["model"] == DEFAULT_MODEL_ID
        assert np.linalg.norm(body["embedding"]) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_missing_or_wrong_key_is_rejected(
    client: TestClient, libraries: FakeLibraries, headers: dict[str, str]
) -> None:
    assert post_image(client, picture(), headers).status_code == 401
    assert post_text(client, "a car", headers).status_code == 401
    assert libraries.loaded == []


@pytest.mark.parametrize("query", ["", "   \n"])
def test_an_empty_query_is_rejected_without_loading(
    client: TestClient, libraries: FakeLibraries, query: str
) -> None:
    assert post_text(client, query, AUTH).status_code == 400
    assert libraries.loaded == []


def test_a_missing_query_is_rejected(client: TestClient) -> None:
    response = client.post("/infer/embed-text", json={}, headers=AUTH)

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"not an image", 400),
        (picture("GIF"), 400),
        (b"x" * (MAX_IMAGE_BYTES + 1), 413),
    ],
)
def test_a_bad_image_is_rejected(
    client: TestClient, libraries: FakeLibraries, data: bytes, status: int
) -> None:
    assert post_image(client, data, AUTH).status_code == status
    assert libraries.loaded == []


def test_text_is_padded_to_the_trained_length(
    client: TestClient, libraries: FakeLibraries
) -> None:
    post_text(client, "  A Red CAR  ", AUTH)

    assert libraries.processor.calls == [
        {
            "text": ["a red car"],
            "padding": "max_length",
            "truncation": True,
            "max_length": 64,
            "return_tensors": "pt",
        }
    ]


def test_the_model_loads_once_on_the_first_call(
    client: TestClient, libraries: FakeLibraries
) -> None:
    before = client.get("/health").json()["semantic"]
    assert before["loaded"] is False
    assert libraries.loaded == []

    post_text(client, "a car", AUTH)
    post_image(client, picture(), AUTH)

    assert libraries.loaded == [DEFAULT_MODEL_ID]
    after = client.get("/health").json()["semantic"]
    assert after["loaded"] is True
    assert after["device"] == "cpu"
    assert after["model"] == DEFAULT_MODEL_ID


def test_cuda_is_used_when_available(libraries: FakeLibraries) -> None:
    libraries.torch.cuda.is_available = lambda: True

    SemanticEmbedder().embed_text("a car")

    assert libraries.model.device == "cuda"


def test_an_old_transformers_falls_back_to_siglip(libraries: FakeLibraries) -> None:
    del libraries.transformers.Siglip2Model
    embedder = SemanticEmbedder()

    embedder.embed_text("a car")

    assert libraries.loaded == [FALLBACK_MODEL_ID]
    assert embedder.model_id == FALLBACK_MODEL_ID


def test_the_model_can_be_chosen(
    monkeypatch: pytest.MonkeyPatch, libraries: FakeLibraries
) -> None:
    chosen = "google/siglip2-large-patch16-256"
    monkeypatch.setenv("SEMANTIC_MODEL_ID", chosen)

    SemanticEmbedder().embed_text("a car")

    assert libraries.loaded == [chosen]


def test_other_models_are_refused(libraries: FakeLibraries) -> None:
    embedder = SemanticEmbedder("jinaai/jina-clip-v2")

    with pytest.raises(semantic_embedder.EmbedderUnavailable):
        embedder.embed_text("a car")

    assert libraries.loaded == []


def test_a_failed_load_returns_503_and_is_retried(
    client: TestClient, libraries: FakeLibraries
) -> None:
    libraries.fails = True
    assert post_text(client, "a car", AUTH).status_code == 503
    assert client.get("/health").json()["semantic"]["error"] == "no network"

    libraries.fails = False
    assert post_text(client, "a car", AUTH).status_code == 200
    assert client.get("/health").json()["semantic"]["error"] is None
