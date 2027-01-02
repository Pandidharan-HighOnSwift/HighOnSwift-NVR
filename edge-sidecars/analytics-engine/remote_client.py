"""Inference on a GPU worker, with the local CPU models behind it.

The worker is the RunPod Pod and, where LOCAL_WORKER_URL names one, the same
worker on this machine for when no Pod answers. The edge must keep working
without either. Any failure to use one is logged and answered by the next.
A worker running another Re-ID model counts as a failure for Re-ID.
"""

import io
import logging
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from anpr import PlateReading, normalize_plate
from PIL import Image
from reid import DEFAULT_MODEL_PATH, l2_normalize

logger = logging.getLogger("analytics-engine.remote")

DEFAULT_TIMEOUT_SEC = 5.0
# the first answer of a worker on this machine waits for the GPU to warm up. A
# local worker that is down refuses the connection at once, so this costs nothing
LOCAL_TIMEOUT_SEC = 20.0
DEFAULT_COOLDOWN_SEC = 3.0
# after the worker could not be reached, how long to stay local before retrying.
# Calls run on the MQTT thread, so a dead worker must not cost 5 s every time
RETRY_AFTER_SEC = 30.0
# matches the face detector's default on the edge and the worker
FACE_SCORE_THRESHOLD = 0.6
# what a proxy or a half-started Pod answers when no worker is behind it
NO_WORKER_STATUSES = frozenset({404, 502, 503, 504})
# tracks remembered at once, so events that never end cannot grow memory
MAX_TRACKS = 1000
# the Re-ID model of a worker that does not name one, as none did before
UNNAMED_REID_MODEL = Path(DEFAULT_MODEL_PATH).stem
# a worker loads the semantic model on its first call. Callers are not the MQTT
# thread, so they can wait
EMBED_TIMEOUT_SEC = 60.0
EMBED_IMAGE_PATH = "/infer/embed-image"
EMBED_TEXT_PATH = "/infer/embed-text"
SEMANTIC_PATHS = frozenset({EMBED_IMAGE_PATH, EMBED_TEXT_PATH})

# an encoded person crop in, its embedding out
LocalReid = Callable[[bytes], np.ndarray | None]
# a BGR person crop in, the score of each face found in its head area out
LocalFace = Callable[[np.ndarray], Sequence[float]]
# a BGR vehicle image in, the plate read from it out
LocalAnpr = Callable[[np.ndarray], PlateReading | None]


@dataclass(frozen=True)
class FaceInference:
    face_detected: bool
    face_score: float
    # only the worker computes one: face recognition never runs on the edge
    embedding: np.ndarray | None
    # False when the local model answered
    remote: bool


@dataclass(frozen=True)
class PlateInference:
    reading: PlateReading | None
    remote: bool


@dataclass(frozen=True)
class Embedding:
    """A semantic vector. Only vectors of the same model can be compared."""

    vector: np.ndarray
    model: str


def encode_jpeg(image: np.ndarray | bytes) -> bytes:
    """A BGR array as JPEG bytes. Bytes are passed on as they are."""
    if isinstance(image, bytes):
        return image
    buffer = io.BytesIO()
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    Image.fromarray(rgb).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


class _WrongModel(Exception):
    """The worker's Re-ID model is not this service's. The message names it."""


def _parse_reid(body: Any, model: str | None = None) -> np.ndarray:
    theirs = body.get("model") or UNNAMED_REID_MODEL
    if model and theirs != model:
        raise _WrongModel(theirs)
    embedding = l2_normalize(body["embedding"])
    if not embedding.size:
        raise ValueError("empty embedding")
    return embedding


def _parse_face(body: Any) -> FaceInference:
    raw = body["face_embedding"]
    return FaceInference(
        face_detected=bool(body["face_detected"]),
        face_score=float(body["face_score"]),
        embedding=None if raw is None else l2_normalize(raw),
        remote=True,
    )


def _parse_anpr(body: Any) -> PlateInference:
    plate = body["plate"]
    # checked again here, so only a valid plate is ever stored
    plate = normalize_plate(plate) if plate else None
    reading = None
    if plate:
        raw_text = str(body.get("raw_text") or plate)
        reading = PlateReading(plate, raw_text, float(body["confidence"]))
    return PlateInference(reading, remote=True)


def _parse_embedding(body: Any) -> Embedding:
    vector = l2_normalize(body["embedding"])
    if not vector.any() or not np.isfinite(vector).all():
        raise ValueError("unusable embedding")
    return Embedding(vector, str(body["model"]))


@dataclass
class _Worker:
    name: str
    http: httpx.Client
    # unreachable until then
    retry_at: float = 0.0
    # paths it had no worker for, until then
    path_retry_at: dict[str, float] = field(default_factory=dict)


class RemoteInferenceClient:
    """Re-ID, face and plate inference, on a GPU worker when it can be.

    base_url is asked first, then fallback_url. Without either every call goes
    straight to the local models. The API key is only ever sent to base_url.
    With reid_model, only embeddings from the model of that name are used.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        local_reid: LocalReid | None = None,
        local_face: LocalFace | None = None,
        local_anpr: LocalAnpr | None = None,
        fallback_url: str | None = None,
        reid_model: str | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.fallback_url = (fallback_url or "").strip().rstrip("/")
        self.reid_model = reid_model
        self._local_reid = local_reid
        self._local_face = local_face
        self._local_anpr = local_anpr
        self._clock = clock
        self._workers: list[_Worker] = []
        if self.base_url:
            url = urlsplit(self.base_url)
            if url.scheme != "https":
                logger.warning(
                    "REMOTE_INFERENCE_URL is not HTTPS: images and the API key are "
                    "sent unencrypted"
                )
            headers = {"X-API-Key": api_key} if api_key else {}
            self._add_worker("Remote", self.base_url, headers, timeout, transport)
            logger.info("Remote inference on %s", url.hostname)
        else:
            logger.warning("REMOTE_INFERENCE_URL is not set: inference stays local")
        if self.fallback_url:
            local_timeout = max(timeout, LOCAL_TIMEOUT_SEC)
            self._add_worker(
                "Local worker", self.fallback_url, {}, local_timeout, transport
            )
            logger.info("Local GPU worker on %s", urlsplit(self.fallback_url).hostname)

    def _add_worker(
        self,
        name: str,
        url: str,
        headers: dict[str, str],
        timeout: float,
        transport: httpx.BaseTransport | None,
    ) -> None:
        http = httpx.Client(
            base_url=url, headers=headers, timeout=timeout, transport=transport
        )
        self._workers.append(_Worker(name, http))

    @classmethod
    def from_env(cls, **options: Any) -> "RemoteInferenceClient":
        model_path = os.environ.get("REID_MODEL_PATH") or DEFAULT_MODEL_PATH
        return cls(
            os.environ.get("REMOTE_INFERENCE_URL"),
            os.environ.get("REMOTE_INFERENCE_API_KEY"),
            fallback_url=os.environ.get("LOCAL_WORKER_URL"),
            reid_model=Path(model_path).stem,
            **options,
        )

    @property
    def enabled(self) -> bool:
        """Whether a worker is configured, reachable or not."""
        return bool(self._workers)

    @property
    def available(self) -> bool:
        """Whether any worker is worth calling now."""
        now = self._clock()
        return any(now >= worker.retry_at for worker in self._workers)

    def close(self) -> None:
        for worker in self._workers:
            worker.http.close()

    def _post(
        self,
        path: str,
        image: np.ndarray | bytes | None,
        parse: Callable[[Any], Any],
        form: dict[str, str] | None = None,
        *,
        json_body: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        """A worker's parsed answer, or None when the local model must do it.

        Sends image as a file, or json_body where there is no image.
        """
        jpeg: bytes | None = None
        for index, worker in enumerate(self._workers):
            now = self._clock()
            if now < max(worker.retry_at, worker.path_retry_at.get(path, 0.0)):
                continue
            try:
                options: dict[str, Any] = {}
                if image is None:
                    options["json"] = json_body
                else:
                    jpeg = jpeg or encode_jpeg(image)
                    options["files"] = {"file": ("image.jpg", jpeg, "image/jpeg")}
                    options["data"] = form
                if timeout is not None:
                    options["timeout"] = timeout
                response = worker.http.post(path, **options)
                response.raise_for_status()
                return parse(response.json())
            except _WrongModel as error:
                worker.path_retry_at[path] = self._clock() + RETRY_AFTER_SEC
                logger.warning(
                    "%s runs the Re-ID model %s, not %s: skipping it for %d s",
                    worker.name,
                    error,
                    self.reid_model,
                    RETRY_AFTER_SEC,
                )
            except httpx.TransportError as error:
                # a model that is slow to load must not take Re-ID and plates
                # down with it
                if path in SEMANTIC_PATHS and isinstance(error, httpx.ReadTimeout):
                    worker.path_retry_at[path] = self._clock() + RETRY_AFTER_SEC
                else:
                    worker.retry_at = self._clock() + RETRY_AFTER_SEC
                logger.warning(
                    "%s %s failed (%s), using local inference for %d s",
                    worker.name,
                    path,
                    type(error).__name__,
                    RETRY_AFTER_SEC,
                )
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                # with another worker behind it, do not ask an absent one each time
                if status in NO_WORKER_STATUSES and index + 1 < len(self._workers):
                    worker.path_retry_at[path] = self._clock() + RETRY_AFTER_SEC
                logger.warning(
                    "%s %s answered %d, using local inference",
                    worker.name,
                    path,
                    status,
                )
            except Exception:
                logger.warning(
                    "%s %s failed, using local inference",
                    worker.name,
                    path,
                    exc_info=True,
                )
        return None

    def infer_reid(self, image: np.ndarray | bytes) -> np.ndarray | None:
        """The embedding of a person crop, or None when neither side can."""
        parse = partial(_parse_reid, model=self.reid_model)
        result = self._post("/infer/reid", image, parse)
        if result is not None:
            return result
        if self._local_reid is None:
            return None
        return self._local_reid(encode_jpeg(image))

    # CrossCameraMatcher's snapshot embedder calls this name
    embed = infer_reid

    # semantic search. This service carries no SigLIP model: the local CPU
    # fallback is the worker at LOCAL_WORKER_URL, which runs on CPU without a GPU

    def embed_image(self, image_bytes: bytes) -> Embedding | None:
        """The semantic vector of a JPEG or PNG, or None when no worker can."""
        return self._post(
            EMBED_IMAGE_PATH, image_bytes, _parse_embedding, timeout=EMBED_TIMEOUT_SEC
        )

    def embed_text(self, query: str) -> Embedding | None:
        """The semantic vector of a search query, or None when no worker can."""
        query = query.strip()
        if not query:
            raise ValueError("query is empty")
        return self._post(
            EMBED_TEXT_PATH,
            None,
            _parse_embedding,
            json_body={"query": query},
            timeout=EMBED_TIMEOUT_SEC,
        )

    def infer_face(self, image: np.ndarray) -> FaceInference | None:
        """The face in a BGR person crop, or None when neither side can look."""
        result = self._post(
            "/infer/face",
            image,
            _parse_face,
            {"person_height_px": str(image.shape[0])},
        )
        if result is not None:
            return result
        if self._local_face is None:
            return None
        try:
            score = max(self._local_face(image), default=0.0)
        except Exception:
            logger.warning("Local face detection failed", exc_info=True)
            return None
        return FaceInference(score >= FACE_SCORE_THRESHOLD, score, None, remote=False)

    def infer_anpr(self, image: np.ndarray) -> PlateInference:
        """The valid plate in a BGR vehicle image, if either side reads one."""
        result = self._post("/infer/anpr", image, _parse_anpr)
        if result is not None:
            return result
        local = self._local_anpr(image) if self._local_anpr else None
        return PlateInference(local, remote=False)


@dataclass
class _Track:
    called_at: dict[str, float] = field(default_factory=dict)
    snapshots: dict[str, Any] = field(default_factory=dict)
    done: set[str] = field(default_factory=set)


class TrackGate:
    """Keeps a tracked object from being sent to the worker over and over.

    Frigate updates a live track many times a second. For each kind of
    inference this allows one call per cooldown, never the same snapshot twice,
    and none once the track has its answer. It only looks at event ids, so a
    looping test clip and a live camera behave the same.
    """

    def __init__(
        self,
        cooldown_sec: float = DEFAULT_COOLDOWN_SEC,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cooldown_sec = cooldown_sec
        self._clock = clock
        self._tracks: OrderedDict[str, _Track] = OrderedDict()

    def _track(self, event_id: str) -> _Track:
        track = self._tracks.get(event_id)
        if track is None:
            track = self._tracks[event_id] = _Track()
            while len(self._tracks) > MAX_TRACKS:
                self._tracks.popitem(last=False)
        else:
            self._tracks.move_to_end(event_id)
        return track

    def ready(
        self,
        kind: str,
        event_id: str,
        snapshot_time: Any = None,
        *,
        final: bool = False,
    ) -> bool:
        """Whether to call now. Saying yes starts the cooldown.

        A final call, when the track ends, does not wait for the cooldown.
        """
        track = self._track(event_id)
        if kind in track.done:
            return False
        if snapshot_time is not None and track.snapshots.get(kind) == snapshot_time:
            return False
        now = self._clock()
        last = track.called_at.get(kind)
        if not final and last is not None and now - last < self.cooldown_sec:
            return False
        track.called_at[kind] = now
        return True

    def seen(self, kind: str, event_id: str, snapshot_time: Any) -> None:
        """The worker answered for this snapshot: asking again changes nothing."""
        self._track(event_id).snapshots[kind] = snapshot_time

    def done(self, kind: str, event_id: str) -> None:
        """The track has its answer."""
        self._track(event_id).done.add(kind)

    def forget(self, event_id: str) -> None:
        """Drop a finished track."""
        self._tracks.pop(event_id, None)
