"""Inference on the RunPod GPU worker, with the local CPU models behind it.

The edge must keep working without the worker. Any failure to use it is logged
and answered by the local model instead.
"""

import io
import logging
import os
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from anpr import PlateReading, normalize_plate
from PIL import Image
from reid import l2_normalize

logger = logging.getLogger("analytics-engine.remote")

DEFAULT_TIMEOUT_SEC = 5.0
DEFAULT_COOLDOWN_SEC = 3.0
# after the worker could not be reached, how long to stay local before retrying.
# Calls run on the MQTT thread, so a dead worker must not cost 5 s every time
RETRY_AFTER_SEC = 30.0
# matches the face detector's default on the edge and the worker
FACE_SCORE_THRESHOLD = 0.6
# tracks remembered at once, so events that never end cannot grow memory
MAX_TRACKS = 1000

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


def encode_jpeg(image: np.ndarray | bytes) -> bytes:
    """A BGR array as JPEG bytes. Bytes are passed on as they are."""
    if isinstance(image, bytes):
        return image
    buffer = io.BytesIO()
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    Image.fromarray(rgb).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def _parse_reid(body: Any) -> np.ndarray:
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


class RemoteInferenceClient:
    """Re-ID, face and plate inference, remote when it can be.

    Without a base_url every call goes straight to the local models.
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
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self._local_reid = local_reid
        self._local_face = local_face
        self._local_anpr = local_anpr
        self._clock = clock
        self._retry_at = 0.0
        self._http: httpx.Client | None = None
        if not self.base_url:
            logger.warning("REMOTE_INFERENCE_URL is not set: inference stays local")
            return
        url = urlsplit(self.base_url)
        if url.scheme != "https":
            logger.warning(
                "REMOTE_INFERENCE_URL is not HTTPS: images and the API key are "
                "sent unencrypted"
            )
        self._http = httpx.Client(
            base_url=self.base_url,
            headers={"X-API-Key": api_key} if api_key else {},
            timeout=timeout,
            transport=transport,
        )
        logger.info("Remote inference on %s", url.hostname)

    @classmethod
    def from_env(cls, **options: Any) -> "RemoteInferenceClient":
        return cls(
            os.environ.get("REMOTE_INFERENCE_URL"),
            os.environ.get("REMOTE_INFERENCE_API_KEY"),
            **options,
        )

    @property
    def enabled(self) -> bool:
        """Whether a worker is configured, reachable or not."""
        return self._http is not None

    @property
    def available(self) -> bool:
        """Whether the worker is worth calling now."""
        return self._http is not None and self._clock() >= self._retry_at

    def close(self) -> None:
        if self._http is not None:
            self._http.close()

    def _post(
        self,
        path: str,
        image: np.ndarray | bytes,
        parse: Callable[[Any], Any],
        form: dict[str, str] | None = None,
    ) -> Any:
        """The worker's parsed answer, or None when the local model must do it."""
        if not self.available:
            return None
        assert self._http is not None
        try:
            response = self._http.post(
                path,
                files={"file": ("image.jpg", encode_jpeg(image), "image/jpeg")},
                data=form,
            )
            response.raise_for_status()
            return parse(response.json())
        except httpx.TransportError as error:
            self._retry_at = self._clock() + RETRY_AFTER_SEC
            logger.warning(
                "Remote %s failed (%s), using local inference for %d s",
                path,
                type(error).__name__,
                RETRY_AFTER_SEC,
            )
        except httpx.HTTPStatusError as error:
            logger.warning(
                "Remote %s answered %d, using local inference",
                path,
                error.response.status_code,
            )
        except Exception:
            logger.warning(
                "Remote %s failed, using local inference", path, exc_info=True
            )
        return None

    def infer_reid(self, image: np.ndarray | bytes) -> np.ndarray | None:
        """The embedding of a person crop, or None when neither side can."""
        result = self._post("/infer/reid", image, _parse_reid)
        if result is not None:
            return result
        if self._local_reid is None:
            return None
        return self._local_reid(encode_jpeg(image))

    # CrossCameraMatcher's snapshot embedder calls this name
    embed = infer_reid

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
