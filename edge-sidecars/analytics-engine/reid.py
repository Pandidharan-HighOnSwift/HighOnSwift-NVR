"""Cross-camera person re-identification with OSNet embeddings.

OSNet x0.25 (MIT) turns a person crop into an L2-normalized vector. People
whose vectors are close, within a time window, share one global person id such
as "P-001", and their moves between cameras form a journey.
"""

import io
import logging
import threading
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any

import numpy as np
from formatter import get_display_tz, to_utc_timestamp
from PIL import Image
from store import LogRow, LogStore

logger = logging.getLogger("analytics-engine.reid")

DEFAULT_MODEL_PATH = "/models/osnet_x0_25.onnx"
DEFAULT_WINDOW_MINUTES = 30.0
DEFAULT_THRESHOLD = 0.65

# the model takes RGB crops of 128 wide by 256 high
INPUT_WIDTH = 128
INPUT_HEIGHT = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# best shot cropped to the person, as the cloud payload does
SNAPSHOT_QUERY = "crop=1&bbox=0&timestamp=0&height=320&quality=70"
MAX_IMAGE_BYTES = 5_000_000


def l2_normalize(vector: Any) -> np.ndarray:
    """A flat float32 copy scaled to unit length. A zero vector stays zero."""
    flat = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    if norm == 0.0:
        return flat
    return (flat / norm).astype(np.float32)


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(first, second) / denominator)


def embedding_to_blob(embedding: np.ndarray) -> bytes:
    return np.asarray(embedding, dtype="<f4").tobytes()


def embedding_from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4")


def parse_utc_timestamp(value: str) -> float:
    """Unix time of an ISO-8601 UTC timestamp, such as 2026-12-09T08:30:00.000Z."""
    return datetime.fromisoformat(value).timestamp()


class OSNetEmbedder:
    """Runs the OSNet ONNX model on the CPU.

    A missing or unreadable weight file disables it with a warning. Start-up
    never fails because of it.
    """

    def __init__(
        self, model_path: str | Path = DEFAULT_MODEL_PATH, session: Any = None
    ) -> None:
        self.model_path = Path(model_path)
        self._session: Any = None
        self._input_name = ""
        self._batch_size = 1
        if session is not None:
            self._attach(session)
        else:
            self._load()

    @property
    def enabled(self) -> bool:
        return self._session is not None

    def _attach(self, session: Any) -> None:
        self._session = session
        model_input = session.get_inputs()[0]
        self._input_name = model_input.name
        # some exports only take a fixed number of images at a time, such as 16
        shape = getattr(model_input, "shape", None)
        batch = shape[0] if shape else None
        self._batch_size = batch if isinstance(batch, int) and batch > 1 else 1

    def _load(self) -> None:
        if not self.model_path.is_file():
            logger.warning(
                "Re-ID is disabled: OSNet weights not found at %s. "
                "Mount osnet_x0_25.onnx there to enable it.",
                self.model_path,
            )
            return
        try:
            import onnxruntime

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = 1
            session = onnxruntime.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception:
            logger.warning(
                "Re-ID is disabled: could not load %s",
                self.model_path,
                exc_info=True,
            )
            return
        self._attach(session)

    @staticmethod
    def preprocess(image: bytes) -> np.ndarray:
        """Encoded image bytes to a (1, 3, 256, 128) ImageNet-normalized tensor."""
        with Image.open(io.BytesIO(image)) as opened:
            rgb = opened.convert("RGB").resize(
                (INPUT_WIDTH, INPUT_HEIGHT), Image.Resampling.BILINEAR
            )
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0
        normalized = (pixels - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[np.newaxis])

    def embed(self, image: bytes) -> np.ndarray | None:
        """The L2-normalized embedding of a person crop, or None.

        None when Re-ID is disabled or the image could not be processed.
        """
        if self._session is None:
            return None
        try:
            tensor = self.preprocess(image)
            if self._batch_size > 1:
                padding = ((0, self._batch_size - 1), (0, 0), (0, 0), (0, 0))
                tensor = np.pad(tensor, padding)
            output = self._session.run(None, {self._input_name: tensor})[0]
            # the first row is the person, any others are padding
            return l2_normalize(output[:1])
        except Exception:
            logger.warning("Re-ID could not embed an image", exc_info=True)
            return None


@dataclass(frozen=True)
class MatchResult:
    person_id: str
    is_new: bool
    similarity: float | None
    # the person's sighting just before this one, None if there is none
    previous: LogRow | None
    # a known person, now on a different camera than where they were last seen
    cross_camera: bool

    @property
    def previous_camera(self) -> str | None:
        return self.previous["camera"] if self.previous else None


class CrossCameraMatcher:
    """Links person sightings to global person ids."""

    def __init__(
        self,
        store: LogStore,
        window_minutes: float = DEFAULT_WINDOW_MINUTES,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self._store = store
        self.window_minutes = window_minutes
        self.threshold = threshold
        self._lock = threading.Lock()

    def observe(
        self,
        embedding: Any,
        *,
        camera: str,
        event_id: str,
        seen_at_utc: str,
        snapshot_url: str | None = None,
        cross_camera_only: bool = False,
    ) -> MatchResult | None:
        """Assign a new sighting to a person and store it.

        The person is the best match among sightings in the window before
        seen_at_utc whose cosine similarity reaches the threshold, else a new
        person. Returns None for an event that was already stored or an unusable
        embedding. With cross_camera_only, also returns None, and stores nothing,
        unless it is a known person arriving from another camera.
        """
        vector = l2_normalize(embedding)
        if not vector.any() or not np.isfinite(vector).all():
            logger.warning("Re-ID skipped event %s: unusable embedding", event_id)
            return None

        with self._lock:
            if self._store.has_sighting(event_id):
                return None
            person_id, similarity = self._best_match(vector, seen_at_utc)
            previous = None
            if person_id is not None:
                earlier = [
                    sighting
                    for sighting in self._store.person_sightings(person_id)
                    if sighting["seen_at_utc"] <= seen_at_utc
                ]
                previous = earlier[-1] if earlier else None
            cross_camera = previous is not None and previous["camera"] != camera
            if cross_camera_only and not cross_camera:
                return None
            if person_id is None:
                person_id = self._store.create_person(seen_at_utc, camera)
            self._store.add_sighting(
                person_id=person_id,
                camera=camera,
                event_id=event_id,
                seen_at_utc=seen_at_utc,
                embedding_blob=embedding_to_blob(vector),
                snapshot_url=snapshot_url,
            )

        return MatchResult(
            person_id=person_id,
            is_new=similarity is None,
            similarity=similarity,
            previous=previous,
            cross_camera=cross_camera,
        )

    def _best_match(
        self, vector: np.ndarray, seen_at_utc: str
    ) -> tuple[str | None, float | None]:
        cutoff = to_utc_timestamp(
            parse_utc_timestamp(seen_at_utc) - self.window_minutes * 60
        )
        best_person: str | None = None
        best_similarity = -1.0
        for sighting in self._store.recent_sightings(cutoff):
            candidate = embedding_from_blob(sighting["embedding_blob"])
            if candidate.shape != vector.shape:
                continue  # from a different model
            similarity = cosine_similarity(vector, candidate)
            if similarity > best_similarity:
                best_person = sighting["person_id"]
                best_similarity = similarity
        if best_person is not None and best_similarity >= self.threshold:
            return best_person, best_similarity
        return None, None


def build_hops(sightings: Sequence[LogRow]) -> list[LogRow]:
    """The cameras a person passed, oldest first.

    Sightings in a row on the same camera are one hop, at the first one's time.
    """
    hops: list[LogRow] = []
    for sighting in sorted(sightings, key=lambda s: (s["seen_at_utc"], s["id"])):
        if hops and hops[-1]["camera"] == sighting["camera"]:
            continue
        hops.append(
            {
                "camera": sighting["camera"],
                "seen_at_utc": sighting["seen_at_utc"],
                "event_id": sighting["event_id"],
                "snapshot_url": sighting["snapshot_url"],
            }
        )
    return hops


def format_journey_summary(
    person_id: str, hops: Sequence[LogRow], tz: tzinfo | None = None
) -> str:
    """ "Person #P-001: cam1 (10:14:02) → cam2 (10:15:18)", in local time."""
    zone = tz or get_display_tz()
    steps = " → ".join(
        f"{hop['camera']} "
        f"({datetime.fromisoformat(hop['seen_at_utc']).astimezone(zone):%H:%M:%S})"
        for hop in hops
    )
    return f"Person #{person_id}: {steps}"


def describe_journey(
    person_id: str, sightings: Sequence[LogRow], tz: tzinfo | None = None
) -> LogRow:
    hops = build_hops(sightings)
    return {
        "person_id": person_id,
        "last_seen_at_utc": max(s["seen_at_utc"] for s in sightings),
        "hops": hops,
        "summary": format_journey_summary(person_id, hops, tz),
    }


def fetch_image(url: str, timeout: float = 3.0) -> bytes | None:
    """Download an image. None if it is not available."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.read(MAX_IMAGE_BYTES)
    except (OSError, ValueError):
        logger.warning("Re-ID could not fetch %s", url)
        return None


def make_snapshot_embedder(
    embedder: OSNetEmbedder, frigate_url: str
) -> Callable[[LogRow], np.ndarray | None]:
    """An embed_person function: log entry in, its person crop's embedding out."""

    def embed_person(entry: LogRow) -> np.ndarray | None:
        path = entry.get("snapshot_url")
        if not path:
            return None
        image = fetch_image(f"{frigate_url.rstrip('/')}{path}?{SNAPSHOT_QUERY}")
        return embedder.embed(image) if image else None

    return embed_person
