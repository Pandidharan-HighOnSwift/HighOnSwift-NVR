"""Matches face embeddings from the GPU worker against enrolled people.

A person is enrolled with a file named after them in the enrolled faces folder:
a photo (<name>.jpg), embedded by the worker, or a saved embedding (<name>.npy).
Deleting the file removes them.
"""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from reid import cosine_similarity, l2_normalize
from remote_client import RemoteInferenceClient

logger = logging.getLogger("analytics-engine.faces")

DEFAULT_ENROLLED_DIR = "/data/enrolled_faces"
DEFAULT_MATCH_THRESHOLD = 0.45
UNKNOWN = "Unknown"
PHOTO_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
# how often the folder is looked at again, for new, changed and deleted files
REFRESH_SEC = 60.0
# the worker looks for a face in this top share of the image it is sent
HEAD_FRACTION = 0.35
MAX_PHOTO_SIDE = 640


@dataclass(frozen=True)
class FaceMatch:
    name: str
    # the best cosine similarity, 0 when nobody is enrolled
    similarity: float


def as_person_crop(photo: Image.Image) -> np.ndarray:
    """A BGR image that puts the whole photo in the worker's head area.

    The worker expects a person crop and only searches its top, which would cut
    a portrait in half. Black space below the photo keeps all of it in view.
    """
    photo = photo.convert("RGB")
    photo.thumbnail((MAX_PHOTO_SIDE, MAX_PHOTO_SIDE))
    height = math.ceil(photo.height / HEAD_FRACTION)
    canvas = np.zeros((height, photo.width, 3), dtype=np.uint8)
    canvas[: photo.height] = np.asarray(photo)[:, :, ::-1]
    return canvas


class EnrolledFaceMatcher:
    """The enrolled people's face embeddings."""

    def __init__(
        self,
        client: RemoteInferenceClient,
        directory: str | Path = DEFAULT_ENROLLED_DIR,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.directory = Path(directory)
        self.threshold = threshold
        self._client = client
        self._clock = clock
        self._next_refresh = 0.0
        # file path to (modified time, name, embedding or None if unusable)
        self._files: dict[Path, tuple[float, str, np.ndarray | None]] = {}

    def refresh(self) -> None:
        """Read the folder, embedding only new or changed files.

        A photo the worker could not be asked about is tried again next time.
        """
        self._next_refresh = self._clock() + REFRESH_SEC
        try:
            paths = sorted(self.directory.iterdir())
        except OSError:
            paths = []
        found: dict[Path, tuple[float, str, np.ndarray | None]] = {}
        for path in paths:
            suffix = path.suffix.lower()
            if suffix != ".npy" and suffix not in PHOTO_SUFFIXES:
                continue
            try:
                modified = path.stat().st_mtime
                known = self._files.get(path)
                if known is not None and known[0] == modified:
                    found[path] = known
                    continue
                if suffix == ".npy":
                    embedding = l2_normalize(np.load(path, allow_pickle=False))
                else:
                    with Image.open(path) as photo:
                        face = self._client.infer_face(as_person_crop(photo))
                    if face is None or not face.remote:
                        continue  # the worker is needed, so try again later
                    embedding = face.embedding
                    if embedding is None:
                        if face.face_detected:
                            # the worker lacks its recognition model
                            logger.warning("The worker could not embed %s", path.name)
                            continue
                        logger.warning("No face found in %s", path.name)
                found[path] = (modified, path.stem, embedding)
            except Exception:
                logger.warning("Could not enroll %s", path.name, exc_info=True)
        self._files = found

    def profiles(self) -> list[tuple[str, np.ndarray]]:
        """Who is enrolled, refreshing when it is due."""
        if self._clock() >= self._next_refresh:
            self.refresh()
        return [
            (name, embedding)
            for _, name, embedding in self._files.values()
            if embedding is not None
        ]

    def match(self, embedding: np.ndarray) -> FaceMatch:
        """The closest enrolled person, or Unknown below the threshold."""
        vector = l2_normalize(embedding)
        best_name, best = UNKNOWN, 0.0
        for name, candidate in self.profiles():
            if candidate.shape != vector.shape:
                continue  # from a different model
            similarity = cosine_similarity(vector, candidate)
            if similarity > best:
                best_name, best = name, similarity
        if best < self.threshold:
            return FaceMatch(UNKNOWN, best)
        return FaceMatch(best_name, best)
