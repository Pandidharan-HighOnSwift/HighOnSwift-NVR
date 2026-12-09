"""Face-hidden detection: a person whose face stays out of view.

This only asks whether a face is visible in the head area of a person crop,
using OpenCV's YuNet detector (MIT). It never identifies or compares faces.
"""

import logging
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("analytics-engine.face_hidden")

DEFAULT_MODEL_PATH = "/models/face_detection_yunet_2023mar.onnx"
DEFAULT_MIN_PERSON_HEIGHT_PX = 120
DEFAULT_CONFIRM_FRAMES = 2
DEFAULT_SCORE_THRESHOLD = 0.6
# the head is in the upper part of a person crop
HEAD_FRACTION = 0.35
# tracks remembered at once, so a stream of unfinished events cannot grow memory
MAX_TRACKS = 1000

# a head crop in, the score of each face found in it out
DetectFaces = Callable[[np.ndarray], Sequence[float]]


@dataclass
class _Track:
    no_face_streak: int = 0
    flagged: bool = False
    last_frame: Any = None


class FaceHiddenDetector:
    """Flags a person track whose face is missing in consecutive snapshots.

    Disabled with a warning when the YuNet weights are missing. Start-up never
    fails because of it.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        *,
        min_person_height_px: int = DEFAULT_MIN_PERSON_HEIGHT_PX,
        confirm_frames: int = DEFAULT_CONFIRM_FRAMES,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
        detect_faces: DetectFaces | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_person_height_px = min_person_height_px
        self.confirm_frames = confirm_frames
        self.score_threshold = score_threshold
        self._tracks: OrderedDict[str, _Track] = OrderedDict()
        self._detect_faces = detect_faces or self._load_yunet()

    @property
    def enabled(self) -> bool:
        return self._detect_faces is not None

    def _load_yunet(self) -> DetectFaces | None:
        if not self.model_path.is_file():
            logger.warning(
                "Face-hidden detection is disabled: YuNet weights not found at %s. "
                "Mount face_detection_yunet_2023mar.onnx there to enable it.",
                self.model_path,
            )
            return None
        try:
            import cv2

            detector = cv2.FaceDetectorYN.create(
                str(self.model_path), "", (320, 320), self.score_threshold, 0.3, 5000
            )
        except Exception:
            logger.warning(
                "Face-hidden detection is disabled: could not load %s",
                self.model_path,
                exc_info=True,
            )
            return None

        def detect(head: np.ndarray) -> list[float]:
            height, width = head.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(head)
            # each row is box, five landmarks and the score last
            return [] if faces is None else [float(row[-1]) for row in faces]

        return detect

    def _track(self, track_id: str) -> _Track:
        track = self._tracks.get(track_id)
        if track is None:
            track = self._tracks[track_id] = _Track()
            while len(self._tracks) > MAX_TRACKS:
                self._tracks.popitem(last=False)
        else:
            self._tracks.move_to_end(track_id)
        return track

    def forget(self, track_id: str) -> None:
        """Drop what is remembered about a finished track."""
        self._tracks.pop(track_id, None)

    def should_check(self, track_id: str, frame_id: Any = None) -> bool:
        """Whether a snapshot is worth fetching: not flagged, not seen already."""
        track = self._tracks.get(track_id)
        if track is None:
            return True
        if track.flagged:
            return False
        return frame_id is None or track.last_frame != frame_id

    def observe(self, track_id: str, crop: np.ndarray, frame_id: Any = None) -> bool:
        """Check a snapshot of a person. True when face_hidden is confirmed.

        Args:
            track_id: The tracked object, such as Frigate's event id
            crop: BGR image of the person, cropped to their bounding box
            frame_id: Identifies the frame, such as its time. A frame already
                seen for this track is not counted again.

        A crop shorter than min_person_height_px is ignored: it neither counts
        as a missing face nor resets the count. Once confirm_frames checked
        snapshots in a row show no face (score >= the threshold), this returns
        True, once per track. Any face resets the count.
        """
        if self._detect_faces is None:
            return False
        height = crop.shape[0]
        if height < self.min_person_height_px:
            return False

        track = self._track(track_id)
        if frame_id is not None:
            if track.last_frame == frame_id:
                return False
            track.last_frame = frame_id

        head = crop[: max(1, int(height * HEAD_FRACTION))]
        try:
            scores = self._detect_faces(head)
        except Exception:
            logger.warning("Face-hidden check failed", exc_info=True)
            return False

        if any(score >= self.score_threshold for score in scores):
            track.no_face_streak = 0
            return False
        track.no_face_streak += 1
        if track.no_face_streak >= self.confirm_frames and not track.flagged:
            track.flagged = True
            return True
        return False
