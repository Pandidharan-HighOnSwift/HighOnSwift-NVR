"""ByteTrack object tracker.

A NumPy/SciPy implementation of the BYTE association method (Zhang et al.,
ECCV 2022). Confident detections are matched to tracks first. Weak detections,
typically occluded or blurred objects, are then used only to continue tracks
that were left unmatched.
"""

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from frigate.config import DetectConfig
from frigate.track.centroid_tracker import CentroidTracker

# detections at or above this, and the object's min_score, can match any track
# and start new ones
HIGH_SCORE = 0.5
# detections below this are ignored
LOW_SCORE = 0.15

# minimum overlap between a predicted track box and a detection
HIGH_MATCH_IOU = 0.2
LOW_MATCH_IOU = 0.5

# Kalman noise, relative to the box height
POSITION_NOISE = 1 / 20
VELOCITY_NOISE = 1 / 160

Detection = tuple[str, float, tuple[int, int, int, int], int, float, tuple]


def _to_measurement(box: tuple[float, float, float, float]) -> np.ndarray:
    """[x1, y1, x2, y2] to [center x, center y, aspect ratio, height]."""
    width = max(box[2] - box[0], 1)
    height = max(box[3] - box[1], 1)
    return np.array(
        [box[0] + width / 2, box[1] + height / 2, width / height, height],
        dtype=np.float64,
    )


class KalmanBoxFilter:
    """Constant velocity Kalman filter over one bounding box.

    The state is the measurement followed by its per frame velocity.
    """

    def __init__(self, box: tuple[int, int, int, int]) -> None:
        measurement = _to_measurement(box)
        height = measurement[3]

        self.mean = np.concatenate([measurement, np.zeros(4)])
        self.covariance = np.diag(
            np.square(
                self._noise(height, 2 * POSITION_NOISE, 1e-2)
                + self._noise(height, 10 * VELOCITY_NOISE, 1e-5)
            )
        )
        self.transition = np.eye(8)
        self.transition[:4, 4:] = np.eye(4)
        self.projection = np.eye(4, 8)

    @staticmethod
    def _noise(height: float, weight: float, aspect: float) -> list[float]:
        return [weight * height, weight * height, aspect, weight * height]

    @property
    def box(self) -> np.ndarray:
        center_x, center_y, aspect, height = self.mean[:4]
        height = max(height, 1)
        width = max(aspect * height, 1)
        return np.array(
            [
                center_x - width / 2,
                center_y - height / 2,
                center_x + width / 2,
                center_y + height / 2,
            ]
        )

    def predict(self, lost: bool) -> None:
        # a box that is no longer seen should keep moving, but not keep resizing
        if lost:
            self.mean[7] = 0

        height = max(self.mean[3], 1)
        process_noise = np.diag(
            np.square(
                self._noise(height, POSITION_NOISE, 1e-2)
                + self._noise(height, VELOCITY_NOISE, 1e-5)
            )
        )
        self.mean = self.transition @ self.mean
        self.covariance = (
            self.transition @ self.covariance @ self.transition.T + process_noise
        )

    def update(self, box: tuple[int, int, int, int]) -> None:
        height = max(self.mean[3], 1)
        measurement_noise = np.diag(
            np.square(self._noise(height, POSITION_NOISE, 1e-1))
        )
        projected_covariance = (
            self.projection @ self.covariance @ self.projection.T + measurement_noise
        )
        gain = np.linalg.solve(
            projected_covariance, self.projection @ self.covariance
        ).T
        self.mean = self.mean + gain @ (
            _to_measurement(box) - self.projection @ self.mean
        )
        self.covariance = self.covariance - gain @ projected_covariance @ gain.T


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union of two sets of xyxy boxes."""
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersection = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(boxes_a[:, 2:] - boxes_a[:, :2], axis=1)
    area_b = np.prod(boxes_b[:, 2:] - boxes_b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None, :] - intersection
    overlap: np.ndarray = intersection / np.maximum(union, 1e-9)
    return overlap


class ByteTracker(CentroidTracker):
    """Tracker with the CentroidTracker interface and BYTE association.

    A track that stops matching is kept, and keeps being predicted, for
    max_disappeared frames before it is removed.
    """

    def __init__(
        self, config: DetectConfig, min_scores: dict[str, float] | None = None
    ) -> None:
        super().__init__(config)
        self.filters: dict[str, KalmanBoxFilter] = {}
        # the configured min_score of each label
        self.min_scores: dict[str, float] = min_scores or {}

    def start_score(self, label: str) -> float:
        """Lowest score of a detection that can start a track for this label."""
        return max(HIGH_SCORE, self.min_scores.get(label, HIGH_SCORE))

    def register(self, obj: dict[str, Any]) -> None:
        super().register(obj)
        self.filters[obj["id"]] = KalmanBoxFilter(obj["box"])

    def deregister(self, id: str) -> None:
        super().deregister(id)
        del self.filters[id]

    def reset(self) -> None:
        super().reset()
        self.filters.clear()

    def _set_estimate(self, id: str) -> None:
        """Store the filtered box and the per frame velocity of its corners."""
        width, height = self.detect_config.width, self.detect_config.height
        # filled in from the stream when the config loads, before any frame
        assert width is not None and height is not None

        kalman = self.filters[id]
        x1, y1, x2, y2 = kalman.box
        estimate = (
            max(0, int(x1)),
            max(0, int(y1)),
            min(width - 1, int(x2)),
            min(height - 1, int(y2)),
        )
        obj = self.tracked_objects[id]

        # a prediction that has left the frame is not usable as a region
        if estimate[0] < estimate[2] and estimate[1] < estimate[3]:
            obj["estimate"] = estimate

        _, _, aspect, height = kalman.mean[:4]
        center_x, center_y, aspect_rate, height_rate = kalman.mean[4:]
        width_rate = aspect_rate * height + aspect * height_rate
        obj["estimate_velocity"] = np.array(
            [
                [center_x - width_rate / 2, center_y - height_rate / 2],
                [center_x + width_rate / 2, center_y + height_rate / 2],
            ]
        )

    def _match(
        self, ids: list[str], detections: list[dict[str, Any]], min_iou: float
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Update the tracks that match a detection.

        Returns:
            The track ids and the detections that were left unmatched
        """
        if not ids or not detections:
            return ids, detections

        overlap = iou_matrix(
            np.array([self.filters[id].box for id in ids]),
            np.array([d["box"] for d in detections], dtype=np.float64),
        )
        # a prohibitive cost keeps a poor pair from displacing a good one
        cost = np.where(overlap >= min_iou, 1 - overlap, 1e5)
        matched_ids: set[str] = set()
        matched_detections: set[int] = set()

        for row, col in zip(*linear_sum_assignment(cost)):
            if overlap[row, col] < min_iou:
                continue

            id = ids[row]
            matched_ids.add(id)
            matched_detections.add(col)
            self.filters[id].update(detections[col]["box"])
            # this may remove the track if it has been stationary for too long
            self.update(id, detections[col])

            if id in self.tracked_objects:
                self._set_estimate(id)

        return (
            [id for id in ids if id not in matched_ids],
            [d for i, d in enumerate(detections) if i not in matched_detections],
        )

    def match_and_update(
        self,
        frame_name: str,
        frame_time: float,
        detections: list[Detection],
    ) -> None:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for label, score, box, area, ratio, region in detections:
            if score < LOW_SCORE:
                continue

            groups[label].append(
                {
                    "label": label,
                    "score": score,
                    "box": box,
                    "area": area,
                    "ratio": ratio,
                    "region": region,
                    "centroid": (
                        int((box[0] + box[2]) / 2),
                        int((box[1] + box[3]) / 2),
                    ),
                    "frame_time": frame_time,
                }
            )

        tracks: dict[str, list[str]] = defaultdict(list)

        for id, obj in self.tracked_objects.items():
            tracks[obj["label"]].append(id)
            self.filters[id].predict(lost=self.disappeared[id] > 0)
            # unmatched tracks keep the prediction as their estimate
            self._set_estimate(id)

        for label in tracks.keys() | groups.keys():
            start_score = self.start_score(label)
            high = [d for d in groups.get(label, []) if d["score"] >= start_score]
            low = [d for d in groups.get(label, []) if d["score"] < start_score]

            unmatched, new_detections = self._match(
                tracks.get(label, []), high, HIGH_MATCH_IOU
            )

            # weak detections only continue tracks seen on the previous frame,
            # and never start new ones
            # split before matching, which may remove a stationary track
            recent = [id for id in unmatched if self.disappeared[id] == 0]
            lost = [id for id in unmatched if self.disappeared[id] > 0]
            still_recent, _ = self._match(recent, low, LOW_MATCH_IOU)

            for id in still_recent + lost:
                if self.disappeared[id] >= self.max_disappeared:
                    self.deregister(id)
                else:
                    self.disappeared[id] += 1

            for detection in new_detections:
                self.register(detection)
