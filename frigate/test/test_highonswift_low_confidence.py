import importlib
import queue
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.config import FrigateConfig, ModelConfig
from frigate.object_detection.base import DEFAULT_DETECTION_THRESHOLD
from frigate.track.byte_tracker import ByteTracker
from frigate.track.centroid_tracker import CentroidTracker
from frigate.util.object import create_empty_regions_grid, reduce_detections

# the package exports a function with the same name as this module
video = importlib.import_module("frigate.video.detect")

FRAME_SHAPE = (720, 1280)
MOTION_BOX = (500, 200, 600, 450)
# the object, in frame coordinates, away from the edges of the regions around it
OBJECT_BOX = (500, 220, 600, 440)
OBJECT_REGION = (390, 165, 710, 485)


def tensor_input_is_region():
    """Make the detector's input the region, so it can place the object in it."""
    return patch.object(
        video,
        "create_tensor_input",
        side_effect=lambda frame, model_config, region: region,
    )


class FakeDetector:
    """Returns the given (label, score) pairs for the current frame at OBJECT_BOX."""

    def __init__(self, frames: list[list[tuple[str, float]]]) -> None:
        self.frames = frames
        self.frame = 0
        self.thresholds: list[float] = []
        self.fps = MagicMock()

    def detect(
        self, region: tuple, threshold: float = DEFAULT_DETECTION_THRESHOLD
    ) -> list:
        self.thresholds.append(threshold)
        size = region[2] - region[0]
        x1, y1, x2, y2 = OBJECT_BOX
        # detectors return ymin, xmin, ymax, xmax relative to the region
        box = (
            (y1 - region[1]) / size,
            (x1 - region[0]) / size,
            (y2 - region[1]) / size,
            (x2 - region[0]) / size,
        )
        return [
            (label, score, box)
            for label, score in self.frames[self.frame]
            if score >= threshold
        ]


def camera_config(tracker_type: str, objects: dict | None = None):
    camera = {
        "ffmpeg": {"inputs": [{"path": "rtsp://cam/detect", "roles": ["detect"]}]},
        "detect": {
            "enabled": True,
            "width": FRAME_SHAPE[1],
            "height": FRAME_SHAPE[0],
            "tracker_type": tracker_type,
        },
    }

    if objects:
        camera["objects"] = objects

    return FrigateConfig(mqtt={"host": "mqtt"}, cameras={"front": camera}).cameras[
        "front"
    ]


def run_pipeline(
    tracker_type: str,
    frames: list[list[tuple[str, float]]],
    objects: dict | None = None,
) -> tuple[CentroidTracker, list[list[tuple]], FakeDetector]:
    """Run the camera frame loop and record what reaches the tracker."""
    config = camera_config(tracker_type, objects)
    tracker = video.create_object_tracker(config, MagicMock())
    detector = FakeDetector(frames)
    received: list[list[tuple]] = []
    match_and_update = tracker.match_and_update

    def spy(frame_name: str, frame_time: float, detections: list) -> None:
        received.append(list(detections))
        match_and_update(frame_name, frame_time, detections)

    tracker.match_and_update = spy

    frame_queue: queue.Queue = queue.Queue()

    for i in range(len(frames)):
        frame_queue.put((f"frame{i}", 1000 + i / 5))

    def get_frame(frame_name: str, shape: tuple) -> np.ndarray:
        detector.frame = int(frame_name.removeprefix("frame"))
        return np.zeros((1, 1), np.uint8)

    frame_manager = MagicMock()
    frame_manager.get.side_effect = get_frame
    motion = MagicMock()
    motion.detect.return_value = [MOTION_BOX]
    motion.is_calibrating.return_value = False
    output = MagicMock()
    output.full.return_value = False

    with (
        patch.object(video, "CameraConfigUpdateSubscriber") as subscriber,
        tensor_input_is_region(),
    ):
        subscriber.return_value.check_for_updates.return_value = {}
        video.process_frames(
            MagicMock(), frame_queue, FRAME_SHAPE, ModelConfig(), config,
            frame_manager, motion, detector, tracker, output, MagicMock(),
            threading.Event(), MagicMock(), create_empty_regions_grid(),
            exit_on_empty=True,
        )  # fmt: skip

    return tracker, received, detector


def scores(received: list[list[tuple]]) -> list[list[float]]:
    return [[d[1] for d in detections] for detections in received]


class TestWeakDetectionsReachTracker(unittest.TestCase):
    frames = [[("person", 0.85)], [("person", 0.25)], [("person", 0.25)]]

    def test_bytetrack_receives_weak_detection(self) -> None:
        tracker, received, detector = run_pipeline("bytetrack", self.frames)

        self.assertEqual(scores(received), [[0.85], [0.25], [0.25]])
        self.assertEqual(set(detector.thresholds), {video.BYTETRACK_SCORE_FLOOR})
        self.assertEqual(len(tracker.tracked_objects), 1)
        obj = next(iter(tracker.tracked_objects.values()))
        self.assertEqual(obj["score"], 0.25)
        self.assertEqual(tracker.disappeared[obj["id"]], 0)

    def test_centroid_filters_weak_detection(self) -> None:
        tracker, received, detector = run_pipeline("centroid", self.frames)

        self.assertEqual(scores(received), [[0.85], [], []])
        self.assertEqual(set(detector.thresholds), {DEFAULT_DETECTION_THRESHOLD})
        obj = next(iter(tracker.tracked_objects.values()))
        self.assertEqual(obj["score"], 0.85)
        self.assertEqual(tracker.disappeared[obj["id"]], 2)

    def test_detections_below_floor_never_reach_tracker(self) -> None:
        _, received, _ = run_pipeline(
            "bytetrack", [[("person", 0.85)], [("person", 0.19)]]
        )

        self.assertEqual(scores(received), [[0.85], []])


class TestWeakDetectionsDoNotStartTracks(unittest.TestCase):
    def test_default_min_score(self) -> None:
        tracker, received, _ = run_pipeline(
            "bytetrack", [[("person", 0.49)], [("person", 0.3)]]
        )

        self.assertEqual(scores(received), [[0.49], [0.3]])
        self.assertEqual(tracker.tracked_objects, {})

    def test_min_score_above_half(self) -> None:
        tracker, received, _ = run_pipeline(
            "bytetrack",
            [
                [("person", 0.6)],
                [("person", 0.6)],
                [("person", 0.9)],
                [("person", 0.6)],
            ],
            objects={
                "track": ["person"],
                "filters": {"person": {"min_score": 0.7, "threshold": 0.8}},
            },
        )

        self.assertEqual(tracker.min_scores["person"], 0.7)
        # the 0.6 detections reach the tracker, but only the 0.9 one starts a track
        self.assertEqual(scores(received), [[0.6], [0.6], [0.9], [0.6]])
        self.assertEqual(len(tracker.tracked_objects), 1)
        obj = next(iter(tracker.tracked_objects.values()))
        self.assertEqual(obj["start_time"], 1000 + 2 / 5)
        # and a 0.6 detection then continues it
        self.assertEqual(obj["score"], 0.6)
        self.assertEqual(tracker.disappeared[obj["id"]], 0)

    def test_tracker_start_score(self) -> None:
        tracker = ByteTracker(
            camera_config("bytetrack").detect, {"person": 0.7, "car": 0.3}
        )

        self.assertEqual(tracker.start_score("person"), 0.7)
        # a lower min_score does not lower the start score
        self.assertEqual(tracker.start_score("car"), 0.5)
        self.assertEqual(tracker.start_score("dog"), 0.5)


class TestAttributesKeepCutoffs(unittest.TestCase):
    def test_detect(self) -> None:
        detector = FakeDetector([[("person", 0.3), ("face", 0.3), ("face", 0.45)]])

        with tensor_input_is_region():
            detections = video.detect(
                camera_config("bytetrack").detect,
                detector,
                None,
                ModelConfig(),
                OBJECT_REGION,
                ["person", "face"],
                {},
                video.BYTETRACK_SCORE_FLOOR,
                ["face"],
            )

        self.assertEqual(
            [(d[0], d[1]) for d in detections], [("person", 0.3), ("face", 0.45)]
        )

    def test_nms(self) -> None:
        region = (0, 0, 720, 720)
        detections = [
            ("person", 0.45, (100, 100, 200, 350), 25000, 0.4, region),
            ("face", 0.45, (400, 100, 450, 150), 2500, 1.0, region),
        ]

        reduced = reduce_detections(FRAME_SHAPE, detections, 0.2, ["face"])

        self.assertEqual([d[0] for d in reduced], ["person"])


class TestRegionEdgeBoxes(unittest.TestCase):
    # touches the left edge of its region, which is not on the frame edge
    weak_edge = ("person", 0.3, (100, 100, 200, 350), 25000, 0.4, (100, 50, 500, 450))
    strong = ("person", 0.55, (102, 100, 202, 350), 25000, 0.4, (0, 0, 720, 720))

    def test_weak_edge_box_does_not_replace_stronger_one(self) -> None:
        for detections in (
            [self.weak_edge, self.strong],
            [self.strong, self.weak_edge],
        ):
            reduced = reduce_detections(FRAME_SHAPE, detections, 0.2, [])

            self.assertEqual(reduced, [self.strong])

    def test_weak_edge_box_alone_is_kept(self) -> None:
        self.assertEqual(
            reduce_detections(FRAME_SHAPE, [self.weak_edge], 0.2, []), [self.weak_edge]
        )

    def test_strong_edge_box_still_scored_as_edge(self) -> None:
        strong_edge = ("person", 0.9, *self.weak_edge[2:])

        # 0.9 at the region edge counts as 0.6, so the 0.65 box wins
        stronger = ("person", 0.65, *self.strong[2:])
        reduced = reduce_detections(FRAME_SHAPE, [strong_edge, stronger], 0.2, [])

        self.assertEqual(reduced, [stronger])

    def test_without_floor_is_unchanged(self) -> None:
        weak_center = ("person", 0.3, *self.strong[2:])

        # without a floor, an edge box still counts as 0.6 whatever its score
        self.assertEqual(
            reduce_detections(FRAME_SHAPE, [self.weak_edge]), [self.weak_edge]
        )
        self.assertEqual(reduce_detections(FRAME_SHAPE, [weak_center]), [])
        self.assertEqual(
            reduce_detections(FRAME_SHAPE, [self.weak_edge, self.strong]),
            [self.weak_edge],
        )


if __name__ == "__main__":
    unittest.main()
