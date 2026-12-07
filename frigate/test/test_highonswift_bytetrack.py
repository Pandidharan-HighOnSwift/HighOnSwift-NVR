import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from frigate.config import DetectConfig, FrigateConfig, ModelConfig
from frigate.track.byte_tracker import ByteTracker
from frigate.track.centroid_tracker import CentroidTracker
from frigate.track.tracked_object import TrackedObject
from frigate.video.detect import create_object_tracker

Box = tuple[int, int, int, int]


def person_box(x: int, y: int = 200) -> Box:
    return (x, y, x + 100, y + 250)


def detection(box: Box, score: float = 0.85, label: str = "person") -> tuple:
    area = (box[2] - box[0]) * (box[3] - box[1])
    ratio = (box[2] - box[0]) / (box[3] - box[1])
    return (label, score, box, area, ratio, (0, 0, 1280, 720))


class TestByteTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = 0
        self.tracker = self.make_tracker()

    def make_tracker(
        self, max_disappeared: int = 5, **stationary: object
    ) -> ByteTracker:
        return ByteTracker(
            DetectConfig(
                width=1280,
                height=720,
                max_disappeared=max_disappeared,
                stationary={"threshold": 50, "interval": 50, **stationary},
            )
        )

    def step(self, *detections: tuple) -> None:
        self.frame += 1
        self.tracker.match_and_update(
            f"frame{self.frame}", 1000 + self.frame / 5, list(detections)
        )

    def only_id(self) -> str:
        self.assertEqual(len(self.tracker.tracked_objects), 1)
        return next(iter(self.tracker.tracked_objects))

    def test_track_id_persists_while_moving(self) -> None:
        self.step(detection(person_box(100)))
        track_id = self.only_id()

        for i in range(1, 20):
            box = person_box(100 + 30 * i, 200 + 5 * i)
            self.step(detection(box))

            self.assertEqual(self.only_id(), track_id)
            self.assertEqual(self.tracker.tracked_objects[track_id]["box"], box)

    def test_track_recovers_from_low_confidence(self) -> None:
        for i in range(5):
            self.step(detection(person_box(100 + 20 * i), 0.85))

        track_id = self.only_id()

        for i in range(5, 7):
            self.step(detection(person_box(100 + 20 * i), 0.25))

            self.assertEqual(self.only_id(), track_id)
            self.assertEqual(self.tracker.tracked_objects[track_id]["score"], 0.25)
            self.assertEqual(self.tracker.disappeared[track_id], 0)

        self.step(detection(person_box(240), 0.85))

        self.assertEqual(self.only_id(), track_id)
        self.assertEqual(self.tracker.tracked_objects[track_id]["score"], 0.85)

    def test_crossing_objects_keep_their_ids(self) -> None:
        def left(i: int) -> Box:
            return person_box(100 + 25 * i, 200)

        def right(i: int) -> Box:
            return person_box(600 - 25 * i, 215)

        self.step(detection(left(0)), detection(right(0)))
        ids = {
            obj["box"]: track_id
            for track_id, obj in self.tracker.tracked_objects.items()
        }
        left_id, right_id = ids[left(0)], ids[right(0)]
        self.assertNotEqual(left_id, right_id)

        # the two boxes pass fully through each other at frame 10
        for i in range(1, 21):
            # order of the detections must not matter
            detections = [detection(left(i)), detection(right(i))]
            self.step(*(detections if i % 2 else detections[::-1]))

            self.assertEqual(set(self.tracker.tracked_objects), {left_id, right_id})
            self.assertEqual(self.tracker.tracked_objects[left_id]["box"], left(i))
            self.assertEqual(self.tracker.tracked_objects[right_id]["box"], right(i))

    def test_lost_track_is_recovered_within_buffer(self) -> None:
        for i in range(8):
            self.step(detection(person_box(100 + 30 * i)))

        track_id = self.only_id()

        for _ in range(3):
            self.step()

        self.assertEqual(self.tracker.disappeared[track_id], 3)

        # reappears where its motion would have carried it
        self.step(detection(person_box(100 + 30 * 11)))

        self.assertEqual(self.only_id(), track_id)
        self.assertEqual(self.tracker.disappeared[track_id], 0)

    def test_lost_track_is_removed_after_buffer(self) -> None:
        self.step(detection(person_box(100)))

        for _ in range(5):
            self.step()

        self.only_id()
        self.step()

        self.assertEqual(self.tracker.tracked_objects, {})
        self.assertEqual(self.tracker.disappeared, {})
        self.assertEqual(self.tracker.positions, {})
        self.assertEqual(self.tracker.filters, {})

    def test_weak_detections_do_not_start_tracks(self) -> None:
        self.step(
            detection(person_box(100), 0.49),
            detection(person_box(600), 0.15),
        )

        self.assertEqual(self.tracker.tracked_objects, {})

    def test_detections_below_floor_are_ignored(self) -> None:
        self.step(detection(person_box(100)))
        track_id = self.only_id()

        self.step(detection(person_box(100), 0.14))

        self.assertEqual(self.tracker.disappeared[track_id], 1)

    def test_labels_are_not_matched_to_each_other(self) -> None:
        self.step(detection(person_box(100)))
        track_id = self.only_id()

        self.step(detection(person_box(100), label="car"))

        self.assertEqual(len(self.tracker.tracked_objects), 2)
        self.assertEqual(self.tracker.disappeared[track_id], 1)

    def test_stationary_track_expiring_on_weak_detection(self) -> None:
        self.tracker = self.make_tracker(threshold=1, max_frames={"default": 1})

        for _ in range(4):
            self.step(detection(person_box(100)))

        self.only_id()
        self.step(detection(person_box(100), 0.25))

        self.assertEqual(self.tracker.tracked_objects, {})
        self.assertEqual(self.tracker.filters, {})


class TestTrackerEstimates(unittest.TestCase):
    """The camera process and speed zones read these from every tracked object."""

    def run_frames(self, tracker: CentroidTracker, *frames: list) -> dict:
        for i, detections in enumerate(frames):
            tracker.match_and_update(f"frame{i}", 1000 + i / 5, detections)

        self.assertEqual(len(tracker.tracked_objects), 1)
        return next(iter(tracker.tracked_objects.values()))

    def config(self) -> DetectConfig:
        return DetectConfig(
            width=1280,
            height=720,
            max_disappeared=5,
            stationary={"threshold": 50, "interval": 50},
        )

    def moving(self, frames: int) -> list:
        return [[detection(person_box(100 + 30 * i))] for i in range(frames)]

    def test_new_track_has_an_estimate_at_rest(self) -> None:
        for tracker_class in (ByteTracker, CentroidTracker):
            obj = self.run_frames(tracker_class(self.config()), *self.moving(1))

            self.assertEqual(obj["estimate"], person_box(100))
            np.testing.assert_array_equal(obj["estimate_velocity"], np.zeros((2, 2)))

    def test_bytetrack_estimates_motion(self) -> None:
        obj = self.run_frames(ByteTracker(self.config()), *self.moving(15))

        np.testing.assert_allclose(obj["estimate_velocity"], [[30, 0], [30, 0]], atol=2)
        np.testing.assert_allclose(obj["estimate"], obj["box"], atol=3)

    def test_bytetrack_estimate_moves_while_lost(self) -> None:
        obj = self.run_frames(ByteTracker(self.config()), *self.moving(15), [], [])

        self.assertEqual(obj["box"], person_box(520))
        np.testing.assert_allclose(obj["estimate"], person_box(580), atol=5)

    def test_bytetrack_estimate_stays_inside_the_frame(self) -> None:
        obj = self.run_frames(
            ByteTracker(self.config()),
            *[[detection(person_box(900 + 60 * i))] for i in range(6)],
            [],
            [],
            [],
        )

        x1, y1, x2, y2 = obj["estimate"]
        self.assertTrue(0 <= x1 < x2 <= 1279)
        self.assertTrue(0 <= y1 < y2 <= 719)

    def test_centroid_estimate_follows_the_box(self) -> None:
        obj = self.run_frames(CentroidTracker(self.config()), *self.moving(3))

        self.assertEqual(obj["estimate"], person_box(160))

    def test_reset_clears_all_state(self) -> None:
        tracker = ByteTracker(self.config())
        self.run_frames(tracker, *self.moving(2))

        tracker.reset()

        self.assertEqual(tracker.tracked_objects, {})
        self.assertEqual(tracker.disappeared, {})
        self.assertEqual(tracker.positions, {})
        self.assertEqual(tracker.filters, {})


class TestTrackerSelection(unittest.TestCase):
    def create(
        self,
        tracker_type: str,
        enabled: bool = False,
        enabled_in_config: bool = False,
    ) -> object:
        config = SimpleNamespace(
            name="front",
            detect=DetectConfig(tracker_type=tracker_type, max_disappeared=5),
            objects=SimpleNamespace(filters={}),
            onvif=SimpleNamespace(
                autotracking=SimpleNamespace(
                    enabled=enabled, enabled_in_config=enabled_in_config
                )
            ),
        )

        with patch("frigate.video.detect.NorfairTracker") as norfair:
            tracker = create_object_tracker(config, None)

        return "norfair" if tracker is norfair.return_value else type(tracker)

    def test_selects_configured_tracker(self) -> None:
        self.assertEqual(self.create("norfair"), "norfair")
        self.assertIs(self.create("bytetrack"), ByteTracker)
        self.assertIs(self.create("centroid"), CentroidTracker)

    def test_autotracking_keeps_norfair(self) -> None:
        for flags in ({"enabled": True}, {"enabled_in_config": True}):
            with self.assertLogs("frigate.video.detect", "WARNING"):
                self.assertEqual(self.create("bytetrack", **flags), "norfair")


class TestTrackedObjectProcessing(unittest.TestCase):
    """Object processing builds a TrackedObject from each new tracked object."""

    def test_accepts_tracker_output(self) -> None:
        config = FrigateConfig(
            mqtt={"host": "mqtt"},
            cameras={
                "front": {
                    "ffmpeg": {
                        "inputs": [{"path": "rtsp://cam/detect", "roles": ["detect"]}]
                    },
                    "detect": {"width": 1280, "height": 720},
                }
            },
        )
        camera = config.cameras["front"]

        for tracker_class in (ByteTracker, CentroidTracker):
            with self.subTest(tracker_class.__name__):
                tracker = tracker_class(camera.detect)
                frame_times = [1000.0, 1000.2]

                for frame_time, x in zip(frame_times, (100, 130)):
                    tracker.match_and_update(
                        "frame", frame_time, [detection(person_box(x))]
                    )

                    # as the camera process sends it
                    data = {
                        **next(iter(tracker.tracked_objects.values())),
                        "attributes": [],
                    }

                    if frame_time == frame_times[0]:
                        obj = TrackedObject(ModelConfig(), camera, config.ui, {}, data)

                    obj.update(frame_time, data, False)

                self.assertEqual(obj.score_history, [0.85, 0.85])
                self.assertFalse(obj.false_positive)


class TestTrackerTypeConfig(unittest.TestCase):
    def test_defaults_to_norfair(self) -> None:
        self.assertEqual(DetectConfig().tracker_type, "norfair")

    def test_accepts_other_trackers(self) -> None:
        for tracker_type in ("bytetrack", "centroid"):
            self.assertEqual(
                DetectConfig(tracker_type=tracker_type).tracker_type, tracker_type
            )

    def test_rejects_unknown_tracker(self) -> None:
        with self.assertRaises(ValidationError):
            DetectConfig(tracker_type="deepsort")


if __name__ == "__main__":
    unittest.main()
