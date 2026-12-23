"""Tests for the OSD-exclusion / focus_box motion ROI feature.

Covers:
  - RuntimeMotionConfig.rasterized_mask with the default osd_exclude_top/bottom
  - focus_box taking precedence over the OSD exclusion strips
  - ImprovedMotionDetector.detect() actually ignoring masked-out pixels
  - the highonswift motion-roi API handlers (GET/PUT/DELETE)

Kept self-contained: the API handlers are called directly as plain functions
(bypassing FastAPI's dependency-injection/auth layer, which is out of scope
here) against a minimal fake Request/app, and file persistence is mocked out
so no real config.yml is touched.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pydantic import ValidationError

from frigate.api import highonswift_motion
from frigate.config.camera.motion import MotionConfig
from frigate.config.config import RuntimeMotionConfig
from frigate.motion.improved_motion import ImprovedMotionDetector

FRAME_SHAPE = (100, 100)  # square, frame_height default (100) -> resize_factor 1.0


def _make_motion_config(**overrides) -> RuntimeMotionConfig:
    return RuntimeMotionConfig(
        frame_shape=FRAME_SHAPE,
        improve_contrast=False,
        **overrides,
    )


def _make_detector(config: RuntimeMotionConfig) -> ImprovedMotionDetector:
    return ImprovedMotionDetector(frame_shape=FRAME_SHAPE, config=config, fps=5)


def _prime_with_black_baseline(detector: ImprovedMotionDetector) -> None:
    """One all-black frame so avg_frame matches it and calibrating clears."""
    baseline = np.zeros(FRAME_SHAPE, dtype=np.uint8)
    boxes = detector.detect(baseline)
    assert boxes == []
    assert detector.is_calibrating() is False


def _frame_with_block(top: int, left: int, height: int, width: int) -> np.ndarray:
    frame = np.zeros(FRAME_SHAPE, dtype=np.uint8)
    frame[top : top + height, left : left + width] = 255
    return frame


class TestDefaultOsdExclusionDefaults(unittest.TestCase):
    def test_approved_step_11_1_defaults(self):
        config = MotionConfig()
        self.assertEqual(config.osd_exclude_top, 0.03)
        self.assertEqual(config.osd_exclude_bottom, 0.01)
        self.assertIsNone(config.focus_box)

    def test_osd_exclude_bounds_enforced(self):
        with self.assertRaises(ValidationError):
            MotionConfig(osd_exclude_top=0.31)
        with self.assertRaises(ValidationError):
            MotionConfig(osd_exclude_bottom=-0.01)


class TestFocusBoxValidation(unittest.TestCase):
    def test_valid_box_accepted(self):
        config = MotionConfig(focus_box=[0.25, 0.25, 0.75, 0.75])
        self.assertEqual(config.focus_box, [0.25, 0.25, 0.75, 0.75])

    def test_wrong_length_rejected(self):
        with self.assertRaises(ValidationError):
            MotionConfig(focus_box=[0.1, 0.1, 0.9])

    def test_x1_not_less_than_x2_rejected(self):
        with self.assertRaises(ValidationError):
            MotionConfig(focus_box=[0.5, 0.1, 0.5, 0.9])

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValidationError):
            MotionConfig(focus_box=[-0.1, 0.1, 0.9, 0.9])

    def test_below_min_size_rejected(self):
        with self.assertRaises(ValidationError):
            MotionConfig(focus_box=[0.1, 0.1, 0.12, 0.9])  # width 0.02 < 0.05


class TestRasterizedMaskOsdExclusion(unittest.TestCase):
    def test_top_and_bottom_bands_zeroed(self):
        config = _make_motion_config(osd_exclude_top=0.10, osd_exclude_bottom=0.05)
        mask = config.rasterized_mask

        self.assertTrue((mask[0:10, :] == 0).all(), "top 10%% band should be excluded")
        self.assertTrue(
            (mask[95:100, :] == 0).all(), "bottom 5%% band should be excluded"
        )
        self.assertTrue(
            (mask[10:95, :] == 255).all(), "interior band should stay watched"
        )

    def test_zero_exclusion_watches_whole_frame(self):
        config = _make_motion_config(osd_exclude_top=0.0, osd_exclude_bottom=0.0)
        self.assertTrue((config.rasterized_mask == 255).all())

    def test_ticking_osd_pixels_in_top_band_trigger_zero_motion(self):
        config = _make_motion_config(osd_exclude_top=0.10, osd_exclude_bottom=0.05)
        detector = _make_detector(config)
        _prime_with_black_baseline(detector)

        ticking_frame = _frame_with_block(top=2, left=10, height=6, width=20)
        self.assertEqual(detector.detect(ticking_frame), [])

    def test_ticking_osd_pixels_in_bottom_band_trigger_zero_motion(self):
        config = _make_motion_config(osd_exclude_top=0.10, osd_exclude_bottom=0.05)
        detector = _make_detector(config)
        _prime_with_black_baseline(detector)

        ticking_frame = _frame_with_block(top=96, left=10, height=4, width=20)
        self.assertEqual(detector.detect(ticking_frame), [])

    def test_motion_in_unmasked_interior_is_still_detected(self):
        config = _make_motion_config(osd_exclude_top=0.10, osd_exclude_bottom=0.05)
        detector = _make_detector(config)
        _prime_with_black_baseline(detector)

        interior_frame = _frame_with_block(top=40, left=40, height=20, width=20)
        boxes = detector.detect(interior_frame)
        self.assertGreaterEqual(len(boxes), 1)


class TestFocusBoxMask(unittest.TestCase):
    def test_mask_watches_only_inside_box(self):
        config = _make_motion_config(focus_box=[0.25, 0.25, 0.75, 0.75])
        mask = config.rasterized_mask

        self.assertTrue((mask[25:75, 25:75] == 255).all())
        self.assertTrue((mask[0:25, :] == 0).all())
        self.assertTrue((mask[:, 0:25] == 0).all())

    def test_focus_box_ignores_osd_exclude_fields(self):
        # osd_exclude_top/bottom are set but must have no effect once
        # focus_box is also set -- the box itself defines the watched area.
        config = _make_motion_config(
            focus_box=[0.25, 0.25, 0.75, 0.75],
            osd_exclude_top=0.20,
            osd_exclude_bottom=0.20,
        )
        mask = config.rasterized_mask
        self.assertTrue((mask[25:75, 25:75] == 255).all())

    def test_movement_outside_box_triggers_zero_motion(self):
        config = _make_motion_config(focus_box=[0.25, 0.25, 0.75, 0.75])
        detector = _make_detector(config)
        _prime_with_black_baseline(detector)

        outside_frame = _frame_with_block(top=0, left=0, height=10, width=10)
        self.assertEqual(detector.detect(outside_frame), [])

    def test_movement_inside_box_is_detected(self):
        config = _make_motion_config(focus_box=[0.25, 0.25, 0.75, 0.75])
        detector = _make_detector(config)
        _prime_with_black_baseline(detector)

        inside_frame = _frame_with_block(top=40, left=40, height=20, width=20)
        boxes = detector.detect(inside_frame)
        self.assertGreaterEqual(len(boxes), 1)


def _fake_request(camera: str, motion_config: RuntimeMotionConfig):
    camera_config = SimpleNamespace(motion=motion_config, frame_shape=FRAME_SHAPE)
    frigate_config = SimpleNamespace(cameras={camera: camera_config})
    app = SimpleNamespace(frigate_config=frigate_config, config_publisher=Mock())
    return SimpleNamespace(app=app), camera_config


class TestMotionRoiApi(unittest.TestCase):
    def setUp(self):
        self.camera = "front_door"
        self.config = _make_motion_config(osd_exclude_top=0.03, osd_exclude_bottom=0.01)
        self.request, self.camera_config = _fake_request(self.camera, self.config)

        self._find_config_patch = patch.object(
            highonswift_motion, "find_config_file", return_value="/tmp/fake-config.yml"
        )
        self._update_yaml_patch = patch.object(
            highonswift_motion, "update_yaml_file_bulk"
        )
        self._filelock_patch = patch.object(
            highonswift_motion,
            "FileLock",
            return_value=Mock(__enter__=Mock(), __exit__=Mock()),
        )
        self.find_config_file_mock = self._find_config_patch.start()
        self.update_yaml_mock = self._update_yaml_patch.start()
        self.filelock_mock = self._filelock_patch.start()
        self.addCleanup(self._find_config_patch.stop)
        self.addCleanup(self._update_yaml_patch.stop)
        self.addCleanup(self._filelock_patch.stop)

    def test_get_returns_current_roi_and_active_area(self):
        response = highonswift_motion.get_motion_roi(self.request, self.camera)
        import json

        body = json.loads(bytes(response.body))
        self.assertEqual(body["camera"], self.camera)
        self.assertEqual(body["osd_exclude_top"], 0.03)
        self.assertEqual(body["osd_exclude_bottom"], 0.01)
        self.assertIsNone(body["focus_box"])
        self.assertGreater(body["active_area_pct"], 0)
        self.assertLess(body["active_area_pct"], 100)

    def test_get_unknown_camera_404(self):
        with self.assertRaises(highonswift_motion.HTTPException) as ctx:
            highonswift_motion.get_motion_roi(self.request, "does_not_exist")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_put_sets_focus_box_rebuilds_mask_persists_and_publishes(self):
        body = highonswift_motion.MotionRoiUpdateBody(
            focus_box=[0.25, 0.25, 0.75, 0.75]
        )
        response = highonswift_motion.put_motion_roi(self.request, self.camera, body)
        import json

        payload = json.loads(bytes(response.body))
        self.assertEqual(payload["focus_box"], [0.25, 0.25, 0.75, 0.75])

        # mask was actually rebuilt in place on the same object
        mask = self.camera_config.motion.rasterized_mask
        self.assertTrue((mask[25:75, 25:75] == 255).all())
        self.assertTrue((mask[0:25, :] == 0).all())

        # persisted to yaml
        self.update_yaml_mock.assert_called_once()
        persisted = self.update_yaml_mock.call_args[0][1]
        self.assertEqual(
            persisted[f"cameras.{self.camera}.motion.focus_box"],
            [0.25, 0.25, 0.75, 0.75],
        )

        # live mask update was published with the same (mutated) config object
        self.request.app.config_publisher.publish_update.assert_called_once()
        published_args = self.request.app.config_publisher.publish_update.call_args[0]
        self.assertIs(published_args[1], self.camera_config.motion)

    def test_put_rejects_invalid_focus_box_with_422(self):
        with self.assertRaises(ValidationError):
            highonswift_motion.MotionRoiUpdateBody(focus_box=[0.9, 0.1, 0.1, 0.9])

    def test_put_rejects_out_of_range_osd_exclude_with_422(self):
        with self.assertRaises(ValidationError):
            highonswift_motion.MotionRoiUpdateBody(osd_exclude_top=0.5)

    def test_delete_clears_focus_box_and_restores_full_frame(self):
        self.config.focus_box = [0.25, 0.25, 0.75, 0.75]
        self.config.rebuild_rasterized_mask(FRAME_SHAPE)

        response = highonswift_motion.delete_motion_roi(self.request, self.camera)
        import json

        payload = json.loads(bytes(response.body))
        self.assertIsNone(payload["focus_box"])

        mask = self.camera_config.motion.rasterized_mask
        top_rows = int(round(0.03 * FRAME_SHAPE[0]))
        bottom_rows = int(round(0.01 * FRAME_SHAPE[0]))
        self.assertTrue((mask[top_rows:-bottom_rows, :] == 255).all())

        persisted = self.update_yaml_mock.call_args[0][1]
        self.assertEqual(persisted[f"cameras.{self.camera}.motion.focus_box"], "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
