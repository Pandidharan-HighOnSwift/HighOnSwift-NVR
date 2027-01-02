"""The thread limit of an object detector running on the CPU."""

import os
import unittest
from unittest.mock import patch

from frigate.detectors.detection_runners import get_ort_session_options

SETTING = "HIGHONSWIFT_DETECTOR_THREADS"


class TestDetectorThreads(unittest.TestCase):
    def test_limit_applies_to_a_cpu_detector(self):
        with patch.dict(os.environ, {SETTING: "4"}):
            options = get_ort_session_options("yolox", cpu=True)

        self.assertEqual(options.intra_op_num_threads, 4)
        self.assertEqual(
            options.get_session_config_entry("session.intra_op.allow_spinning"), "0"
        )

    def test_no_limit_unless_set(self):
        with patch.dict(os.environ, {SETTING: ""}):
            self.assertIsNone(get_ort_session_options("yolox", cpu=True))

    def test_gpu_detector_is_left_alone(self):
        with patch.dict(os.environ, {SETTING: "4"}):
            self.assertIsNone(get_ort_session_options("yolox", cpu=False))


if __name__ == "__main__":
    unittest.main()
