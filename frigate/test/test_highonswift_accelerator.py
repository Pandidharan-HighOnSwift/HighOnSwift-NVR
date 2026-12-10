"""Tests for picking the detection hardware."""

import copy
import unittest
from pathlib import Path
from typing import Any

import yaml

from frigate.config import FrigateConfig
from frigate.highonswift.accelerator import (
    HAILO_DEVICE_PATH,
    HAILO_MODEL,
    HAILO_MODEL_PATH,
    apply_accelerator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EDGE_EXAMPLE = REPO_ROOT / "config" / "edge.example.yml"
HAILO_PRESET = REPO_ROOT / "config" / "presets" / "hailo8-yolox.yml"


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _has(*paths: str):
    return lambda path: path in paths


class TestApplyAccelerator(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _load(EDGE_EXAMPLE)
        self.original = copy.deepcopy(self.config)

    def test_hailo8_with_its_model_runs_detection(self) -> None:
        result = apply_accelerator(
            self.config, _has(HAILO_DEVICE_PATH, HAILO_MODEL_PATH)
        )

        self.assertEqual(result["models"], [HAILO_MODEL])
        self.assertEqual(result["record"], self.original["record"])
        # the loaded config is not changed in place
        self.assertEqual(self.config, self.original)

    def test_without_a_hailo8_onnx_picks_the_gpu_or_cpu(self) -> None:
        self.assertEqual(apply_accelerator(self.config, _has()), self.original)

    def test_hailo8_without_its_model_falls_back(self) -> None:
        with self.assertLogs("frigate.highonswift.accelerator", "WARNING"):
            result = apply_accelerator(self.config, _has(HAILO_DEVICE_PATH))

        self.assertEqual(result, self.original)

    def test_a_custom_model_is_left_alone(self) -> None:
        self.config["models"][0]["path"] = "/config/model_cache/custom.onnx"
        expected = copy.deepcopy(self.config)

        result = apply_accelerator(
            self.config, _has(HAILO_DEVICE_PATH, HAILO_MODEL_PATH)
        )

        self.assertEqual(result, expected)

    def test_config_without_models_is_left_alone(self) -> None:
        self.assertEqual(apply_accelerator({"cameras": {}}, _has()), {"cameras": {}})

    def test_hailo_model_matches_the_preset(self) -> None:
        self.assertEqual(_load(HAILO_PRESET)["frigate"]["models"], [HAILO_MODEL])

    def test_hailo_config_passes_validation(self) -> None:
        result = apply_accelerator(
            self.config, _has(HAILO_DEVICE_PATH, HAILO_MODEL_PATH)
        )

        self.assertEqual(
            FrigateConfig.parse_object(result).models[0].devices, ["hailo"]
        )


if __name__ == "__main__":
    unittest.main()
