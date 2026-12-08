"""Tests for the Edge config presets in config/presets."""

import copy
import re
import unittest
from pathlib import Path
from typing import Any

import yaml

from frigate.config import FrigateConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESETS_DIR = REPO_ROOT / "config" / "presets"
EDGE_EXAMPLE = REPO_ROOT / "config" / "edge.example.yml"
EDGE_COMPOSE = REPO_ROOT / "docker-compose.edge.yml"
AUDIO_LABELMAP = REPO_ROOT / "audio-labelmap.txt"

PRESET_PARTS = {"preset", "frigate", "camera", "highonswift"}

# components that are not cleared for commercial use, and the dropped MemryX
# hardware target
FORBIDDEN = {
    "Frigate+": re.compile(r"frigate\s*\+|frigate[ _-]?plus", re.IGNORECASE),
    "PLUS_API_KEY": re.compile(r"plus_api_key", re.IGNORECASE),
    "plus:// models": re.compile(r"plus://", re.IGNORECASE),
    "Jina CLIP": re.compile(r"jina", re.IGNORECASE),
    "InsightFace": re.compile(r"insight\s*face", re.IGNORECASE),
    "Ultralytics": re.compile(r"ultralytics", re.IGNORECASE),
    "MemryX": re.compile(r"memryx|memx|\bmx3\b|mxa[-_]manager", re.IGNORECASE),
}

TEST_CAMERA = {
    "ffmpeg": {
        "inputs": [
            {
                "path": "rtsp://127.0.0.1:554/stream",
                "roles": ["detect", "record", "audio"],
            }
        ]
    },
    "detect": {"width": 1280, "height": 720},
}


def preset_files() -> list[Path]:
    return sorted(PRESETS_DIR.glob("*.yml")) + sorted(PRESETS_DIR.glob("*.yaml"))


def load_preset(name: str) -> dict[str, Any]:
    return yaml.safe_load((PRESETS_DIR / f"{name}.yml").read_text(encoding="utf-8"))


def merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Overlay mappings key by key; any other value replaces the base."""
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_preset(preset: dict[str, Any]) -> FrigateConfig:
    """The edge example config with one camera, and the preset turned on."""
    config = yaml.safe_load(EDGE_EXAMPLE.read_text(encoding="utf-8"))
    config = merge(config, preset.get("frigate") or {})
    config["cameras"] = {"gate": merge(TEST_CAMERA, preset.get("camera") or {})}
    return FrigateConfig.parse_object(config)


class TestPresetFiles(unittest.TestCase):
    def test_presets_exist(self) -> None:
        self.assertEqual(
            {path.stem for path in preset_files()},
            {
                "hailo8-yolox",
                "audio-yamnet",
                "hailo8-fall-detection",
                "hailo8-gate-anpr",
            },
        )

    def test_every_preset_parses_and_describes_itself(self) -> None:
        for path in preset_files():
            with self.subTest(preset=path.name):
                preset = yaml.safe_load(path.read_text(encoding="utf-8"))

                self.assertIsInstance(preset, dict)
                self.assertLessEqual(set(preset), PRESET_PARTS)
                about = preset["preset"]
                self.assertEqual(about["name"], path.stem)
                self.assertIn(about["scope"], ("global", "camera"))
                self.assertIsInstance(about["enabled"], bool)
                self.assertTrue(about["licenses"])
                for part in ("frigate", "camera", "highonswift"):
                    self.assertIsInstance(preset.get(part, {}), dict)

    def test_no_restricted_components_or_memryx(self) -> None:
        for path in [*preset_files(), EDGE_EXAMPLE, EDGE_COMPOSE]:
            text = path.read_text(encoding="utf-8")
            for name, pattern in FORBIDDEN.items():
                with self.subTest(file=path.name, component=name):
                    self.assertIsNone(
                        pattern.search(text), f"{path.name} mentions {name}"
                    )

    def test_every_preset_loads_into_frigate(self) -> None:
        for path in preset_files():
            with self.subTest(preset=path.name):
                apply_preset(yaml.safe_load(path.read_text(encoding="utf-8")))


class TestHailo8YoloxPreset(unittest.TestCase):
    def setUp(self) -> None:
        self.preset = load_preset("hailo8-yolox")

    def test_on_by_default(self) -> None:
        self.assertTrue(self.preset["preset"]["enabled"])
        self.assertEqual(self.preset["preset"]["scope"], "global")

    def test_yolox_on_the_hailo8_with_bytetrack(self) -> None:
        frigate = self.preset["frigate"]
        (model,) = frigate["models"]

        self.assertEqual(model["devices"], ["hailo"])
        self.assertEqual(Path(model["path"]).name, "yolox_s_leaky.hef")
        self.assertEqual(model["labelmap_path"], "/labelmap/coco-80.txt")
        self.assertEqual(model["input_dtype"], "int")
        self.assertEqual(frigate["detect"]["tracker_type"], "bytetrack")
        self.assertEqual(frigate["ffmpeg"]["hwaccel_args"], "preset-vaapi")

    def test_cameras_get_the_hailo8_and_bytetrack(self) -> None:
        config = apply_preset(self.preset)
        camera = config.cameras["gate"]

        self.assertEqual(camera.detect.tracker_type, "bytetrack")
        self.assertEqual(camera.ffmpeg.hwaccel_args, "preset-vaapi")
        self.assertEqual(config.model_for_camera("gate").devices, ["hailo"])


class TestToggleablePresets(unittest.TestCase):
    def test_off_by_default(self) -> None:
        for name in ("audio-yamnet", "hailo8-fall-detection", "hailo8-gate-anpr"):
            with self.subTest(preset=name):
                about = load_preset(name)["preset"]
                self.assertFalse(about["enabled"])
                self.assertEqual(about["scope"], "camera")

    def test_audio_listens_for_known_yamnet_labels(self) -> None:
        preset = load_preset("audio-yamnet")
        labels = set(AUDIO_LABELMAP.read_text(encoding="utf-8").split())
        listen = preset["frigate"]["audio"]["listen"]

        self.assertLessEqual(set(listen), labels)
        self.assertLessEqual(
            {"glass", "yell", "alarm", "siren", "smoke_detector"}, set(listen)
        )
        # audio is off for cameras the preset is not turned on for
        self.assertFalse(preset["frigate"]["audio"]["enabled"])

        camera = apply_preset(preset).cameras["gate"]
        self.assertTrue(camera.audio.enabled)
        self.assertEqual(camera.audio.listen, listen)

    def test_audio_stays_off_the_npu(self) -> None:
        self.assertNotIn("models", load_preset("audio-yamnet")["frigate"])

    def test_fall_detection_uses_a_pose_hef_on_one_or_two_cameras(self) -> None:
        preset = load_preset("hailo8-fall-detection")
        model = preset["highonswift"]["fall_detection"]["model"]

        self.assertIn(preset["preset"]["max_cameras"], (1, 2))
        self.assertEqual(model["device"], "hailo")
        self.assertTrue(Path(model["path"]).name.startswith("centerpose"))
        self.assertEqual(Path(model["path"]).suffix, ".hef")

    def test_gate_anpr_reads_plates_on_the_box_within_500ms(self) -> None:
        preset = load_preset("hailo8-gate-anpr")
        anpr = preset["highonswift"]["gate_anpr"]

        self.assertEqual(anpr["plate_detector"]["device"], "hailo")
        self.assertEqual(Path(anpr["plate_detector"]["path"]).suffix, ".hef")
        self.assertIn(anpr["ocr"]["engine"], ("fast-plate-ocr", "lprnet"))
        self.assertLessEqual(anpr["latency_budget_ms"], 500)
        # plates are read once, by the gate service, not also by Frigate's LPR
        self.assertFalse(apply_preset(preset).lpr.enabled)


if __name__ == "__main__":
    unittest.main()
