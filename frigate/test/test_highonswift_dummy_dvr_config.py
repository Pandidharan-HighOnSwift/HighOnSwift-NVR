"""Tests for the example config that connects Frigate to the dummy DVR."""

import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from frigate.config import FrigateConfig
from frigate.util.env import FRIGATE_ENV_VARS

REPO_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_DIR / "config" / "dummy-dvr.example.yml"
CAMERAS = ["dvr_ch1", "dvr_ch2", "dvr_ch3", "dvr_ch4"]
DVR_ENV = {
    "FRIGATE_DVR_USER": "admin",
    "FRIGATE_DVR_PASS": "dvr12345",
    "FRIGATE_DVR_IP": "192.168.199.50",
}
# Frigate+ and models that are not licensed for commercial use
FORBIDDEN = [
    "plus://",
    "plus_api_key",
    "frigate+",
    "jina",
    "insightface",
    "ultralytics",
    "yolov5",
    "yolov8",
    "yolo11",
]


class TestDummyDvrConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.text = CONFIG_PATH.read_text(encoding="utf-8")
        self.raw = yaml.safe_load(self.text)

        # read from the environment once, when frigate is imported
        with patch.dict(FRIGATE_ENV_VARS, DVR_ENV):
            self.config = FrigateConfig.parse_object(yaml.safe_load(self.text))

    def test_has_the_four_dvr_cameras(self) -> None:
        self.assertEqual(list(self.config.cameras), CAMERAS)

    def test_cameras_detect_on_sub_and_record_main(self) -> None:
        for number, name in enumerate(CAMERAS, start=1):
            with self.subTest(camera=name):
                base = f"rtsp://admin:dvr12345@192.168.199.50:554/ch{number}"
                inputs = self.config.cameras[name].ffmpeg.inputs

                self.assertEqual(
                    {i.path: [r.value for r in i.roles] for i in inputs},
                    {f"{base}/sub": ["detect"], f"{base}/main": ["record"]},
                )

    def test_ffmpeg_reads_rtsp_over_tcp(self) -> None:
        for name in CAMERAS:
            with self.subTest(camera=name):
                commands = self.config.cameras[name].ffmpeg_cmds

                self.assertEqual(len(commands), 2)

                for command in commands:
                    args = command["cmd"]
                    self.assertEqual(args[args.index("-rtsp_transport") + 1], "tcp")

    def test_cameras_track_with_bytetrack_and_save_snapshots(self) -> None:
        for name in CAMERAS:
            with self.subTest(camera=name):
                camera = self.config.cameras[name]

                self.assertEqual(camera.detect.tracker_type, "bytetrack")
                self.assertTrue(camera.detect.enabled)
                self.assertTrue(camera.snapshots.enabled)
                self.assertTrue(camera.record.enabled)
                self.assertEqual(
                    set(camera.objects.track),
                    {"person", "car", "motorcycle", "bus", "truck", "dog", "cat"},
                )

    def test_uses_its_own_database_that_frigate_can_back_up(self) -> None:
        path = self.config.database.path

        self.assertNotEqual(path, "/config/frigate.db")
        # FrigateApp.init_database crashes if the backup path equals this one
        self.assertNotEqual(path.replace("frigate.db", "backup.db"), path)

    def test_publishes_events_to_the_mqtt_broker(self) -> None:
        self.assertTrue(self.config.mqtt.enabled)
        self.assertEqual(self.config.mqtt.host, "mosquitto")
        self.assertEqual(self.config.mqtt.port, 1883)

    def test_uses_only_commercially_licensed_features(self) -> None:
        lowered = self.text.lower()

        for term in FORBIDDEN:
            with self.subTest(term=term):
                self.assertNotIn(term, lowered)

        self.assertEqual(
            [m["path"] for m in self.raw["models"]], ["/yolox-model/yolox_s.onnx"]
        )
        self.assertFalse(self.config.semantic_search.enabled)
        self.assertFalse(self.config.face_recognition.enabled)

    def test_compose_files_set_every_url_variable(self) -> None:
        for file, service in (
            ("docker-compose.dvr.yml", "frigate"),
            ("docker-compose.dvr.dev.yml", "devcontainer"),
        ):
            with self.subTest(file=file):
                compose = yaml.safe_load((REPO_DIR / file).read_text(encoding="utf-8"))
                environment = compose["services"][service]["environment"]

                self.assertLessEqual(set(DVR_ENV), set(environment))

    def test_dev_container_is_reachable_as_frigate(self) -> None:
        text = (REPO_DIR / "docker-compose.dvr.dev.yml").read_text(encoding="utf-8")
        networks = yaml.safe_load(text)["services"]["devcontainer"]["networks"]

        self.assertEqual(networks["default"]["aliases"], ["frigate"])
        self.assertIn("dvr_net", networks)


if __name__ == "__main__":
    unittest.main()
