"""Tests for the headless Edge Compose profile and example config."""

import unittest
from pathlib import Path
from typing import Any

import yaml

from frigate.config import FrigateConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = REPO_ROOT / "docker-compose.edge.yml"
CONFIG_PATH = REPO_ROOT / "config" / "edge.example.yml"

SSD_ROOT = "/opt/highonswift/"
HDD_ROOT = "/mnt/surveillance-hdd/"


def _load(path: Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


class TestEdgeCompose(unittest.TestCase):
    def setUp(self) -> None:
        self.services = _load(COMPOSE_PATH)["services"]
        self.frigate = self.services["frigate"]

    def _bind_mounts(self) -> dict[str, str]:
        """Container path to host path for every bind mount."""
        mounts = {}

        for volume in self.frigate["volumes"]:
            if isinstance(volume, str):
                source, target = volume.split(":")[:2]
                mounts[target] = source

        return mounts

    def test_web_ui_port_is_not_published(self) -> None:
        for service in self.services.values():
            # host networking would expose every port without listing it
            self.assertNotIn("network_mode", service)

            for port in service.get("ports", []):
                self.assertNotIn("8971", str(port))

    def test_api_port_is_bound_to_localhost(self) -> None:
        self.assertEqual(self.frigate["ports"], ["127.0.0.1:5000:5000"])

    def test_ssd_and_hdd_mounts_are_separated(self) -> None:
        mounts = self._bind_mounts()

        self.assertEqual(mounts["/config"], SSD_ROOT + "config")
        self.assertEqual(mounts["/db"], SSD_ROOT + "db")
        self.assertEqual(mounts["/media/frigate/recordings"], HDD_ROOT + "recordings")
        self.assertTrue(mounts["/media/frigate/clips"].startswith(SSD_ROOT))
        self.assertTrue(mounts["/media/frigate/exports"].startswith(HDD_ROOT))

    def test_hardware_and_restart_policy(self) -> None:
        self.assertIn(
            "/dev/dri/renderD128:/dev/dri/renderD128", self.frigate["devices"]
        )
        # the Hailo-8 M.2 NPU unless NPU_DEVICE overrides it
        self.assertIn(
            "${NPU_DEVICE:-/dev/hailo0}:${NPU_DEVICE:-/dev/hailo0}",
            self.frigate["devices"],
        )
        self.assertEqual(self.frigate["restart"], "unless-stopped")

    def test_healthcheck_uses_the_version_endpoint(self) -> None:
        command = " ".join(self.frigate["healthcheck"]["test"])

        self.assertIn("http://127.0.0.1:5000/api/version", command)


class TestEdgeExampleConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _load(CONFIG_PATH)

    def test_headless_edge_settings(self) -> None:
        self.assertEqual(self.config["ffmpeg"]["hwaccel_args"], "preset-vaapi")
        self.assertEqual(self.config["ui"]["timezone"], "UTC")
        self.assertEqual(self.config["models"][0]["model_type"], "yolox")
        self.assertEqual(self.config["record"]["motion"]["days"], 30)

    def test_database_is_on_the_ssd_mount(self) -> None:
        self.assertTrue(self.config["database"]["path"].startswith("/db/"))

    def test_config_passes_validation(self) -> None:
        """The example must load, including the commercial licensing guard."""
        config = FrigateConfig.parse_yaml(CONFIG_PATH.read_text())

        self.assertTrue(config.highonswift_strict_commercial)
        self.assertTrue(config.record.enabled)
        self.assertEqual(config.record.motion.days, 30)


if __name__ == "__main__":
    unittest.main()
