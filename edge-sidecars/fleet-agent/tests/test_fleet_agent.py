import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import (  # noqa: E402
    ConfigError,
    ConfigManager,
    FleetAgent,
    FrigateClient,
    Settings,
    validate_config_yaml,
)
from health import (  # noqa: E402
    HealthCollector,
    camera_status,
    cpu_temperature,
    npu_temperature,
    smart_health,
)

UTC_TIMESTAMP = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"

OLD_CONFIG = "mqtt:\n  enabled: false\ncameras: {}\n"
NEW_CONFIG = "mqtt:\n  enabled: false\ncameras:\n  gate:\n    enabled: true\n"
INVALID_YAML = "cameras:\n  gate: [unclosed\n"

STATS = {
    "service": {"uptime": 3600, "version": "0.19.0"},
    "cameras": {
        "gate": {"camera_fps": 5.1, "detection_fps": 1.2, "process_fps": 5.0},
        "yard": {"camera_fps": 0.0, "detection_fps": 0.0, "process_fps": 0.0},
    },
}

SMART_PASSED = {
    "smartctl": {"exit_status": 0},
    "model_name": "WDC WD120EFBX",
    "smart_status": {"passed": True},
    "temperature": {"current": 34},
}


def http_response(status: int, body: Any = None) -> MagicMock:
    response = MagicMock(status_code=status)
    response.json.return_value = body
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status}")
    return response


def smartctl(report: Any, exit_status: int = 0) -> MagicMock:
    stdout = report if isinstance(report, str) else json.dumps(report)
    return MagicMock(
        return_value=subprocess.CompletedProcess([], exit_status, stdout, "")
    )


def sysfs(root: Path, thermal: dict[str, int], hwmon: dict[str, int]) -> Path:
    """A fake /sys with thermal zones {type: millidegrees} and hwmon sensors
    {name: millidegrees}."""
    for i, (kind, temperature) in enumerate(thermal.items()):
        zone = root / f"class/thermal/thermal_zone{i}"
        zone.mkdir(parents=True)
        zone.joinpath("type").write_text(f"{kind}\n")
        zone.joinpath("temp").write_text(f"{temperature}\n")

    for i, (name, temperature) in enumerate(hwmon.items()):
        device = root / f"class/hwmon/hwmon{i}"
        device.mkdir(parents=True)
        device.joinpath("name").write_text(f"{name}\n")
        device.joinpath("temp1_input").write_text(f"{temperature}\n")

    return root


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)


class TestSmartHealth(unittest.TestCase):
    def test_healthy_drive(self) -> None:
        run = smartctl(SMART_PASSED)

        health = smart_health("/dev/sda", run)

        self.assertEqual(
            health,
            {
                "available": True,
                "device": "/dev/sda",
                "passed": True,
                "model": "WDC WD120EFBX",
                "temperature_c": 34,
                "exit_status": 0,
            },
        )
        self.assertEqual(run.call_args.args[0], ["smartctl", "-H", "-j", "/dev/sda"])

    def test_failing_drive_is_reported_despite_nonzero_exit(self) -> None:
        report = {**SMART_PASSED, "smart_status": {"passed": False}}

        health = smart_health("/dev/sda", smartctl(report, exit_status=8))

        self.assertTrue(health["available"])
        self.assertFalse(health["passed"])
        self.assertEqual(health["exit_status"], 8)

    def test_unusable_results_fall_back_safely(self) -> None:
        open_failed = {
            "smartctl": {
                "exit_status": 2,
                "messages": [
                    {
                        "string": "Smartctl open device: /dev/sda failed: Permission denied"
                    }
                ],
            }
        }
        cases = {
            "Permission denied": smartctl(open_failed, exit_status=2),
            "not installed": MagicMock(side_effect=FileNotFoundError("smartctl")),
            "timed out": MagicMock(
                side_effect=subprocess.TimeoutExpired("smartctl", 15)
            ),
            "Unreadable smartctl output": smartctl("Segmentation fault", 139),
            "Unexpected smartctl output": smartctl([1, 2]),
        }

        for expected, run in cases.items():
            with self.subTest(expected):
                health = smart_health("/dev/sda", run)

                self.assertFalse(health["available"])
                self.assertIn(expected, health["error"])

    def test_no_device_configured(self) -> None:
        run = smartctl(SMART_PASSED)

        health = smart_health("", run)

        self.assertFalse(health["available"])
        run.assert_not_called()


class TestCameraStatus(unittest.TestCase):
    def test_cameras_are_online_while_frames_arrive(self) -> None:
        session = MagicMock()
        session.get.return_value = http_response(200, STATS)

        cameras = camera_status("http://127.0.0.1:5000", session)

        session.get.assert_called_once_with(
            "http://127.0.0.1:5000/api/stats", timeout=5
        )
        self.assertEqual(
            cameras,
            {
                "gate": {"status": "online", "camera_fps": 5.1, "detection_fps": 1.2},
                "yard": {"status": "offline", "camera_fps": 0.0, "detection_fps": 0.0},
            },
        )

    def test_unreachable_frigate_returns_none(self) -> None:
        not_json = http_response(200)
        not_json.json.side_effect = ValueError("not JSON")

        for answer in (
            requests.ConnectionError("refused"),
            http_response(502),
            not_json,
        ):
            with self.subTest(answer=answer):
                session = MagicMock()
                session.get.side_effect = [answer]

                with self.assertLogs("fleet_agent.health", "WARNING"):
                    self.assertIsNone(camera_status("http://frigate:5000", session))


class TestTemperatures(TempDirTestCase):
    def test_cpu_package_and_npu_sensors(self) -> None:
        root = sysfs(
            self.root,
            thermal={"acpitz": 27800, "x86_pkg_temp": 52000},
            hwmon={"nvme": 41850, "hailo8": 61250},
        )

        self.assertEqual(cpu_temperature(root), 52.0)
        self.assertEqual(npu_temperature(root), 61.2)

    def test_coretemp_and_hottest_zone_fallbacks(self) -> None:
        self.assertEqual(
            cpu_temperature(sysfs(self.root / "a", {}, {"coretemp": 48000})), 48.0
        )
        self.assertEqual(
            cpu_temperature(
                sysfs(self.root / "b", {"acpitz": 30000, "pch": 45000}, {})
            ),
            45.0,
        )

    def test_explicit_npu_sensor_file(self) -> None:
        sensor = self.root / "memx_temp"
        sensor.write_text("57400\n")

        self.assertEqual(npu_temperature(self.root, str(sensor)), 57.4)

    def test_missing_sensors_are_null(self) -> None:
        self.assertIsNone(cpu_temperature(self.root))
        self.assertIsNone(npu_temperature(self.root))
        self.assertIsNone(npu_temperature(self.root, str(self.root / "absent")))


class TestHeartbeat(TempDirTestCase):
    def collector(self, run: MagicMock, session: MagicMock) -> HealthCollector:
        (self.root / "ssd").mkdir()
        (self.root / "hdd").mkdir()
        return HealthCollector(
            "box-7",
            "http://127.0.0.1:5000/",
            ssd_path=str(self.root / "ssd"),
            hdd_path=str(self.root / "hdd"),
            hdd_device="/dev/sda",
            sys_root=sysfs(self.root / "sys", {"x86_pkg_temp": 50000}, {}),
            session=session,
            run=run,
        )

    def test_heartbeat_payload(self) -> None:
        session = MagicMock()
        session.get.return_value = http_response(200, STATS)
        collector = self.collector(smartctl(SMART_PASSED), session)

        # the two folders are on different drives, as on a box
        with patch("health.device_id", side_effect=lambda path: hash(path)):
            payload = collector.collect()

        json.dumps(payload)
        self.assertEqual(payload["box_id"], "box-7")
        self.assertRegex(payload["timestamp_utc"], UTC_TIMESTAMP)
        self.assertEqual(payload["temperatures_c"], {"cpu": 50.0, "npu": None})
        self.assertTrue(payload["hdd_smart"]["passed"])
        self.assertTrue(payload["hdd_mounted"])
        for drive in ("ssd", "hdd"):
            self.assertTrue(0 <= payload["disk_usage_percent"][drive] <= 100)
        self.assertTrue(payload["frigate_reachable"])
        self.assertEqual(payload["cameras"]["yard"]["status"], "offline")

    def test_unmounted_hdd_is_not_reported_as_the_ssd(self) -> None:
        session = MagicMock()
        session.get.return_value = http_response(200, STATS)

        # both folders on one drive: the HDD mount point is empty
        payload = self.collector(smartctl(SMART_PASSED), session).collect()

        self.assertFalse(payload["hdd_mounted"])
        self.assertIsNone(payload["disk_usage_percent"]["hdd"])
        self.assertIsNotNone(payload["disk_usage_percent"]["ssd"])

    def test_heartbeat_survives_every_source_failing(self) -> None:
        session = MagicMock()
        session.get.side_effect = requests.ConnectionError("refused")
        collector = self.collector(MagicMock(side_effect=FileNotFoundError()), session)
        collector.sys_root = self.root / "empty"

        with self.assertLogs("fleet_agent.health", "WARNING"):
            payload = collector.collect()

        self.assertEqual(payload["temperatures_c"], {"cpu": None, "npu": None})
        self.assertFalse(payload["hdd_smart"]["available"])
        self.assertFalse(payload["frigate_reachable"])
        self.assertEqual(payload["cameras"], {})


class TestConfigValidation(unittest.TestCase):
    def test_accepts_a_frigate_config(self) -> None:
        self.assertEqual(
            validate_config_yaml(NEW_CONFIG)["cameras"]["gate"]["enabled"], True
        )

    def test_rejects_bad_configs(self) -> None:
        for text, reason in (
            (INVALID_YAML, "Invalid YAML"),
            ("- gate\n- yard\n", "mapping"),
            ("", "mapping"),
            ("mqtt:\n  enabled: false\n", "cameras"),
            ("cameras: [gate]\n", "cameras"),
            ("cameras: {}\n" + "#" * 1_000_000, "larger"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ConfigError, reason),
            ):
                validate_config_yaml(text)


class TestConfigSync(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.config = self.root / "config.yml"
        self.config.write_text(OLD_CONFIG)
        self.config.chmod(0o640)
        self.frigate = MagicMock()
        self.manager = ConfigManager(self.config, self.frigate, restart_timeout=60)

    def files(self) -> list[str]:
        return sorted(path.name for path in self.root.iterdir())

    def test_valid_config_is_applied_with_backup(self) -> None:
        self.frigate.restart.return_value = True

        detail = self.manager.apply(NEW_CONFIG)

        self.assertIn("applied", detail)
        self.assertEqual(self.config.read_text(), NEW_CONFIG)
        self.assertEqual(self.root.joinpath("config.yml.bak").read_text(), OLD_CONFIG)
        self.assertEqual(self.config.stat().st_mode & 0o777, 0o640)
        self.frigate.restart.assert_called_once_with(60)
        self.assertEqual(self.files(), ["config.yml", "config.yml.bak"])

    def test_invalid_yaml_never_touches_the_config(self) -> None:
        with self.assertRaisesRegex(ConfigError, "Invalid YAML"):
            self.manager.apply(INVALID_YAML)

        self.assertEqual(self.config.read_text(), OLD_CONFIG)
        self.assertEqual(self.files(), ["config.yml"])
        self.frigate.restart.assert_not_called()

    def test_config_frigate_rejects_is_rolled_back(self) -> None:
        # down with the new config, back with the restored one
        self.frigate.restart.side_effect = [False, True]

        with self.assertLogs("fleet_agent", "ERROR"):
            with self.assertRaisesRegex(ConfigError, "was restored$"):
                self.manager.apply(NEW_CONFIG)

        self.assertEqual(self.config.read_text(), OLD_CONFIG)
        self.assertEqual(self.root.joinpath("config.yml.bak").read_text(), OLD_CONFIG)
        self.assertEqual(self.frigate.restart.call_count, 2)
        self.assertEqual(self.files(), ["config.yml", "config.yml.bak"])

    def test_rollback_reports_frigate_still_down(self) -> None:
        self.frigate.restart.return_value = False

        with self.assertLogs("fleet_agent", "ERROR"):
            with self.assertRaisesRegex(ConfigError, "still down"):
                self.manager.apply(NEW_CONFIG)

        self.assertEqual(self.config.read_text(), OLD_CONFIG)

    def test_unchanged_config_does_not_restart(self) -> None:
        self.assertEqual(self.manager.apply(OLD_CONFIG), "Config unchanged")

        self.frigate.restart.assert_not_called()
        self.assertEqual(self.files(), ["config.yml"])

    def test_first_config_rolled_back_leaves_no_config(self) -> None:
        self.config.unlink()
        self.frigate.restart.side_effect = [False, True]

        with self.assertLogs("fleet_agent", "ERROR"), self.assertRaises(ConfigError):
            self.manager.apply(NEW_CONFIG)

        self.assertEqual(self.files(), [])


class FakeTime:
    def __init__(self) -> None:
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeFrigateApi:
    """A requests.Session for Frigate's internal API. Each stats call returns
    the next uptime; None is Frigate being down."""

    def __init__(
        self, uptimes: list[float | None], safe_mode: bool = False, restart: int = 200
    ) -> None:
        self.uptimes = uptimes
        self.safe_mode = safe_mode
        self.restart_status = restart
        self.posts: list[str] = []

    def get(self, url: str, timeout: float) -> MagicMock:
        if url.endswith("/api/config"):
            return http_response(200, {"safe_mode": self.safe_mode})

        uptime = self.uptimes.pop(0) if len(self.uptimes) > 1 else self.uptimes[0]
        if uptime is None:
            raise requests.ConnectionError("Frigate is restarting")
        return http_response(200, {"service": {"uptime": uptime}})

    def post(self, url: str, timeout: float) -> MagicMock:
        self.posts.append(url)
        return http_response(self.restart_status, {"success": True})


class TestFrigateRestart(unittest.TestCase):
    def restart(self, api: FakeFrigateApi, timeout: float = 60) -> bool:
        time = FakeTime()
        client = FrigateClient(
            "http://frigate:5000", api, time.clock, time.sleep, poll_seconds=3
        )
        return client.restart(timeout)

    def test_waits_for_frigate_to_really_restart(self) -> None:
        # still the old process, then down, then a fresh process
        api = FakeFrigateApi([1000, 1003, None, None, 4])

        self.assertTrue(self.restart(api))
        self.assertEqual(api.posts, ["http://frigate:5000/api/restart"])
        self.assertEqual(api.uptimes, [4])

    def test_safe_mode_counts_as_failed(self) -> None:
        self.assertFalse(self.restart(FakeFrigateApi([1000, None, 2], safe_mode=True)))

    def test_frigate_that_never_returns_times_out(self) -> None:
        self.assertFalse(self.restart(FakeFrigateApi([1000, None]), timeout=30))

    def test_old_process_still_running_is_not_a_restart(self) -> None:
        # uptime keeps growing: the restart never happened
        api = FakeFrigateApi([1000 + 3 * i for i in range(20)])

        self.assertFalse(self.restart(api, timeout=30))

    def test_failed_restart_request(self) -> None:
        with self.assertLogs("fleet_agent", "ERROR"):
            self.assertFalse(self.restart(FakeFrigateApi([1000], restart=500)))


class FakeConnection:
    """The portal's side of the WebSocket: sends the given messages after the
    first heartbeat arrives, then closes."""

    def __init__(self, messages: list[str]) -> None:
        self.messages = messages
        self.sent: list[dict] = []
        self.heartbeat_received = asyncio.Event()

    async def send(self, message: str) -> None:
        decoded = json.loads(message)
        self.sent.append(decoded)
        if decoded["type"] == "HEARTBEAT":
            self.heartbeat_received.set()

    def __aiter__(self) -> Any:
        return self.receive()

    async def receive(self) -> Any:
        await self.heartbeat_received.wait()
        for message in self.messages:
            yield message


class TestAgentProtocol(unittest.IsolatedAsyncioTestCase):
    async def test_heartbeat_and_commands(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = Path(directory.name) / "config.yml"
        config.write_text(OLD_CONFIG)

        frigate = MagicMock()
        frigate.restart.return_value = True
        collector = MagicMock()
        collector.collect.return_value = {"box_id": "box-7"}
        agent = FleetAgent(
            collector, ConfigManager(config, frigate), heartbeat_seconds=3600
        )

        def sync(command_id: str, text: str) -> str:
            return json.dumps(
                {"type": "SYNC_CONFIG", "id": command_id, "config_yaml": text}
            )

        connection = FakeConnection(
            [
                sync("c1", INVALID_YAML),
                sync("c2", NEW_CONFIG),
                json.dumps({"type": "REBOOT", "id": "c3"}),
                "not json",
                json.dumps({"type": "SYNC_CONFIG", "id": "c4"}),
            ]
        )

        with self.assertLogs("fleet_agent", "INFO"):
            await agent.session(connection)

        heartbeat, *results = connection.sent
        self.assertEqual(
            heartbeat, {"type": "HEARTBEAT", "payload": {"box_id": "box-7"}}
        )
        self.assertEqual(
            [(r["id"], r["ok"]) for r in results],
            [("c1", False), ("c2", True), ("c3", False), (None, False), ("c4", False)],
        )
        self.assertIn("Invalid YAML", results[0]["detail"])
        self.assertEqual(results[2]["detail"], "Unknown command")
        self.assertEqual(results[4]["detail"], "config_yaml is missing")
        for result in results:
            self.assertEqual(result["type"], "COMMAND_RESULT")
            self.assertRegex(result["timestamp_utc"], UTC_TIMESTAMP)

        self.assertEqual(config.read_text(), NEW_CONFIG)
        frigate.restart.assert_called_once()

    async def test_heartbeats_repeat_on_the_interval(self) -> None:
        collector = MagicMock()
        collector.collect.return_value = {"box_id": "box-7"}
        agent = FleetAgent(collector, MagicMock(), heartbeat_seconds=0.01)
        connection = FakeConnection([])

        task = asyncio.create_task(agent.send_heartbeats(connection))
        await asyncio.sleep(0.2)
        task.cancel()

        self.assertGreaterEqual(len(connection.sent), 3)


class TestSettings(unittest.TestCase):
    REQUIRED = {
        "BOX_ID": "box-7",
        "FLEET_WS_URL": "wss://portal.example.test/v1/fleet",
        "CLIENT_CERT": "/certs/client.crt",
        "CLIENT_KEY": "/certs/client.key",
        "CA_BUNDLE": "/certs/ca.crt",
    }

    def test_defaults(self) -> None:
        settings = Settings.from_env({**self.REQUIRED, "HEARTBEAT_SECONDS": "15"})

        self.assertEqual(settings.heartbeat_seconds, 15)
        self.assertEqual(settings.config_path, "/config/config.yml")
        self.assertEqual(settings.frigate_api_url, "http://127.0.0.1:5000")

    def test_rejects_missing_settings_and_plain_websocket(self) -> None:
        with self.assertRaisesRegex(ValueError, "BOX_ID"):
            Settings.from_env({**self.REQUIRED, "BOX_ID": ""})

        with self.assertRaisesRegex(ValueError, "wss://"):
            Settings.from_env({**self.REQUIRED, "FLEET_WS_URL": "ws://portal"})


if __name__ == "__main__":
    unittest.main()
