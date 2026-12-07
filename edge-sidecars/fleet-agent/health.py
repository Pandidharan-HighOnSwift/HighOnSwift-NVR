"""Heartbeat the fleet agent sends to the cloud portal every 30 seconds.

Every reading degrades to null (or an "available": false summary) when its
sensor, tool or service is missing, so one broken source never stops the
heartbeat.
"""

import json
import logging
import os
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger("fleet_agent.health")

SMARTCTL_TIMEOUT = 15
NPU_SENSOR_NAMES = ("hailo", "memx")


def utc_now() -> str:
    """The current time as ISO-8601 UTC, such as 2026-12-07T05:34:26.123Z."""
    now = datetime.now(UTC).isoformat(timespec="milliseconds")
    return now.removesuffix("+00:00") + "Z"


def read_millidegrees(path: Path) -> float | None:
    """A sysfs temperature in degrees Celsius, or None when unreadable."""
    try:
        return round(int(path.read_text().strip()) / 1000, 1)
    except (OSError, ValueError):
        return None


def _hwmon_devices(sys_root: Path) -> list[tuple[str, Path]]:
    devices = []
    for hwmon in sorted((sys_root / "class/hwmon").glob("hwmon*")):
        try:
            devices.append((hwmon.joinpath("name").read_text().strip(), hwmon))
        except OSError:
            continue
    return devices


def cpu_temperature(sys_root: Path = Path("/sys")) -> float | None:
    """The CPU package temperature, else the hottest thermal zone."""
    zones: dict[str, float] = {}
    for zone in sorted((sys_root / "class/thermal").glob("thermal_zone*")):
        temperature = read_millidegrees(zone / "temp")
        try:
            kind = zone.joinpath("type").read_text().strip()
        except OSError:
            continue
        if temperature is not None:
            zones[kind] = max(temperature, zones.get(kind, temperature))

    if "x86_pkg_temp" in zones:
        return zones["x86_pkg_temp"]

    for name, hwmon in _hwmon_devices(sys_root):
        # temp1 of coretemp is the package sensor
        if name == "coretemp":
            package = read_millidegrees(hwmon / "temp1_input")
            if package is not None:
                return package

    return max(zones.values()) if zones else None


def npu_temperature(
    sys_root: Path = Path("/sys"), sensor_path: str = ""
) -> float | None:
    """The NPU temperature from an explicit sysfs file, else from a Hailo or
    MemryX hwmon sensor. None when the accelerator exposes neither."""
    if sensor_path:
        return read_millidegrees(Path(sensor_path))

    for name, hwmon in _hwmon_devices(sys_root):
        if any(npu in name.lower() for npu in NPU_SENSOR_NAMES):
            for sensor in sorted(hwmon.glob("temp*_input")):
                temperature = read_millidegrees(sensor)
                if temperature is not None:
                    return temperature

    return None


def _smart_unavailable(device: str, error: str) -> dict[str, Any]:
    return {"available": False, "device": device or None, "error": error}


def smart_health(
    device: str,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """The HDD's S.M.A.R.T. overall health, from `smartctl -H -j`."""
    if not device:
        return _smart_unavailable(device, "No HDD device configured")

    try:
        result = run(
            ["smartctl", "-H", "-j", device],
            capture_output=True,
            text=True,
            timeout=SMARTCTL_TIMEOUT,
            check=False,
        )
    except FileNotFoundError:
        return _smart_unavailable(device, "smartctl is not installed")
    except subprocess.TimeoutExpired:
        return _smart_unavailable(device, "smartctl timed out")

    # smartctl reports problems through exit status bits, so parse its JSON
    # whatever the exit status is
    try:
        report = json.loads(result.stdout)
    except ValueError:
        return _smart_unavailable(
            device, f"Unreadable smartctl output (exit status {result.returncode})"
        )

    if not isinstance(report, dict):
        return _smart_unavailable(device, "Unexpected smartctl output")

    passed = (report.get("smart_status") or {}).get("passed")
    if passed is None:
        messages = (report.get("smartctl") or {}).get("messages") or []
        reasons = [m.get("string", "") for m in messages if isinstance(m, dict)]
        return _smart_unavailable(
            device,
            "; ".join(filter(None, reasons))
            or f"No SMART status (exit status {result.returncode})",
        )

    return {
        "available": True,
        "device": device,
        "passed": bool(passed),
        "model": report.get("model_name"),
        "temperature_c": (report.get("temperature") or {}).get("current"),
        "exit_status": result.returncode,
    }


def disk_usage_percent(path: str) -> float | None:
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None
    return round(usage.used / usage.total * 100, 1) if usage.total else None


def device_id(path: str) -> int | None:
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def camera_status(api_url: str, session: requests.Session) -> dict[str, Any] | None:
    """Per camera stream status from Frigate's stats, or None when Frigate is
    unreachable. A camera is online while frames arrive from its stream."""
    try:
        response = session.get(f"{api_url}/api/stats", timeout=5)
        response.raise_for_status()
        stats = response.json()
    except (requests.RequestException, ValueError) as error:
        logger.warning("Frigate stats unavailable: %s", error)
        return None

    cameras = stats.get("cameras") if isinstance(stats, dict) else None
    if not isinstance(cameras, dict):
        return {}

    status = {}
    for name, camera in cameras.items():
        if not isinstance(camera, dict):
            continue
        fps = camera.get("camera_fps") or 0
        status[name] = {
            "status": "online" if fps > 0 else "offline",
            "camera_fps": fps,
            "detection_fps": camera.get("detection_fps"),
        }
    return status


class HealthCollector:
    def __init__(
        self,
        box_id: str,
        frigate_api_url: str = "http://127.0.0.1:5000",
        ssd_path: str = "/config",
        hdd_path: str = "/hdd",
        hdd_device: str = "",
        npu_sensor_path: str = "",
        sys_root: Path = Path("/sys"),
        session: requests.Session | None = None,
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.box_id = box_id
        self.frigate_api_url = frigate_api_url.rstrip("/")
        self.ssd_path = ssd_path
        self.hdd_path = hdd_path
        self.hdd_device = hdd_device
        self.npu_sensor_path = npu_sensor_path
        self.sys_root = sys_root
        self.session = session or requests.Session()
        self.run = run

    def collect(self) -> dict[str, Any]:
        # an unmounted HDD leaves its mount point on the SSD, which would
        # otherwise report the SSD's usage as the HDD's
        hdd_device = device_id(self.hdd_path)
        hdd_mounted = hdd_device is not None and hdd_device != device_id(self.ssd_path)
        cameras = camera_status(self.frigate_api_url, self.session)

        return {
            "box_id": self.box_id,
            "timestamp_utc": utc_now(),
            "temperatures_c": {
                "cpu": cpu_temperature(self.sys_root),
                "npu": npu_temperature(self.sys_root, self.npu_sensor_path),
            },
            "hdd_smart": smart_health(self.hdd_device, self.run),
            "hdd_mounted": hdd_mounted,
            "disk_usage_percent": {
                "ssd": disk_usage_percent(self.ssd_path),
                "hdd": disk_usage_percent(self.hdd_path) if hdd_mounted else None,
            },
            "frigate_reachable": cameras is not None,
            "cameras": cameras or {},
        }
