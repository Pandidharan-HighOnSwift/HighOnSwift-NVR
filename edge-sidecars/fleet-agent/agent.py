"""Fleet agent: keeps an outbound mutual TLS WebSocket to the cloud portal open,
sends a heartbeat every 30 seconds and runs the portal's commands.

Messages are JSON objects with a "type":
    box -> cloud  {"type": "HEARTBEAT", "payload": {...}}
    cloud -> box  {"type": "SYNC_CONFIG", "id": "...", "config_yaml": "..."}
    box -> cloud  {"type": "COMMAND_RESULT", "id": "...", "command": "SYNC_CONFIG",
                   "ok": true, "detail": "...", "timestamp_utc": "..."}

The media commands START_STREAM, STOP_STREAM, FETCH_PLAYBACK and EXPORT_CLIP
are described in media_bridge. Their results may carry a "data" object.
"""

import asyncio
import contextlib
import json
import logging
import os
import random
import shutil
import ssl
import time
from collections.abc import Callable, Mapping
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any, Protocol

import requests
import yaml
from health import HealthCollector, utc_now
from media_bridge import COMMANDS as MEDIA_COMMANDS
from media_bridge import (
    ClipExporter,
    ExportRequest,
    MediaBridge,
    MediaError,
    PlaybackProxy,
    StreamManager,
)
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

logger = logging.getLogger("fleet_agent")

MAX_CONFIG_BYTES = 1_000_000
# Frigate may report its uptime a little late, and in whole seconds
UPTIME_TOLERANCE = 2.0


class ConfigError(ValueError):
    """A config the box refused or could not apply."""


def validate_config_yaml(text: str) -> dict[str, Any]:
    """Check that text is a plausible Frigate config, before it touches disk.

    Frigate validates the rest when it restarts, and a config it rejects is
    rolled back.
    """
    if len(text.encode()) > MAX_CONFIG_BYTES:
        raise ConfigError(f"Config is larger than {MAX_CONFIG_BYTES} bytes")

    try:
        config = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML: {error}") from error

    if not isinstance(config, dict):
        raise ConfigError("Config must be a YAML mapping")

    if not isinstance(config.get("cameras"), dict):
        raise ConfigError("Config must have a cameras mapping")

    return config


def atomic_write(path: Path, text: str) -> None:
    """Replace path with text so readers only ever see the old or new file,
    keeping the old file's permissions and owner."""
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())

        if path.exists():
            shutil.copymode(path, temporary)
            stat = path.stat()
            # Frigate runs as another user and must still read its config
            os.chown(temporary, stat.st_uid, stat.st_gid)

        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

    # make the rename itself durable
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class FrigateClient:
    """Restarts Frigate through its internal API and waits for it to return."""

    def __init__(
        self,
        api_url: str,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_seconds: float = 3.0,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.session = session or requests.Session()
        self.clock = clock
        self.sleep = sleep
        self.poll_seconds = poll_seconds

    def uptime(self) -> float | None:
        try:
            response = self.session.get(f"{self.api_url}/api/stats", timeout=5)
            response.raise_for_status()
            return float(response.json()["service"]["uptime"])
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return None

    def in_safe_mode(self) -> bool:
        """Whether Frigate started without cameras because the config failed.
        Unknown counts as not healthy."""
        try:
            response = self.session.get(f"{self.api_url}/api/config", timeout=5)
            response.raise_for_status()
            return bool(response.json().get("safe_mode", False))
        except (requests.RequestException, ValueError, AttributeError):
            return True

    def restart(self, timeout: float) -> bool:
        """Restart Frigate. Returns whether it came back healthy within timeout."""
        before = self.uptime() or 0.0
        started = self.clock()

        try:
            self.session.post(
                f"{self.api_url}/api/restart", timeout=10
            ).raise_for_status()
        except requests.RequestException as error:
            logger.error("Frigate restart request failed: %s", error)
            return False

        while self.clock() - started < timeout:
            self.sleep(self.poll_seconds)
            uptime = self.uptime()
            elapsed = self.clock() - started

            # without a restart, uptime keeps growing from where it was
            if uptime is not None and uptime < before + elapsed - UPTIME_TOLERANCE:
                return not self.in_safe_mode()

        return False


class ConfigManager:
    def __init__(
        self, path: Path, frigate: FrigateClient, restart_timeout: float = 180.0
    ) -> None:
        self.path = path
        self.backup_path = path.with_name(path.name + ".bak")
        self.frigate = frigate
        self.restart_timeout = restart_timeout

    def apply(self, text: str) -> str:
        """Validate, write and load a new Frigate config, rolling back to the
        previous one if Frigate does not come back healthy.

        Returns:
            What happened, for the command result.

        Raises:
            ConfigError: the config was refused or rolled back
        """
        validate_config_yaml(text)
        previous = self.path.read_text(encoding="utf-8") if self.path.exists() else None

        if previous == text:
            return "Config unchanged"

        if previous is not None:
            atomic_write(self.backup_path, previous)
        atomic_write(self.path, text)

        if self.frigate.restart(self.restart_timeout):
            return "Config applied and Frigate restarted"

        logger.error("Frigate did not come back with the new config, rolling back")
        if previous is None:
            self.path.unlink(missing_ok=True)
        else:
            atomic_write(self.path, previous)

        restored = self.frigate.restart(self.restart_timeout)
        raise ConfigError(
            "Frigate did not come back with the new config; the previous config "
            + ("was restored" if restored else "was restored but Frigate is still down")
        )


class Backoff:
    """Exponential backoff with jitter, so boxes do not reconnect in step."""

    def __init__(
        self,
        base: float = 1.0,
        cap: float = 60.0,
        rand: Callable[[], float] = random.random,
    ) -> None:
        self.base = base
        self.cap = cap
        self.rand = rand
        self.failures = 0

    def next_delay(self) -> float:
        delay = min(self.cap, self.base * 2 ** min(self.failures, 30))
        self.failures += 1
        return delay * (0.5 + self.rand() / 2)

    def reset(self) -> None:
        self.failures = 0


class Connection(Protocol):
    async def send(self, message: str) -> None: ...

    def __aiter__(self) -> Any: ...


def command_result(
    command_id: Any,
    command: Any,
    ok: bool,
    detail: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "type": "COMMAND_RESULT",
        "id": command_id,
        "command": command,
        "ok": ok,
        "detail": detail,
        "timestamp_utc": utc_now(),
    }
    if data is not None:
        result["data"] = data
    return result


class FleetAgent:
    def __init__(
        self,
        collector: HealthCollector,
        config_manager: ConfigManager,
        heartbeat_seconds: float = 30.0,
        media: MediaBridge | None = None,
    ) -> None:
        self.collector = collector
        self.config_manager = config_manager
        self.heartbeat_seconds = heartbeat_seconds
        self.media = media
        # a second config arriving mid-restart waits for the first
        self.sync_lock = asyncio.Lock()
        # clips are exported one at a time, to spare the HDD and the uplink
        self.export_lock = asyncio.Lock()
        # the open portal connection, for results that finish later
        self.connection: Connection | None = None
        self.background_tasks: set[asyncio.Task[None]] = set()

    async def handle_message(self, raw: str | bytes) -> dict[str, Any]:
        try:
            message = json.loads(raw)
            command = message["type"]
            command_id = message.get("id")
        except (ValueError, KeyError, TypeError, AttributeError):
            logger.warning("Ignoring unreadable message from the portal")
            return command_result(None, None, False, "Unreadable message")

        if command in MEDIA_COMMANDS and self.media is not None:
            return await self.handle_media(self.media, command_id, command, message)

        if command != "SYNC_CONFIG":
            return command_result(command_id, command, False, "Unknown command")

        config_yaml = message.get("config_yaml")
        if not isinstance(config_yaml, str):
            return command_result(command_id, command, False, "config_yaml is missing")

        async with self.sync_lock:
            try:
                detail = await asyncio.to_thread(self.config_manager.apply, config_yaml)
            except ConfigError as error:
                logger.warning("SYNC_CONFIG %s refused: %s", command_id, error)
                return command_result(command_id, command, False, str(error))

        logger.info("SYNC_CONFIG %s: %s", command_id, detail)
        return command_result(command_id, command, True, detail)

    async def handle_media(
        self,
        media: MediaBridge,
        command_id: Any,
        command: str,
        message: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            if command != "EXPORT_CLIP":
                detail, data = await asyncio.to_thread(media.handle, command, message)
                return command_result(command_id, command, True, detail, data)
            request = media.prepare_export(message)
        except MediaError as error:
            logger.warning("%s %s refused: %s", command, command_id, error)
            return command_result(command_id, command, False, str(error))

        # an upload can take minutes, so it must not hold up other commands
        task = asyncio.create_task(self.export_clip(media, command_id, request))
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)
        return command_result(command_id, command, True, "Export started")

    async def export_clip(
        self, media: MediaBridge, command_id: Any, request: ExportRequest
    ) -> None:
        """Export a clip and report how it went on whichever connection is
        open by then."""
        async with self.export_lock:
            try:
                detail = await asyncio.to_thread(media.export, request)
                ok = True
            except MediaError as error:
                detail, ok = str(error), False
            except Exception:
                logger.exception("EXPORT_CLIP %s failed", command_id)
                detail, ok = "Export failed unexpectedly", False

        logger.info("EXPORT_CLIP %s: %s", command_id, detail)
        result = command_result(command_id, "EXPORT_CLIP", ok, detail)
        result["type"] = "EXPORT_RESULT"

        if self.connection is None:
            logger.warning("EXPORT_CLIP %s finished while disconnected", command_id)
            return
        try:
            await self.connection.send(json.dumps(result))
        except WebSocketException as error:
            logger.warning("EXPORT_CLIP %s result not sent: %s", command_id, error)

    async def send_heartbeats(self, connection: Connection) -> None:
        while True:
            payload = await asyncio.to_thread(self.collector.collect)
            await connection.send(json.dumps({"type": "HEARTBEAT", "payload": payload}))
            await asyncio.sleep(self.heartbeat_seconds)

    async def session(self, connection: Connection) -> None:
        """Serve one connection until the portal closes it."""
        self.connection = connection
        heartbeats = asyncio.create_task(self.send_heartbeats(connection))
        try:
            async for raw in connection:
                reply = await self.handle_message(raw)
                await connection.send(json.dumps(reply))
        finally:
            if self.connection is connection:
                self.connection = None
            heartbeats.cancel()
            with contextlib.suppress(asyncio.CancelledError, WebSocketException):
                await heartbeats

    async def run(self, url: str, ssl_context: ssl.SSLContext, box_id: str) -> None:
        backoff = Backoff()

        while True:
            try:
                async with connect(
                    url,
                    ssl=ssl_context,
                    additional_headers={"X-Box-Id": box_id},
                    open_timeout=15,
                    ping_interval=20,
                    ping_timeout=20,
                ) as connection:
                    logger.info("Connected to %s", url)
                    backoff.reset()
                    await self.session(connection)
            except (TimeoutError, OSError, WebSocketException) as error:
                logger.warning("Fleet connection lost: %s", error)

            await asyncio.sleep(backoff.next_delay())


def create_ssl_context(
    client_cert: str, client_key: str, ca_bundle: str
) -> ssl.SSLContext:
    """Proves the box's identity and trusts only the portal's CA."""
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=ca_bundle)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(client_cert, client_key)
    return context


@dataclass(frozen=True)
class Settings:
    """Read from environment variables of the same name in upper case."""

    box_id: str
    fleet_ws_url: str
    client_cert: str
    client_key: str
    ca_bundle: str
    config_path: str = "/config/config.yml"
    frigate_api_url: str = "http://127.0.0.1:5000"
    heartbeat_seconds: int = 30
    restart_timeout: int = 180
    ssd_path: str = "/config"
    hdd_path: str = "/hdd"
    hdd_device: str = ""
    npu_temp_path: str = ""
    go2rtc_api_url: str = "http://127.0.0.1:1984"
    max_streams: int = 4
    export_tmp_dir: str = "/tmp"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        values: dict[str, Any] = {}
        missing = []

        for field in fields(cls):
            raw = env.get(field.name.upper())
            if raw:
                values[field.name] = int(raw) if field.type is int else raw
            elif field.default is MISSING:
                missing.append(field.name.upper())

        if missing:
            raise ValueError(f"Missing settings: {', '.join(missing)}")

        if not values["fleet_ws_url"].startswith("wss://"):
            raise ValueError("FLEET_WS_URL must be a wss:// URL")

        return cls(**values)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings = Settings.from_env()
    ssl_context = create_ssl_context(
        settings.client_cert, settings.client_key, settings.ca_bundle
    )

    agent = FleetAgent(
        HealthCollector(
            settings.box_id,
            settings.frigate_api_url,
            settings.ssd_path,
            settings.hdd_path,
            settings.hdd_device,
            settings.npu_temp_path,
        ),
        ConfigManager(
            Path(settings.config_path),
            FrigateClient(settings.frigate_api_url),
            settings.restart_timeout,
        ),
        settings.heartbeat_seconds,
        MediaBridge(
            StreamManager(settings.go2rtc_api_url, max_streams=settings.max_streams),
            PlaybackProxy(settings.frigate_api_url),
            ClipExporter(settings.frigate_api_url, tmp_dir=settings.export_tmp_dir),
        ),
    )
    asyncio.run(agent.run(settings.fleet_ws_url, ssl_context, settings.box_id))


if __name__ == "__main__":
    main()
