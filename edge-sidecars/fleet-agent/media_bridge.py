"""On-demand media for the cloud portal, over the fleet agent's control
connection: live WebRTC through go2rtc, and recorded video and clip exports
from Frigate.

Commands (cloud -> box), and the "data" of the COMMAND_RESULT each gets:
    START_STREAM    {"camera", "sdp_offer"}
                    -> {"session_id", "camera", "sdp_answer"}
    STOP_STREAM     {"session_id"} -> {"session_id"}
    FETCH_PLAYBACK  {"camera", "start_utc", "end_utc", "path"}
                    -> {"path", "content_type", "body_base64"}
    EXPORT_CLIP     {"camera", "start_utc", "end_utc", "upload_url"}
                    -> answered at once with "Export started". An EXPORT_RESULT
                       with the same id follows when the upload is done.

Times are ISO-8601 UTC ending in Z. For FETCH_PLAYBACK, path is
"index.m3u8" (the default), then the last part of each URL the manifests
list. upload_url is an S3 pre-signed PUT URL.
"""

import base64
import io
import logging
import math
import re
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, BinaryIO
from urllib.parse import urlsplit

import requests

logger = logging.getLogger("fleet_agent.media")

COMMANDS = frozenset({"START_STREAM", "STOP_STREAM", "FETCH_PLAYBACK", "EXPORT_CLIP"})

# Frigate camera names, which are also their go2rtc stream names
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
# one file name, such as index.m3u8 or seg-1-v1.m4s
PLAYBACK_FILE_PATTERN = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}")

MAX_SDP_BYTES = 64 * 1024
MAX_STREAMS = 4
STREAM_SESSION_SECONDS = 3600.0
MAX_PLAYBACK_SECONDS = 24 * 3600
# one HLS segment of a high bitrate stream fits
MAX_PLAYBACK_BYTES = 16 * 1024 * 1024
MAX_EXPORT_SECONDS = 30 * 60
# below S3's 5 GB limit for a single PUT
MAX_CLIP_BYTES = 4 * 1024**3
CHUNK_BYTES = 1024 * 1024


class MediaError(ValueError):
    """A media command the box refused or could not complete."""


def _text_field(message: Mapping[str, Any], name: str) -> str:
    value = message.get(name)
    if not isinstance(value, str) or not value:
        raise MediaError(f"{name} is missing")
    return value


def camera_name(message: Mapping[str, Any]) -> str:
    name = _text_field(message, "camera")
    if not NAME_PATTERN.fullmatch(name):
        raise MediaError("Invalid camera name")
    return name


def parse_utc(value: Any, name: str) -> float:
    """Seconds since the epoch from an ISO-8601 UTC time ending in Z."""
    if not isinstance(value, str) or "T" not in value or not value.endswith("Z"):
        raise MediaError(f"{name} must be an ISO-8601 UTC time ending in Z")
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError as error:
        raise MediaError(f"{name} is not a valid time") from error


def utc_window(message: Mapping[str, Any], max_seconds: int) -> tuple[int, int]:
    """The [start_utc, end_utc] window in whole seconds that cover it."""
    start = parse_utc(message.get("start_utc"), "start_utc")
    end = parse_utc(message.get("end_utc"), "end_utc")
    if end <= start:
        raise MediaError("end_utc must be after start_utc")
    if end - start > max_seconds:
        raise MediaError(f"The window is longer than {max_seconds} seconds")
    return math.floor(start), math.ceil(end)


def _copy_limited(response: requests.Response, sink: BinaryIO, max_bytes: int) -> int:
    size = 0
    for chunk in response.iter_content(CHUNK_BYTES):
        size += len(chunk)
        if size > max_bytes:
            raise MediaError(f"The response is larger than {max_bytes} bytes")
        sink.write(chunk)
    return size


@dataclass
class StreamSession:
    session_id: str
    camera: str
    started: float


class StreamManager:
    """Live WebRTC sessions through go2rtc. The cloud relays the viewer's SDP
    offer and go2rtc's answer; the media then flows between them directly or
    through a TURN relay.

    go2rtc ends a session when the viewer closes its peer connection, and its
    HTTP API cannot end one. The sessions counted here only limit how many
    streams the cloud may start at once, to spare the box's uplink.
    """

    def __init__(
        self,
        go2rtc_url: str,
        session: requests.Session | None = None,
        max_streams: int = MAX_STREAMS,
        session_seconds: float = STREAM_SESSION_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self.go2rtc_url = go2rtc_url.rstrip("/")
        self.session = session or requests.Session()
        self.max_streams = max_streams
        self.session_seconds = session_seconds
        self.clock = clock
        self.new_id = new_id
        self.sessions: dict[str, StreamSession] = {}

    def _expire(self) -> None:
        now = self.clock()
        for session_id, stream in list(self.sessions.items()):
            if now - stream.started > self.session_seconds:
                del self.sessions[session_id]

    def start(self, message: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        camera = camera_name(message)
        offer = _text_field(message, "sdp_offer")
        if len(offer.encode()) > MAX_SDP_BYTES or not offer.startswith("v=0"):
            raise MediaError("Invalid SDP offer")

        self._expire()
        if len(self.sessions) >= self.max_streams:
            raise MediaError(
                f"{self.max_streams} live streams are already running; stop one first"
            )

        try:
            response = self.session.post(
                f"{self.go2rtc_url}/api/webrtc",
                params={"src": camera},
                data=offer.encode(),
                headers={"Content-Type": "application/sdp"},
                timeout=15,
            )
        except requests.RequestException as error:
            raise MediaError(f"go2rtc is unreachable: {error}") from error

        if response.status_code not in (200, 201):
            raise MediaError(
                f"go2rtc refused the stream for {camera} (HTTP {response.status_code})"
            )

        answer = response.text
        if not answer.startswith("v=0"):
            raise MediaError("go2rtc returned no SDP answer")

        session_id = self.new_id()
        self.sessions[session_id] = StreamSession(session_id, camera, self.clock())
        return "Stream started", {
            "session_id": session_id,
            "camera": camera,
            "sdp_answer": answer,
        }

    def stop(self, message: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        session_id = _text_field(message, "session_id")
        stopped = self.sessions.pop(session_id, None)
        # stopping twice is fine, so the cloud can retry
        detail = "Stream stopped" if stopped else "Stream was not active"
        return detail, {"session_id": session_id}


class PlaybackProxy:
    """Recorded video as HLS from Frigate's VOD endpoint."""

    def __init__(
        self,
        frigate_url: str,
        session: requests.Session | None = None,
        max_bytes: int = MAX_PLAYBACK_BYTES,
    ) -> None:
        self.frigate_url = frigate_url.rstrip("/")
        self.session = session or requests.Session()
        self.max_bytes = max_bytes

    def fetch(self, message: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
        camera = camera_name(message)
        start, end = utc_window(message, MAX_PLAYBACK_SECONDS)
        path = message.get("path") or "index.m3u8"
        if (
            not isinstance(path, str)
            or not PLAYBACK_FILE_PATTERN.fullmatch(path)
            or ".." in path
        ):
            raise MediaError("Invalid playback path")

        url = f"{self.frigate_url}/vod/{camera}/start/{start}/end/{end}/{path}"
        body = io.BytesIO()
        try:
            with self.session.get(url, stream=True, timeout=(5, 60)) as response:
                if response.status_code != 200:
                    raise MediaError(
                        f"Frigate returned HTTP {response.status_code} for {path}"
                    )
                content_type = response.headers.get(
                    "Content-Type", "application/octet-stream"
                )
                _copy_limited(response, body, self.max_bytes)
        except requests.RequestException as error:
            raise MediaError(f"Frigate is unreachable: {error}") from error

        return f"Fetched {path}", {
            "path": path,
            "content_type": content_type,
            "body_base64": base64.b64encode(body.getvalue()).decode("ascii"),
        }


@dataclass(frozen=True)
class ExportRequest:
    camera: str
    start: int
    end: int
    # signed, so kept out of logs
    upload_url: str = field(repr=False)


class ClipExporter:
    """Cuts an MP4 clip from Frigate's recordings and uploads it to S3."""

    def __init__(
        self,
        frigate_url: str,
        session: requests.Session | None = None,
        tmp_dir: str | None = None,
        max_bytes: int = MAX_CLIP_BYTES,
    ) -> None:
        self.frigate_url = frigate_url.rstrip("/")
        self.session = session or requests.Session()
        self.tmp_dir = tmp_dir
        self.max_bytes = max_bytes

    def prepare(self, message: Mapping[str, Any]) -> ExportRequest:
        """Check the command before the export is queued."""
        camera = camera_name(message)
        start, end = utc_window(message, MAX_EXPORT_SECONDS)
        upload_url = _text_field(message, "upload_url")
        parts = urlsplit(upload_url)
        if parts.scheme != "https" or not parts.hostname:
            raise MediaError("upload_url must be an https:// URL")
        return ExportRequest(camera, start, end, upload_url)

    def export(self, request: ExportRequest) -> str:
        url = (
            f"{self.frigate_url}/api/{request.camera}"
            f"/start/{request.start}/end/{request.end}/clip.mp4"
        )

        # S3 needs the length up front, so the clip is spooled to disk first.
        # The file has no name and disappears even if the agent dies.
        with tempfile.TemporaryFile(dir=self.tmp_dir) as clip:
            try:
                with self.session.get(url, stream=True, timeout=(10, 600)) as response:
                    if response.status_code != 200:
                        raise MediaError(
                            f"Frigate returned HTTP {response.status_code} for the clip"
                        )
                    if not response.headers.get("Content-Type", "").startswith(
                        "video/"
                    ):
                        raise MediaError("Frigate returned no video for that window")
                    size = _copy_limited(response, clip, self.max_bytes)
            except requests.RequestException as error:
                raise MediaError(f"Frigate is unreachable: {error}") from error

            if size == 0:
                raise MediaError("Frigate returned an empty clip")

            clip.seek(0)
            try:
                upload = self.session.put(
                    request.upload_url,
                    data=clip,
                    headers={"Content-Type": "video/mp4", "Content-Length": str(size)},
                    timeout=(10, 900),
                )
            except requests.RequestException as error:
                # the error text would carry the URL and its signature
                raise MediaError(f"Upload failed: {type(error).__name__}") from None

            if not 200 <= upload.status_code < 300:
                raise MediaError(f"Upload failed (HTTP {upload.status_code})")

        logger.info(
            "Uploaded %d bytes of %s to %s",
            size,
            request.camera,
            urlsplit(request.upload_url).hostname,
        )
        return f"Uploaded {size} bytes"


class MediaBridge:
    def __init__(
        self, streams: StreamManager, playback: PlaybackProxy, exporter: ClipExporter
    ) -> None:
        self.streams = streams
        self.playback = playback
        self.exporter = exporter

    def handle(
        self, command: str, message: Mapping[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Run a quick command. Returns the detail and data of its result.
        EXPORT_CLIP goes through prepare_export and export instead."""
        if command == "START_STREAM":
            return self.streams.start(message)
        if command == "STOP_STREAM":
            return self.streams.stop(message)
        if command == "FETCH_PLAYBACK":
            return self.playback.fetch(message)
        raise MediaError(f"{command} is not a quick media command")

    def prepare_export(self, message: Mapping[str, Any]) -> ExportRequest:
        return self.exporter.prepare(message)

    def export(self, request: ExportRequest) -> str:
        return self.exporter.export(request)
