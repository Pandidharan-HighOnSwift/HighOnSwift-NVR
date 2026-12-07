"""Tests for the fleet agent's media commands, with go2rtc, Frigate and S3
replaced by fakes."""

import asyncio
import base64
import json
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import FleetAgent, Settings  # noqa: E402
from media_bridge import (  # noqa: E402
    ClipExporter,
    MediaBridge,
    MediaError,
    PlaybackProxy,
    StreamManager,
)

GO2RTC = "http://frigate:1984"
FRIGATE = "http://frigate:5000"
UPLOAD_URL = (
    "https://bucket.s3.ap-south-1.amazonaws.com/box-1/clip.mp4"
    "?X-Amz-Expires=900&X-Amz-Signature=secret123"
)
OFFER = "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\n"
ANSWER = "v=0\r\no=- 3 4 IN IP4 172.18.0.2\r\ns=-\r\n"
CLIP = b"\x00\x00\x00\x18ftypmp42" + b"\x01" * 5000

START_UTC = "2026-12-07T05:00:00.250Z"
END_UTC = "2026-12-07T05:10:00.500Z"
# the window in whole seconds that cover it
T0 = int(datetime(2026, 12, 7, 5, tzinfo=UTC).timestamp())
T1 = T0 + 601


class FakeResponse:
    def __init__(
        self,
        status: int = 200,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status
        self.body = body
        self.headers = headers or {}

    @property
    def text(self) -> str:
        return self.body.decode()

    def iter_content(self, chunk_size: int = 1) -> Iterator[bytes]:
        for offset in range(0, len(self.body), chunk_size):
            yield self.body[offset : offset + chunk_size]

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeHttp:
    """Answers by method and URL prefix, and records every call."""

    def __init__(self, routes: dict[tuple[str, str], Any] | None = None) -> None:
        self.routes = routes or {}
        self.calls: list[dict[str, Any]] = []

    def _answer(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        data = kwargs.get("data")
        if hasattr(data, "read"):
            data = data.read()
        self.calls.append({**kwargs, "method": method, "url": url, "data": data})

        for (route_method, prefix), answer in self.routes.items():
            if route_method == method and url.startswith(prefix):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return FakeResponse(404)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._answer("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._answer("POST", url, **kwargs)

    def put(self, url: str, **kwargs: Any) -> FakeResponse:
        return self._answer("PUT", url, **kwargs)

    def methods(self) -> list[str]:
        return [call["method"] for call in self.calls]


def go2rtc_answering(response: Any) -> FakeHttp:
    return FakeHttp({("POST", f"{GO2RTC}/api/webrtc"): response})


def ids() -> Any:
    counter = iter(range(1, 100))
    return lambda: f"s{next(counter)}"


def stream_message(**overrides: Any) -> dict[str, Any]:
    return {"camera": "front_door", "sdp_offer": OFFER, **overrides}


def window(**overrides: Any) -> dict[str, Any]:
    return {
        "camera": "front_door",
        "start_utc": START_UTC,
        "end_utc": END_UTC,
        **overrides,
    }


def export_message(**overrides: Any) -> dict[str, Any]:
    return window(**{"upload_url": UPLOAD_URL, **overrides})


def clip_routes(clip: Any = None, upload: Any = None) -> dict[tuple[str, str], Any]:
    return {
        ("GET", f"{FRIGATE}/api/front_door/"): clip
        or FakeResponse(200, CLIP, {"Content-Type": "video/mp4"}),
        ("PUT", UPLOAD_URL): upload or FakeResponse(200),
    }


class TestStartStopStream(unittest.TestCase):
    def test_start_sends_the_offer_to_go2rtc_and_returns_its_answer(self) -> None:
        http = go2rtc_answering(FakeResponse(201, ANSWER.encode()))
        streams = StreamManager(GO2RTC, http, new_id=ids())

        detail, data = streams.start(stream_message())

        self.assertEqual(detail, "Stream started")
        self.assertEqual(
            data, {"session_id": "s1", "camera": "front_door", "sdp_answer": ANSWER}
        )
        (call,) = http.calls
        self.assertEqual(call["url"], f"{GO2RTC}/api/webrtc")
        self.assertEqual(call["params"], {"src": "front_door"})
        self.assertEqual(call["headers"], {"Content-Type": "application/sdp"})
        self.assertEqual(call["data"], OFFER.encode())

    def test_bad_requests_never_reach_go2rtc(self) -> None:
        cases = {
            "path in camera": stream_message(camera="../api"),
            "no camera": {"sdp_offer": OFFER},
            "no offer": {"camera": "front_door"},
            "offer is not SDP": stream_message(sdp_offer="hello"),
            "offer too large": stream_message(sdp_offer=OFFER + "a=x\r\n" * 20000),
        }
        for name, message in cases.items():
            with self.subTest(name):
                http = go2rtc_answering(FakeResponse(201, ANSWER.encode()))
                with self.assertRaises(MediaError):
                    StreamManager(GO2RTC, http).start(message)
                self.assertEqual(http.calls, [])

    def test_go2rtc_failures(self) -> None:
        cases = {
            "unknown stream": (FakeResponse(404, b"stream not found"), "HTTP 404"),
            "unreachable": (requests.ConnectionError("refused"), "unreachable"),
            "no answer": (FakeResponse(200, b"error"), "no SDP answer"),
        }
        for name, (response, reason) in cases.items():
            with self.subTest(name):
                streams = StreamManager(GO2RTC, go2rtc_answering(response))
                with self.assertRaisesRegex(MediaError, reason):
                    streams.start(stream_message())
                self.assertEqual(streams.sessions, {})

    def test_stream_limit_and_stop(self) -> None:
        http = go2rtc_answering(FakeResponse(201, ANSWER.encode()))
        streams = StreamManager(GO2RTC, http, max_streams=2, new_id=ids())
        streams.start(stream_message())
        streams.start(stream_message(camera="yard"))

        with self.assertRaisesRegex(MediaError, "2 live streams are already running"):
            streams.start(stream_message())
        self.assertEqual(len(http.calls), 2)

        self.assertEqual(
            streams.stop({"session_id": "s1"}), ("Stream stopped", {"session_id": "s1"})
        )
        _, data = streams.start(stream_message())
        self.assertEqual(data["session_id"], "s3")

        # the cloud may retry a stop
        self.assertEqual(streams.stop({"session_id": "s1"})[0], "Stream was not active")
        with self.assertRaisesRegex(MediaError, "session_id is missing"):
            streams.stop({})

    def test_forgotten_sessions_expire(self) -> None:
        now = [0.0]
        http = go2rtc_answering(FakeResponse(201, ANSWER.encode()))
        streams = StreamManager(
            GO2RTC, http, max_streams=1, session_seconds=60, clock=lambda: now[0]
        )
        streams.start(stream_message())
        now[0] = 30
        with self.assertRaises(MediaError):
            streams.start(stream_message())

        now[0] = 61
        streams.start(stream_message())
        self.assertEqual(len(streams.sessions), 1)


class TestFetchPlayback(unittest.TestCase):
    MANIFEST = b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=1\nindex-v1.m3u8\n"

    def proxy(
        self, response: Any, max_bytes: int = 1024
    ) -> tuple[PlaybackProxy, FakeHttp]:
        http = FakeHttp({("GET", f"{FRIGATE}/vod/"): response})
        return PlaybackProxy(FRIGATE, http, max_bytes), http

    def test_manifest_from_frigate_vod(self) -> None:
        proxy, http = self.proxy(
            FakeResponse(
                200, self.MANIFEST, {"Content-Type": "application/vnd.apple.mpegurl"}
            )
        )

        detail, data = proxy.fetch(window())

        self.assertEqual(detail, "Fetched index.m3u8")
        self.assertEqual(
            http.calls[0]["url"],
            f"{FRIGATE}/vod/front_door/start/{T0}/end/{T1}/index.m3u8",
        )
        self.assertEqual(data["content_type"], "application/vnd.apple.mpegurl")
        self.assertEqual(base64.b64decode(data["body_base64"]), self.MANIFEST)

    def test_segment_from_the_manifest(self) -> None:
        segment = bytes(range(256))
        proxy, http = self.proxy(
            FakeResponse(200, segment, {"Content-Type": "video/mp4"})
        )

        _, data = proxy.fetch(window(path="seg-1-v1.m4s"))

        self.assertTrue(http.calls[0]["url"].endswith(f"/end/{T1}/seg-1-v1.m4s"))
        self.assertEqual(data["path"], "seg-1-v1.m4s")
        self.assertEqual(base64.b64decode(data["body_base64"]), segment)

    def test_paths_outside_the_playback_are_refused(self) -> None:
        for path in ("../api/config", "a/b.ts", "..", ".env", "seg..m4s", "x" * 200, 5):
            with self.subTest(path=path):
                proxy, http = self.proxy(FakeResponse(200, b"x"))
                with self.assertRaisesRegex(MediaError, "Invalid playback path"):
                    proxy.fetch(window(path=path))
                self.assertEqual(http.calls, [])

    def test_times_must_be_a_utc_window(self) -> None:
        cases = {
            "no Z": window(start_utc="2026-12-07T05:00:00"),
            "offset instead of Z": window(start_utc="2026-12-07T05:00:00+00:00"),
            "date only": window(start_utc="2026-12-07Z"),
            "not a date": window(end_utc="2026-13-07T05:00:00Z"),
            "number": window(start_utc=1765083600),
            "missing": {"camera": "front_door", "end_utc": END_UTC},
            "end before start": window(start_utc=END_UTC, end_utc=START_UTC),
            "longer than a day": window(end_utc="2026-12-08T05:00:01Z"),
        }
        for name, message in cases.items():
            with self.subTest(name):
                proxy, http = self.proxy(FakeResponse(200, b"x"))
                with self.assertRaises(MediaError):
                    proxy.fetch(message)
                self.assertEqual(http.calls, [])

    def test_frigate_failures(self) -> None:
        cases = {
            "no recordings": (FakeResponse(404), "HTTP 404"),
            "unreachable": (requests.ConnectionError("refused"), "unreachable"),
            "too large": (FakeResponse(200, b"x" * 1025), "larger than 1024 bytes"),
        }
        for name, (response, reason) in cases.items():
            with self.subTest(name):
                proxy, _ = self.proxy(response)
                with self.assertRaisesRegex(MediaError, reason):
                    proxy.fetch(window())


class TestExportClip(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def exporter(self, http: FakeHttp, max_bytes: int = 10**6) -> ClipExporter:
        return ClipExporter(FRIGATE, http, tmp_dir=self.tmp.name, max_bytes=max_bytes)

    def test_clip_is_cut_by_frigate_and_put_to_the_signed_url(self) -> None:
        http = FakeHttp(clip_routes())
        exporter = self.exporter(http)

        detail = exporter.export(exporter.prepare(export_message()))

        self.assertEqual(detail, f"Uploaded {len(CLIP)} bytes")
        download, upload = http.calls
        self.assertEqual(
            download["url"], f"{FRIGATE}/api/front_door/start/{T0}/end/{T1}/clip.mp4"
        )
        self.assertEqual(upload["method"], "PUT")
        self.assertEqual(upload["url"], UPLOAD_URL)
        self.assertEqual(upload["data"], CLIP)
        self.assertEqual(
            upload["headers"],
            {"Content-Type": "video/mp4", "Content-Length": str(len(CLIP))},
        )
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_bad_requests_are_refused_before_any_download(self) -> None:
        cases = {
            "plain http upload": export_message(upload_url="http://bucket/clip.mp4"),
            "no upload url": window(),
            "upload url without host": export_message(upload_url="https:///clip.mp4"),
            "longer than 30 minutes": export_message(end_utc="2026-12-07T05:30:01Z"),
            "bad camera": export_message(camera="front door"),
        }
        for name, message in cases.items():
            with self.subTest(name):
                http = FakeHttp(clip_routes())
                with self.assertRaises(MediaError):
                    self.exporter(http).prepare(message)
                self.assertEqual(http.calls, [])

    def test_nothing_is_uploaded_without_a_clip(self) -> None:
        cases = {
            "no recordings": (FakeResponse(404), "HTTP 404"),
            "not video": (
                FakeResponse(200, b"{}", {"Content-Type": "application/json"}),
                "no video",
            ),
            "empty": (FakeResponse(200, b"", {"Content-Type": "video/mp4"}), "empty"),
            "unreachable": (requests.ConnectionError("refused"), "unreachable"),
        }
        for name, (response, reason) in cases.items():
            with self.subTest(name):
                http = FakeHttp(clip_routes(clip=response))
                exporter = self.exporter(http)
                with self.assertRaisesRegex(MediaError, reason):
                    exporter.export(exporter.prepare(export_message()))
                self.assertEqual(http.methods(), ["GET"])

    def test_clip_too_large_for_one_upload(self) -> None:
        http = FakeHttp(clip_routes())
        exporter = self.exporter(http, max_bytes=len(CLIP) - 1)
        with self.assertRaisesRegex(MediaError, "larger than"):
            exporter.export(exporter.prepare(export_message()))
        self.assertEqual(http.methods(), ["GET"])

    def test_upload_refused_by_s3(self) -> None:
        http = FakeHttp(clip_routes(upload=FakeResponse(403, b"<Error/>")))
        exporter = self.exporter(http)
        with self.assertRaisesRegex(MediaError, r"Upload failed \(HTTP 403\)"):
            exporter.export(exporter.prepare(export_message()))

    def test_upload_errors_never_reveal_the_signature(self) -> None:
        failure = requests.ConnectionError(
            f"Max retries exceeded with url: {UPLOAD_URL}"
        )
        http = FakeHttp(clip_routes(upload=failure))
        exporter = self.exporter(http)
        request = exporter.prepare(export_message())

        with self.assertRaises(MediaError) as caught:
            exporter.export(request)

        self.assertEqual(str(caught.exception), "Upload failed: ConnectionError")
        self.assertIsNone(caught.exception.__cause__)
        self.assertTrue(caught.exception.__suppress_context__)
        self.assertNotIn("secret123", repr(request))


class FakeConnection:
    def __init__(self, incoming: list[str] | None = None) -> None:
        self.incoming = incoming or []
        self.sent: list[dict[str, Any]] = []

    async def send(self, message: str) -> None:
        self.sent.append(json.loads(message))

    def __aiter__(self) -> Any:
        return self._iterate()

    async def _iterate(self) -> Any:
        for message in self.incoming:
            yield message


class TestAgentMediaCommands(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def agent(self, http: FakeHttp, with_media: bool = True) -> FleetAgent:
        collector = mock.Mock()
        collector.collect.return_value = {"box_id": "box-1"}
        media = MediaBridge(
            StreamManager(GO2RTC, http, new_id=ids()),
            PlaybackProxy(FRIGATE, http),
            ClipExporter(FRIGATE, http, tmp_dir=self.tmp.name),
        )
        return FleetAgent(
            collector,
            mock.Mock(),
            heartbeat_seconds=3600,
            media=media if with_media else None,
        )

    @staticmethod
    def command(command: str, **fields: Any) -> str:
        return json.dumps({"type": command, "id": "c1", **fields})

    async def finish_exports(self, agent: FleetAgent) -> None:
        await asyncio.gather(*agent.background_tasks)

    async def test_start_stream_result_carries_the_answer(self) -> None:
        agent = self.agent(go2rtc_answering(FakeResponse(201, ANSWER.encode())))

        reply = await agent.handle_message(
            self.command("START_STREAM", **stream_message())
        )

        self.assertEqual(reply["type"], "COMMAND_RESULT")
        self.assertEqual(reply["id"], "c1")
        self.assertEqual(reply["command"], "START_STREAM")
        self.assertTrue(reply["ok"])
        self.assertEqual(reply["data"]["sdp_answer"], ANSWER)
        self.assertTrue(reply["timestamp_utc"].endswith("Z"))

        stop = await agent.handle_message(self.command("STOP_STREAM", session_id="s1"))
        self.assertEqual((stop["ok"], stop["detail"]), (True, "Stream stopped"))

    async def test_fetch_playback_result(self) -> None:
        http = FakeHttp({("GET", f"{FRIGATE}/vod/"): FakeResponse(200, b"#EXTM3U\n")})
        agent = self.agent(http)

        reply = await agent.handle_message(self.command("FETCH_PLAYBACK", **window()))

        self.assertTrue(reply["ok"])
        self.assertEqual(base64.b64decode(reply["data"]["body_base64"]), b"#EXTM3U\n")

    async def test_refused_command_reports_why(self) -> None:
        agent = self.agent(FakeHttp())

        reply = await agent.handle_message(
            self.command("FETCH_PLAYBACK", **window(path="../api/config"))
        )

        self.assertFalse(reply["ok"])
        self.assertEqual(reply["detail"], "Invalid playback path")
        self.assertNotIn("data", reply)

    async def test_export_answers_at_once_then_reports_the_upload(self) -> None:
        http = FakeHttp(clip_routes())
        agent = self.agent(http)
        connection = FakeConnection()
        agent.connection = connection

        reply = await agent.handle_message(
            self.command("EXPORT_CLIP", **export_message())
        )
        self.assertEqual((reply["ok"], reply["detail"]), (True, "Export started"))

        await self.finish_exports(agent)
        (result,) = connection.sent
        self.assertEqual(result["type"], "EXPORT_RESULT")
        self.assertEqual(result["id"], "c1")
        self.assertEqual(result["command"], "EXPORT_CLIP")
        self.assertTrue(result["ok"])
        self.assertEqual(result["detail"], f"Uploaded {len(CLIP)} bytes")
        self.assertEqual(http.methods(), ["GET", "PUT"])

    async def test_failed_export_is_reported(self) -> None:
        agent = self.agent(FakeHttp(clip_routes(clip=FakeResponse(404))))
        connection = FakeConnection()
        agent.connection = connection

        await agent.handle_message(self.command("EXPORT_CLIP", **export_message()))
        await self.finish_exports(agent)

        (result,) = connection.sent
        self.assertFalse(result["ok"])
        self.assertIn("HTTP 404", result["detail"])

    async def test_invalid_export_is_refused_at_once(self) -> None:
        http = FakeHttp(clip_routes())
        agent = self.agent(http)

        reply = await agent.handle_message(
            self.command("EXPORT_CLIP", **export_message(upload_url="http://bucket/x"))
        )

        self.assertFalse(reply["ok"])
        self.assertEqual(agent.background_tasks, set())
        self.assertEqual(http.calls, [])

    async def test_export_finishing_while_disconnected_still_uploads(self) -> None:
        http = FakeHttp(clip_routes())
        agent = self.agent(http)

        await agent.handle_message(self.command("EXPORT_CLIP", **export_message()))
        await self.finish_exports(agent)

        self.assertEqual(http.methods(), ["GET", "PUT"])

    async def test_exports_run_one_at_a_time(self) -> None:
        running = 0
        most = 0
        counting = threading.Lock()

        def slow_export(request: Any) -> str:
            nonlocal running, most
            with counting:
                running += 1
                most = max(most, running)
            time.sleep(0.05)
            with counting:
                running -= 1
            return "done"

        agent = self.agent(FakeHttp())
        assert agent.media is not None
        agent.media.export = slow_export  # type: ignore[method-assign]
        for _ in range(3):
            await agent.handle_message(self.command("EXPORT_CLIP", **export_message()))
        await self.finish_exports(agent)

        self.assertEqual(most, 1)

    async def test_session_tracks_the_open_connection(self) -> None:
        agent = self.agent(go2rtc_answering(FakeResponse(201, ANSWER.encode())))
        connection = FakeConnection([self.command("START_STREAM", **stream_message())])

        await agent.session(connection)

        replies = [m for m in connection.sent if m["type"] == "COMMAND_RESULT"]
        self.assertTrue(replies[0]["ok"])
        self.assertIsNone(agent.connection)

    async def test_media_commands_are_unknown_without_a_bridge(self) -> None:
        agent = self.agent(FakeHttp(), with_media=False)
        reply = await agent.handle_message(
            self.command("START_STREAM", **stream_message())
        )
        self.assertEqual((reply["ok"], reply["detail"]), (False, "Unknown command"))


class TestMediaSettings(unittest.TestCase):
    REQUIRED = {
        "BOX_ID": "box-1",
        "FLEET_WS_URL": "wss://fleet.example.com/ws",
        "CLIENT_CERT": "/certs/client.crt",
        "CLIENT_KEY": "/certs/client.key",
        "CA_BUNDLE": "/certs/ca.crt",
    }

    def test_defaults(self) -> None:
        settings = Settings.from_env(self.REQUIRED)
        self.assertEqual(settings.go2rtc_api_url, "http://127.0.0.1:1984")
        self.assertEqual(settings.max_streams, 4)
        self.assertEqual(settings.export_tmp_dir, "/tmp")

    def test_from_environment(self) -> None:
        settings = Settings.from_env(
            {
                **self.REQUIRED,
                "GO2RTC_API_URL": GO2RTC,
                "MAX_STREAMS": "2",
                "EXPORT_TMP_DIR": "/scratch",
            }
        )
        self.assertEqual(settings.go2rtc_api_url, GO2RTC)
        self.assertEqual(settings.max_streams, 2)
        self.assertEqual(settings.export_tmp_dir, "/scratch")


if __name__ == "__main__":
    unittest.main()
