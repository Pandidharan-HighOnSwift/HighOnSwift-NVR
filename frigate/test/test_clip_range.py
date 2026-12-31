"""Seeking in clips: a Range request gets 206 from a finished copy of the clip."""

import asyncio
import glob
import os
import subprocess as sp
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.testclient import TestClient
from peewee import SqliteDatabase

from frigate.api import media
from frigate.models import Recordings

FFMPEG = sorted(glob.glob("/usr/lib/ffmpeg/*/bin/ffmpeg"))[-1]


class TestClipRange(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        recording = os.path.join(self.tmp.name, "recording.mp4")
        sp.run(
            [FFMPEG, "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=10"]
            + ["-c:v", "mpeg4", recording],
            capture_output=True,
            check=True,
        )

        # a file, as the server thread opens a connection of its own
        self.db = SqliteDatabase(os.path.join(self.tmp.name, "test.db"))
        self.db.bind([Recordings])
        self.db.create_tables([Recordings])
        Recordings.insert(
            id="1",
            camera="cam",
            path=recording,
            start_time=1000.0,
            end_time=1002.0,
            duration=2.0,
        ).execute()

        self.clips = os.path.join(self.tmp.name, "seekable")
        for name, value in (
            ("CACHE_DIR", self.tmp.name),
            ("SEEKABLE_CLIP_DIR", self.clips),
        ):
            patcher = patch.object(media, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        app = FastAPI()
        app.frigate_config = SimpleNamespace(ffmpeg=SimpleNamespace(ffmpeg_path=FFMPEG))

        @app.get("/clip.mp4")
        async def clip(request: Request):
            return await media.recording_clip(request, "cam", 1000.0, 1002.0)

        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.db.close()
        self.tmp.cleanup()

    def test_ranges_come_from_one_finished_copy(self) -> None:
        first = self.client.get("/clip.mp4", headers={"Range": "bytes=0-"})
        size = len(first.content)

        with patch.object(media.sp, "run", side_effect=AssertionError("rebuilt")):
            middle = self.client.get("/clip.mp4", headers={"Range": "bytes=100-199"})
            tail = self.client.get("/clip.mp4", headers={"Range": "bytes=-50"})
            resumed = self.client.get(
                "/clip.mp4",
                headers={"Range": "bytes=10-19", "If-Range": first.headers["etag"]},
            )

        # the copy must still look like the same file on later requests
        self.assertEqual(resumed.status_code, 206)
        self.assertEqual(middle.headers["etag"], first.headers["etag"])

        self.assertEqual(first.status_code, 206)
        self.assertEqual(first.headers["content-type"], "video/mp4")
        self.assertEqual(first.headers["accept-ranges"], "bytes")
        self.assertEqual(middle.status_code, 206)
        self.assertEqual(middle.headers["content-range"], f"bytes 100-199/{size}")
        self.assertEqual(middle.content, first.content[100:200])
        self.assertEqual(tail.content, first.content[-50:])
        # the index is at the front, so a player can seek before loading it all
        self.assertLess(first.content.index(b"moov"), first.content.index(b"mdat"))
        self.assertEqual(glob.glob(os.path.join(self.tmp.name, "playlist_*")), [])
        self.assertEqual(len(os.listdir(self.clips)), 1)

    def test_download_without_a_range_is_streamed(self) -> None:
        response = self.client.get("/clip.mp4")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"moov", response.content)
        self.assertFalse(os.path.exists(self.clips))

    def test_long_clip_is_streamed(self) -> None:
        request = SimpleNamespace(headers={"range": "bytes=0-"}, app=self.client.app)

        with patch.object(media, "MAX_SEEKABLE_CLIP_SEC", 1):
            response = asyncio.run(media.recording_clip(request, "cam", 1000.0, 1002.0))

        self.assertIsInstance(response, StreamingResponse)
        self.assertNotIsInstance(response, FileResponse)

    def test_failed_copy_leaves_nothing_behind(self) -> None:
        with patch.object(
            media.sp, "run", side_effect=sp.CalledProcessError(1, "ffmpeg", b"", b"no")
        ):
            response = self.client.get("/clip.mp4", headers={"Range": "bytes=0-"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(os.listdir(self.clips), [])
        self.assertEqual(glob.glob(os.path.join(self.tmp.name, "playlist_*")), [])

    def test_prune_keeps_the_newest_copies(self) -> None:
        os.makedirs(self.clips)
        for age, name in enumerate(("new", "mid", "old")):
            path = os.path.join(self.clips, f"{name}.mp4")
            with open(path, "wb") as file:
                file.write(b"x" * 10)
            os.utime(path, (1000 - age, 1000 - age))

        with patch.object(media, "SEEKABLE_CLIP_CACHE_BYTES", 20):
            media._prune_seekable_clips(
                media.FilePath(self.clips), media.FilePath(self.clips, "new.mp4")
            )

        self.assertEqual(sorted(os.listdir(self.clips)), ["mid.mp4", "new.mp4"])


if __name__ == "__main__":
    unittest.main()
