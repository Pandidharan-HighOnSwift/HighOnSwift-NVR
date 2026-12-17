"""Run the dummy DVR: MediaMTX plus one FFmpeg feeder per channel.

Each channel reads /videos/ch<N>.(mp4|mkv|avi) once and publishes two H.264
streams without audio: /ch<N>/main at the source size and /ch<N>/sub at
640x360, 10 fps. The video repeats forever. A channel without a file is skipped.
"""

import logging
import os
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("dummy-dvr")

CHANNELS = (1, 2, 3, 4)
EXTENSIONS = (".mp4", ".mkv", ".avi")
RTSP_PORT = 554
SUB_FILTER = (
    "scale=640:360:force_original_aspect_ratio=decrease,"
    "pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=10"
)
# a feeder that ran this long is healthy again, so its restart delay resets
STABLE_SECONDS = 60.0
MIN_DELAY = 2.0
MAX_DELAY = 30.0


@dataclass
class Feeder:
    channel: int
    command: list[str]
    process: subprocess.Popen | None = None
    started_at: float = 0.0
    restart_at: float = 0.0
    delay: float = MIN_DELAY


def find_video(videos_dir: Path, channel: int) -> Path | None:
    """Return the video file for a channel, or None if there is none."""
    if not videos_dir.is_dir():
        return None

    files = {p.name.lower(): p for p in videos_dir.iterdir() if p.is_file()}

    for extension in EXTENSIONS:
        match = files.get(f"ch{channel}{extension}")

        if match:
            return match

    return None


def _encode_args() -> list[str]:
    # like a DVR: no B-frames and a keyframe every 2 seconds
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "0",
        "-force_key_frames",
        "expr:gte(t,n_forced*2)",
    ]


def _output_args(url: str) -> list[str]:
    # packets larger than 1452 bytes make MediaMTX split them again
    output = ["-an", "-sn", "-dn", "-f", "rtsp", "-rtsp_transport", "tcp"]

    return output + ["-pkt_size", "1400", url]


def build_ffmpeg_command(
    channel: int,
    source: Path,
    start_offset: str = "",
    port: int = RTSP_PORT,
) -> list[str]:
    """Build the command that feeds the main and sub streams of a channel.

    One process feeds both, so they stay in step like on a real DVR.

    With an offset the command plays to the end and exits, and is then started
    again: FFmpeg's timestamps go backwards if -ss is used with -stream_loop.
    """
    base = f"rtsp://127.0.0.1:{port}/ch{channel}"
    command = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin"]
    command += ["-re"]

    if start_offset:
        command += ["-ss", start_offset]
    else:
        command += ["-stream_loop", "-1"]

    command += ["-i", str(source)]

    command += ["-map", "0:v:0", *_encode_args()]
    command += _output_args(f"{base}/main")

    command += ["-map", "0:v:0", "-vf", SUB_FILTER, *_encode_args()]
    command += ["-b:v", "512k", "-maxrate", "768k", "-bufsize", "1536k"]
    command += _output_args(f"{base}/sub")

    return command


def build_feeders(videos_dir: Path, env: Mapping[str, str]) -> list[Feeder]:
    """Build a feeder for every channel that has a video file."""
    feeders = []

    for channel in CHANNELS:
        source = find_video(videos_dir, channel)

        if source is None:
            logger.warning("ch%d: no video in %s, skipping", channel, videos_dir)
            continue

        offset = env.get(f"CH{channel}_START_OFFSET", "").strip()
        logger.info("ch%d: %s from %s", channel, source.name, offset or "the start")
        feeders.append(Feeder(channel, build_ffmpeg_command(channel, source, offset)))

    return feeders


def mediamtx_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return the environment that gives MediaMTX the viewer login."""
    result = dict(env)
    # index 1 is the viewer entry of authInternalUsers in mediamtx.yml
    result["MTX_AUTHINTERNALUSERS_1_USER"] = env.get("DVR_USER") or "admin"
    result["MTX_AUTHINTERNALUSERS_1_PASS"] = env.get("DVR_PASS") or "dvr12345"

    return result


def _wait_for_port(
    port: int, server: subprocess.Popen, stop: threading.Event, timeout: float = 15.0
) -> bool:
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline and not stop.is_set():
        if server.poll() is not None:
            return False

        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            stop.wait(0.2)

    return False


def supervise(feeder: Feeder, now: float) -> None:
    """Start a feeder, or schedule a restart if it has exited."""
    if feeder.process is None:
        if now >= feeder.restart_at:
            feeder.process = subprocess.Popen(feeder.command)
            feeder.started_at = now

        return

    code = feeder.process.poll()

    if code is None:
        return

    feeder.process = None

    # the end of a video that has a start offset. A quick exit is a fault, such
    # as an offset past the end
    if code == 0 and now - feeder.started_at >= MIN_DELAY:
        logger.info("ch%d: end of video, starting again", feeder.channel)
        feeder.restart_at = now
        feeder.delay = MIN_DELAY
        return

    if now - feeder.started_at >= STABLE_SECONDS:
        feeder.delay = MIN_DELAY

    logger.warning(
        "ch%d: ffmpeg exited with %s, restarting in %.0fs",
        feeder.channel,
        code,
        feeder.delay,
    )
    feeder.restart_at = now + feeder.delay
    feeder.delay = min(feeder.delay * 2, MAX_DELAY)


def stop_processes(processes: list[subprocess.Popen], timeout: float = 5.0) -> None:
    """Terminate the processes and kill any that do not exit in time."""
    for process in processes:
        if process.poll() is None:
            process.terminate()

    deadline = time.monotonic() + timeout

    for process in processes:
        try:
            process.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    videos_dir = Path(os.environ.get("VIDEOS_DIR", "/videos"))
    config = os.environ.get("MEDIAMTX_CONFIG", "/app/mediamtx.yml")
    server = subprocess.Popen(["mediamtx", config], env=mediamtx_env(os.environ))
    feeders: list[Feeder] = []
    exit_code = 0

    try:
        if _wait_for_port(RTSP_PORT, server, stop):
            feeders = build_feeders(videos_dir, os.environ)

            if not feeders:
                logger.warning("no videos found, add ch1.mp4 and restart")

        elif not stop.is_set():
            logger.error("mediamtx did not start")
            exit_code = 1

        while exit_code == 0 and not stop.is_set():
            if server.poll() is not None:
                logger.error("mediamtx exited with %s", server.returncode)
                exit_code = 1
                break

            for feeder in feeders:
                supervise(feeder, time.monotonic())

            stop.wait(0.5)
    finally:
        # feeders first, so they do not report a lost server
        stop_processes([f.process for f in feeders if f.process])
        stop_processes([server])

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
