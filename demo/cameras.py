"""Add and remove cameras of the demo config. The demo scripts run this in the NVR
image. In the development container it writes config/config.yml.

A change is written only when Frigate accepts the whole config, so a mistake
cannot stop the NVR from starting.
"""

import argparse
import glob
import io
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, unquote

from ruamel.yaml import YAML

# where the NVR image keeps Frigate, then this checkout, for development
sys.path += ["/opt/frigate", str(Path(__file__).resolve().parent.parent)]

from frigate.config import FrigateConfig  # noqa: E402

CONFIG = Path("/config/config.yml")
TEMPLATE = Path(__file__).with_name("config.yml")
# the demo's database volume. Without it Frigate uses its usual place
DATABASE_DIR = Path("/db")
VIDEOS = Path("/media/test-videos")
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv")
MAX_DETECT_WIDTH = 1280
# a CPU keeps up with few cameras, so the demo starts with one video: the first
# of these that is there, else the first by name
FIRST_VIDEOS = ("hall_seg", "hall_wide", "pc", "pf", "showroom")
DETECT_FPS = 5
# camera names for the demo videos; any other video is named after its file
KNOWN_NAMES = {"hallseg": "hall_seg", "hallwide": "hall_wide"}
STREAM_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://")

yaml = YAML()


class CameraError(Exception):
    """A message for the person running the demo."""


def load() -> dict:
    if not CONFIG.exists():
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        CONFIG.write_text(TEMPLATE.read_text())
    config = yaml.load(CONFIG.read_text())
    if config.get("cameras") is None:
        config["cameras"] = {}
    return config


def save(config: dict) -> None:
    # two detector processes on a CPU, one on a GPU: set by the demo's compose
    # files only, so a developer's detectors are left alone
    detectors = int(os.environ.get("HOS_DETECTORS") or 0)
    if detectors:
        config["models"][0]["devices"] = ["onnx"] * detectors
    database = str((config.get("database") or {}).get("path", ""))
    if database.startswith(f"{DATABASE_DIR.as_posix()}/") and not DATABASE_DIR.is_dir():
        del config["database"]
    # without this, cameras added to the empty "{}" would all be on one line
    config["cameras"].fa.set_block_style()
    buffer = io.StringIO()
    yaml.dump(config, buffer)
    text = buffer.getvalue()
    if config["cameras"]:
        try:
            FrigateConfig.parse_yaml(text)
        except Exception as error:
            raise CameraError(
                f"Frigate rejected this change, so nothing was saved:\n{error}"
            ) from error
    CONFIG.write_text(text)


def camera_name(text: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if "anpr" in name or "number_plate" in name:
        return "vehicle_gate"
    return KNOWN_NAMES.get(name.replace("_", ""), name[:30].strip("_") or "camera")


def encode_credentials(url: str) -> str:
    """Escape a user name or password holding characters such as @ or #."""
    scheme, _, rest = url.partition("://")
    if "@" not in rest:
        return url
    credentials, _, address = rest.rpartition("@")
    user, separator, password = credentials.partition(":")
    encoded = quote(unquote(user), safe="")
    if separator:
        encoded += ":" + quote(unquote(password), safe="")
    return f"{scheme}://{encoded}@{address}"


def hide_password(url: str) -> str:
    return re.sub(r"(://[^:/@\s]+:)[^@/\s]*@", r"\1****@", url)


def probe(source: str) -> tuple[int, int]:
    """The width and height of the first video stream."""
    ffprobe = sorted(glob.glob("/usr/lib/ffmpeg/*/bin/ffprobe"))[-1]
    command = [ffprobe, "-v", "error", "-select_streams", "v:0"]
    command += ["-show_entries", "stream=width,height", "-of", "json"]
    if source.startswith(("rtsp://", "rtsps://")):
        command += ["-rtsp_transport", "tcp"]
    try:
        result = subprocess.run(
            command + [source], capture_output=True, text=True, timeout=30
        )
    except subprocess.TimeoutExpired as error:
        raise CameraError("No answer within 30 seconds.") from error
    streams = json.loads(result.stdout or "{}").get("streams") or []
    if result.returncode or not streams or not streams[0].get("width"):
        reason = hide_password(result.stderr.strip()) or "no video in the stream"
        raise CameraError(
            f"{reason}\nCheck the address, user name and password, and that this "
            "computer and the camera are on the same network."
        )
    return streams[0]["width"], streams[0]["height"]


def detect_settings(width: int, height: int) -> dict:
    if width > MAX_DETECT_WIDTH:
        height = round(height * MAX_DETECT_WIDTH / width)
        width = MAX_DETECT_WIDTH
    return {
        "width": width - width % 2,
        "height": height - height % 2,
        "fps": DETECT_FPS,
    }


def video_camera(path: Path) -> dict:
    return {
        "ffmpeg": {
            "inputs": [
                {
                    "path": str(path),
                    # play at real speed, for ever
                    "input_args": "-re -stream_loop -1 -fflags +genpts",
                    "roles": ["detect", "record"],
                }
            ]
        },
        "detect": detect_settings(*probe(str(path))),
    }


def videos() -> dict[str, Path]:
    """The test videos by camera name."""
    # macOS writes ._name.mp4 files on some drives: not videos
    return {
        camera_name(path.stem): path
        for path in sorted(VIDEOS.iterdir())
        if path.suffix.lower() in VIDEO_SUFFIXES and not path.name.startswith(".")
    }


def first_video() -> list[str]:
    found = videos()
    preferred = [name for name in FIRST_VIDEOS if name in found]
    return (preferred or list(found))[:1]


def pick_video(text: str) -> str:
    """The camera name of a video given by file name or camera name."""
    found = videos()
    name = text if text in found else camera_name(Path(text).stem)
    if name not in found:
        raise CameraError(
            f"No video {text} in test-videos/. There are: {', '.join(found) or 'none'}"
        )
    return name


def add_videos(config: dict, names: list[str] | None = None) -> None:
    """Add the videos of these camera names, else all of them."""
    for name, path in videos().items():
        if names is not None and name not in names:
            continue
        if name in config["cameras"]:
            continue
        try:
            config["cameras"][name] = video_camera(path)
        except CameraError as error:
            print(f"  skipped {path.name}: {error}")
            continue
        print(f"  camera {name:<16} <- test-videos/{path.name}")


def add_stream(config: dict, name: str, url: str, check: bool) -> None:
    if not re.fullmatch(r"[a-z0-9_]{1,30}", name):
        raise CameraError(
            "A camera name has only lower case letters, digits and _, like front_door."
        )
    if name in config["cameras"]:
        raise CameraError(f"A camera named {name} exists. Remove it first.")

    push = url == "push"
    if push:
        # the video is sent to this stream, such as by ffmpeg on the Mac. It has
        # no source: an empty list would be dropped when the NVR starts
        sources, size = None, (1280, 720)
    else:
        if not url.startswith(STREAM_PREFIXES):
            raise CameraError("The address must start with rtsp://, rtmp:// or http://")
        url = encode_credentials(url)
        size = (1280, 720)
        if check:
            print(f"Connecting to {hide_password(url)} ...", flush=True)
            size = probe(url)
            print(f"  video found: {size[0]}x{size[1]}")
        # browsers need H.264; an http (MJPEG) source is converted
        sources = [f"ffmpeg:{url}#video=h264" if url.startswith("http") else url]

    config.setdefault("go2rtc", {}).setdefault("streams", {})[name] = sources
    config["cameras"][name] = {
        "ffmpeg": {
            "inputs": [
                {
                    # go2rtc holds the one connection to the camera
                    "path": f"rtsp://127.0.0.1:8554/{name}",
                    "input_args": "preset-rtsp-restream",
                    "roles": ["detect", "record"],
                }
            ]
        },
        "detect": detect_settings(*size),
        "live": {"streams": {name: name}},
    }


def remove(config: dict, name: str) -> None:
    if name not in config["cameras"]:
        raise CameraError(
            f"No camera named {name}. Cameras: {', '.join(config['cameras']) or 'none'}"
        )
    del config["cameras"][name]
    streams = (config.get("go2rtc") or {}).get("streams") or {}
    streams.pop(name, None)
    if "go2rtc" in config and not streams:
        del config["go2rtc"]


def main() -> int:
    # checking a config logs warnings that mean nothing to the person running this
    logging.disable(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="add one test video when there is no camera")
    commands.add_parser("videos", help="add every test video not yet added")
    commands.add_parser("video", help="add one test video").add_argument("video")
    add = commands.add_parser("add")
    add.add_argument("name")
    add.add_argument("url")
    add.add_argument("--no-check", action="store_true")
    commands.add_parser("remove").add_argument("name")
    commands.add_parser("list")
    args = parser.parse_args()

    try:
        config = load()
        if args.command == "list":
            for name in config["cameras"]:
                print(name)
            return 0
        if args.command == "add":
            add_stream(config, args.name, args.url, not args.no_check)
        elif args.command == "remove":
            remove(config, args.name)
        elif args.command == "videos":
            add_videos(config)
        elif args.command == "video":
            add_videos(config, [pick_video(args.video)])
        elif not config["cameras"]:
            add_videos(config, first_video())
        save(config)
        if not config["cameras"]:
            print("No camera yet: there is no video file in test-videos/.")
    except CameraError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
