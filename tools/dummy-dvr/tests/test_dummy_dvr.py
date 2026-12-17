"""Tests for the dummy DVR config files and FFmpeg launcher."""

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

DVR_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = DVR_DIR.parents[1]

# the tools/dummy-dvr folder is not an importable package name
spec = importlib.util.spec_from_file_location(
    "stream_channels", DVR_DIR / "stream_channels.py"
)
stream_channels = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = stream_channels
spec.loader.exec_module(stream_channels)


def load_yaml(path: Path) -> dict:
    with path.open() as file:
        return yaml.safe_load(file)


def split_outputs(command: list[str]) -> tuple[list[str], list[str]]:
    """Split a command into the main and sub output arguments."""
    after_input = command[command.index("-i") + 2 :]
    end_of_main = next(i for i, a in enumerate(after_input) if a.startswith("rtsp://"))

    return after_input[: end_of_main + 1], after_input[end_of_main + 1 :]


def value_of(args: list[str], option: str) -> str:
    return args[args.index(option) + 1]


@pytest.fixture
def videos(tmp_path: Path) -> Path:
    for name in ("ch1.mp4", "ch3.MKV", "notes.txt"):
        (tmp_path / name).write_bytes(b"")

    return tmp_path


def test_mediamtx_requires_auth_to_read() -> None:
    config = load_yaml(DVR_DIR / "mediamtx.yml")

    assert config["rtsp"] is True
    assert config["rtspAddress"] == ":554"
    assert config["authMethod"] == "internal"

    feeder, viewer = config["authInternalUsers"]

    assert feeder["user"] == "any"
    assert feeder["ips"] == ["127.0.0.1", "::1"]
    assert [p["action"] for p in feeder["permissions"]] == ["publish"]
    assert (viewer["user"], viewer["pass"]) == ("admin", "dvr12345")
    assert [p["action"] for p in viewer["permissions"]] == ["read"]


def test_mediamtx_has_main_and_sub_for_four_channels() -> None:
    paths = load_yaml(DVR_DIR / "mediamtx.yml")["paths"]

    assert set(paths) == {f"ch{n}/{s}" for n in range(1, 5) for s in ("main", "sub")}


def test_compose_gives_dvr_a_static_ip() -> None:
    compose = load_yaml(REPO_DIR / "docker-compose.dvr.yml")
    dvr = compose["services"]["dummy-dvr"]

    assert dvr["networks"]["dvr_net"]["ipv4_address"] == (
        "${DUMMY_DVR_IP:-192.168.199.50}"
    )
    assert compose["networks"]["dvr_net"]["ipam"]["config"] == [
        {"subnet": "${DUMMY_DVR_SUBNET:-192.168.199.0/24}"}
    ]
    assert dvr["environment"]["DVR_USER"] == "${DVR_USER:-admin}"
    assert dvr["environment"]["DVR_PASS"] == "${DVR_PASS:-dvr12345}"
    assert {f"CH{n}_START_OFFSET" for n in range(1, 5)} <= set(dvr["environment"])
    assert "./dummy-dvr-videos:/videos:ro" in dvr["volumes"]


def test_compose_keeps_frigate_on_the_default_network() -> None:
    compose = load_yaml(REPO_DIR / "docker-compose.dvr.yml")

    assert compose["services"]["frigate"]["networks"] == ["default", "dvr_net"]


def test_command_publishes_main_and_sub() -> None:
    command = stream_channels.build_ffmpeg_command(2, Path("/videos/ch2.mp4"))
    main, sub = split_outputs(command)

    assert command[0] == "ffmpeg"
    assert "-re" in command[: command.index("-i")]
    assert value_of(command, "-stream_loop") == "-1"
    assert value_of(command, "-i") == str(Path("/videos/ch2.mp4"))
    assert main[-1] == "rtsp://127.0.0.1:554/ch2/main"
    assert sub[-1] == "rtsp://127.0.0.1:554/ch2/sub"

    for output in (main, sub):
        assert value_of(output, "-c:v") == "libx264"
        assert value_of(output, "-f") == "rtsp"
        assert "-an" in output

    assert "-vf" not in main
    assert "scale=640:360" in value_of(sub, "-vf")
    assert "fps=10" in value_of(sub, "-vf")


def test_offset_seeks_the_input(videos: Path) -> None:
    feeders = stream_channels.build_feeders(videos, {"CH3_START_OFFSET": "00:10:00"})
    commands = {f.channel: f.command for f in feeders}

    assert "-ss" not in commands[1]
    assert value_of(commands[3], "-ss") == "00:10:00"
    # an input option, so it must come before -i
    assert commands[3].index("-ss") < commands[3].index("-i")
    # FFmpeg cannot loop cleanly from an offset, so the supervisor restarts it
    assert "-stream_loop" not in commands[3]
    assert value_of(commands[1], "-stream_loop") == "-1"


def test_empty_offset_is_ignored(videos: Path) -> None:
    feeders = stream_channels.build_feeders(videos, {"CH1_START_OFFSET": " "})

    assert "-ss" not in feeders[0].command


def test_missing_channels_are_skipped(videos: Path) -> None:
    feeders = stream_channels.build_feeders(videos, {})

    assert [f.channel for f in feeders] == [1, 3]
    assert stream_channels.find_video(videos, 3) == videos / "ch3.MKV"
    assert stream_channels.find_video(videos, 2) is None


def test_missing_videos_folder_gives_no_feeders(tmp_path: Path) -> None:
    assert stream_channels.build_feeders(tmp_path / "missing", {}) == []


def test_viewer_login_comes_from_the_environment() -> None:
    env = stream_channels.mediamtx_env({"DVR_USER": "viewer", "DVR_PASS": "secret"})
    defaults = stream_channels.mediamtx_env({"DVR_PASS": ""})

    assert env["MTX_AUTHINTERNALUSERS_1_USER"] == "viewer"
    assert env["MTX_AUTHINTERNALUSERS_1_PASS"] == "secret"
    assert defaults["MTX_AUTHINTERNALUSERS_1_USER"] == "admin"
    assert defaults["MTX_AUTHINTERNALUSERS_1_PASS"] == "dvr12345"


class FakeProcess:
    def __init__(self, command: list[str]) -> None:
        self.code = None

    def poll(self):
        return self.code


def test_exited_feeder_is_restarted_with_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stream_channels.subprocess, "Popen", FakeProcess)
    feeder = stream_channels.Feeder(1, ["ffmpeg"])

    stream_channels.supervise(feeder, 100.0)
    first = feeder.process
    first.code = 1
    stream_channels.supervise(feeder, 101.0)

    assert feeder.process is None
    assert feeder.restart_at == 103.0

    stream_channels.supervise(feeder, 102.0)

    assert feeder.process is None

    stream_channels.supervise(feeder, 103.0)

    assert feeder.process is not None and feeder.process is not first
    assert feeder.delay == 4.0


def test_finished_video_starts_again_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stream_channels.subprocess, "Popen", FakeProcess)
    feeder = stream_channels.Feeder(1, ["ffmpeg"])

    stream_channels.supervise(feeder, 100.0)
    feeder.process.code = 0
    stream_channels.supervise(feeder, 700.0)

    assert feeder.restart_at == 700.0
    assert feeder.delay == stream_channels.MIN_DELAY
