#!/usr/bin/env bash
# Runs the HighOnSwift NVR demo on macOS and Linux. On Windows use demo.ps1.
#
#   bash demo.sh start | stop | status | logs [service]
#   bash demo.sh cameras
#   bash demo.sh add-camera <name> <rtsp-url | push>
#   bash demo.sh add-video <file.mp4>
#   bash demo.sh add-videos
#   bash demo.sh remove-camera <name>
#   bash demo.sh password
#   bash demo.sh reset
set -euo pipefail

cd "$(dirname "$0")"

# Git Bash on Windows would rewrite the /paths given to containers
export MSYS_NO_PATHCONV=1

files=(-f docker-compose.demo.yml)

compose() {
    docker compose "${files[@]}" "$@"
}

# a setting from the shell, else from .env
setting() {
    local value="${!1:-}"
    if [[ -z "$value" && -f .env ]]; then
        value="$(sed -n "s/^$1=//p" .env | tail -n 1 | tr -d '\r')"
    fi
    echo "$value"
}

ui_port() {
    local port
    port="$(setting DEMO_UI_PORT)"
    echo "${port:-8080}"
}

# the host having a GPU is not enough: Docker must be able to pass it in
has_nvidia() {
    [[ "$(uname -s)" != Darwin ]] &&
        command -v nvidia-smi >/dev/null 2>&1 &&
        docker run --rm --gpus all debian:12-slim nvidia-smi -L >/dev/null 2>&1
}

# "gpu" or "cpu". "start" decides; later commands use what it decided, so that
# a change to the cameras matches the stack that runs
select_hardware() {
    local hardware=""
    if [[ "${1:-}" != fresh && -f demo/runtime/hardware ]]; then
        hardware="$(cat demo/runtime/hardware)"
    fi
    if [[ -z "$hardware" ]]; then
        hardware="$(setting DEMO_HARDWARE)"
        if [[ -z "$hardware" ]]; then
            if has_nvidia; then hardware=gpu; else hardware=cpu; fi
        fi
        mkdir -p demo/runtime
        echo "$hardware" >demo/runtime/hardware
    fi
    case "$hardware" in
        gpu) files=(-f docker-compose.demo.yml -f docker-compose.demo.nvidia.yml) ;;
        cpu) ;;
        *)
            echo "DEMO_HARDWARE must be gpu or cpu, not '$hardware'" >&2
            exit 1
            ;;
    esac
}

require_docker() {
    if ! command -v docker >/dev/null 2>&1; then
        echo "Docker is not installed. Install Docker Desktop first (README, step 1)." >&2
        exit 1
    fi
    if ! docker info >/dev/null 2>&1; then
        echo "Docker is not running. Open Docker Desktop, wait until it says 'Engine running', and try again." >&2
        exit 1
    fi
}

# the camera config is changed with Frigate's own parser, inside its image
cameras() {
    mkdir -p demo/runtime/config
    compose run --rm --no-deps -T --entrypoint python3 \
        frigate /demo/cameras.py "$@"
}

download_images() {
    local image
    # a copy already here is good enough, such as when offline
    compose pull --ignore-pull-failures || true
    for image in $(compose config --images); do
        if ! docker image inspect "$image" >/dev/null 2>&1; then
            echo "Could not download $image. See README, 'Troubleshooting'." >&2
            exit 1
        fi
    done
}

wait_for_ui() {
    local port
    port="$(ui_port)"
    echo -n "Waiting for the NVR to start "
    for _ in $(seq 1 90); do
        if curl -fs "http://127.0.0.1:${port}/api/version" >/dev/null 2>&1; then
            echo " ready."
            return 0
        fi
        echo -n "."
        sleep 2
    done
    echo
    echo "The NVR did not answer. Run: bash demo.sh logs frigate" >&2
    return 1
}

restart_nvr() {
    if [[ -n "$(compose ps -q --status running frigate)" ]]; then
        echo "Restarting the NVR to apply the change"
        compose restart frigate
        wait_for_ui
    else
        echo "Start the demo with: bash demo.sh start"
    fi
}

command="${1:-}"
[[ $# -gt 0 ]] && shift

case "$command" in
    start)
        require_docker
        mkdir -p demo/runtime/config test-videos
        select_hardware fresh
        if [[ "${files[*]}" == *nvidia* ]]; then
            echo "NVIDIA GPU found: detection runs on the GPU"
        else
            echo "Running on the processor (no NVIDIA GPU in use)"
        fi
        echo "Downloading the images (the first time takes a while)"
        download_images
        echo "Preparing the cameras"
        cameras init
        compose up -d
        wait_for_ui
        echo
        echo "Open http://localhost:$(ui_port) in your browser."
        ;;
    stop)
        require_docker
        compose down
        ;;
    status)
        require_docker
        compose ps
        ;;
    logs)
        require_docker
        compose logs --tail 200 "$@"
        ;;
    cameras)
        require_docker
        select_hardware
        cameras list
        ;;
    add-camera)
        require_docker
        if [[ $# -lt 2 ]]; then
            echo "Usage: bash demo.sh add-camera <name> \"<rtsp-url>\"" >&2
            exit 1
        fi
        select_hardware
        cameras add "$@"
        restart_nvr
        ;;
    add-video)
        require_docker
        if [[ $# -lt 1 ]]; then
            echo "Usage: bash demo.sh add-video <file.mp4>" >&2
            exit 1
        fi
        select_hardware
        cameras video "$1"
        restart_nvr
        ;;
    add-videos)
        require_docker
        select_hardware
        cameras videos
        restart_nvr
        ;;
    remove-camera)
        require_docker
        if [[ $# -lt 1 ]]; then
            echo "Usage: bash demo.sh remove-camera <name>" >&2
            exit 1
        fi
        select_hardware
        cameras remove "$1"
        restart_nvr
        ;;
    password)
        require_docker
        password="$(compose logs --no-color frigate 2>/dev/null |
            sed -n 's/.*Password: *\([0-9A-Za-z]*\).*/\1/p' | tail -n 1)"
        if [[ -n "$password" ]]; then
            echo "User: admin"
            echo "Password: $password"
        else
            echo "The first-start password is no longer in the logs. Run 'bash demo.sh reset' for a new one." >&2
        fi
        ;;
    reset)
        require_docker
        echo "This deletes the demo's recordings, events, logs, users, zones and cameras."
        read -r -p "Type yes to continue: " answer
        if [[ "$answer" != "yes" ]]; then
            echo "Nothing was deleted."
            exit 0
        fi
        select_hardware
        compose down
        # on Linux the files the NVR wrote belong to root, so it removes them
        compose run --rm --no-deps -T --entrypoint find frigate /config -mindepth 1 -delete
        compose down -v
        rm -rf demo/runtime
        echo "Done. Start again with: bash demo.sh start"
        ;;
    *)
        sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
