#!/usr/bin/env bash
# Starts the HighOnSwift Edge stack on the best detection hardware present: a
# Hailo-8, else an NVIDIA GPU, else the CPU.
#
#   scripts/start-edge.sh [--build] [service...]
#
# HIGHONSWIFT_ACCELERATOR=hailo|nvidia|cpu skips the detection.
# HIGHONSWIFT_EXTRA_COMPOSE=file.yml adds another Compose file.
set -euo pipefail

cd "$(dirname "$0")/.."

has_hailo() {
    [[ -e /dev/hailo0 ]]
}

# the host having a GPU is not enough: Docker must be able to pass it in
has_nvidia() {
    command -v nvidia-smi >/dev/null 2>&1 &&
        docker run --rm --gpus all debian:12-slim nvidia-smi -L >/dev/null 2>&1
}

accelerator="${HIGHONSWIFT_ACCELERATOR:-}"
if [[ -z "$accelerator" ]]; then
    if has_hailo; then
        accelerator=hailo
    elif has_nvidia; then
        accelerator=nvidia
    else
        accelerator=cpu
    fi
fi

files=(-f docker-compose.edge.yml)
case "$accelerator" in
    hailo) files+=(-f docker-compose.hailo.yml) ;;
    nvidia) files+=(-f docker-compose.nvidia.yml) ;;
    cpu) ;;
    *)
        echo "HIGHONSWIFT_ACCELERATOR must be hailo, nvidia or cpu, not '$accelerator'" >&2
        exit 1
        ;;
esac

if [[ -n "${HIGHONSWIFT_EXTRA_COMPOSE:-}" ]]; then
    files+=(-f "$HIGHONSWIFT_EXTRA_COMPOSE")
fi

# Compose fails on a device that does not exist
if [[ -z "${RENDER_DEVICE:-}" && ! -e /dev/dri/renderD128 ]]; then
    export RENDER_DEVICE=/dev/null
fi

echo "Detection hardware: $accelerator"
docker compose "${files[@]}" up -d "$@"
