# Starts the dev containers with NVIDIA GPU support when it is usable,
# otherwise on CPU. Use -Cpu to force CPU mode.
# This does not start the Frigate backend or the UI server.
# -DummyDvr also starts the 4-channel DVR simulator and gives the dev container
# the config for its cameras.
param([switch]$Cpu, [switch]$DummyDvr)

Set-Location $PSScriptRoot

$baseImage = "frigate-devcontainer:latest"
$baseFiles = @("-f", "docker-compose.yml", "-f", "docker-compose.override.yml")

docker info --format "{{.ServerVersion}}" | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker is not running. Start Docker Desktop and try again."
    exit 1
}

# Images built before a model was added to the Dockerfile do not contain it
$modelPath = "/yolox-model/yolox_s.onnx"

function Test-ImageHasModel($image) {
    if (-not (docker images -q $image)) { return $false }
    docker run --rm --entrypoint test $image -f $modelPath
    return $LASTEXITCODE -eq 0
}

# The GPU image is layered on the base image, and the GPU test below uses it
if (-not (Test-ImageHasModel $baseImage)) {
    Write-Host "Building the base image (the first build takes a long time)"
    docker compose @baseFiles build devcontainer
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$useGpu = $false
if ($Cpu) {
    Write-Host "CPU mode requested"
} elseif (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Host "No NVIDIA driver found, using CPU"
} else {
    nvidia-smi -L | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "No working NVIDIA GPU found, using CPU"
    } else {
        # The host having a GPU is not enough: Docker must be able to pass it in
        docker run --rm --gpus all --entrypoint nvidia-smi $baseImage -L
        if ($LASTEXITCODE -eq 0) {
            $useGpu = $true
        } else {
            Write-Host "Docker cannot access the GPU, using CPU"
        }
    }
}

$files = $baseFiles
if ($useGpu) {
    Write-Host "Starting in GPU mode"
    $files += @("-f", "docker-compose.gpu.yml")

    $gpuImage = "frigate-devcontainer-gpu:latest"
    if (-not (Test-ImageHasModel $gpuImage)) {
        Write-Host "Building the GPU image"
        docker compose @files build devcontainer
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} else {
    Write-Host "Starting in CPU mode"
}

if ($DummyDvr) {
    $files += @("-f", "docker-compose.dvr.yml", "-f", "docker-compose.dvr.dev.yml")

    # A copy, so that settings saved in the UI do not change the example
    if (-not (Test-Path "config\dummy-dvr.yml")) {
        Copy-Item "config\dummy-dvr.example.yml" "config\dummy-dvr.yml"
        Write-Host "Created config\dummy-dvr.yml"
    }

    # A DVR run on the edge stack leaves its network behind on the same subnet.
    # Removing it fails harmlessly if it does not exist or is still in use
    docker network rm highonswift-edge_dvr_net 2>$null | Out-Null
}

docker compose @files up -d
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Normally created by the VS Code setup script, and required to run Frigate
if (-not (Test-Path "frigate\version.py")) {
    docker compose @files exec -T -w /workspace/frigate devcontainer make version
}

if ($DummyDvr) {
    Write-Host "Dummy DVR is up. Start Frigate with:"
    Write-Host "  docker compose exec -w /workspace/frigate devcontainer python3 -m frigate"
}
