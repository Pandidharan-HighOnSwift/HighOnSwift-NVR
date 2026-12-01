# Starts the dev containers with NVIDIA GPU support when it is usable,
# otherwise on CPU. Use -Cpu to force CPU mode.
# This does not start the Frigate backend or the UI server.
param([switch]$Cpu)

Set-Location $PSScriptRoot

$baseImage = "frigate-devcontainer:latest"
$baseFiles = @("-f", "docker-compose.yml", "-f", "docker-compose.override.yml")

docker info --format "{{.ServerVersion}}" | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker is not running. Start Docker Desktop and try again."
    exit 1
}

# The GPU image is layered on the base image, and the GPU test below uses it
$found = docker images -q $baseImage
if (-not $found) {
    Write-Host "Building the base image (first run only, this takes a long time)"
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
} else {
    Write-Host "Starting in CPU mode"
}

docker compose @files up -d
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Normally created by the VS Code setup script, and required to run Frigate
if (-not (Test-Path "frigate\version.py")) {
    docker compose @files exec -T -w /workspace/frigate devcontainer make version
}
