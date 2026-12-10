# Starts the HighOnSwift Edge stack on this PC with the best detection hardware
# Docker can reach: a Hailo-8, else an NVIDIA GPU, else the CPU.
#
#   .\start-edge.ps1 [-Build] [-Accelerator hailo|nvidia|cpu] [-ExtraCompose file.yml] [service...]

# bare arguments are service names, never the value of -Accelerator
[CmdletBinding(PositionalBinding = $false)]
param(
    [switch]$Build,
    [string]$Accelerator = $env:HIGHONSWIFT_ACCELERATOR,
    [string]$ExtraCompose,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Services
)

Set-Location $PSScriptRoot

docker info --format "{{.ServerVersion}}" | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker is not running. Start Docker Desktop and try again."
    exit 1
}

# Whether Docker can pass a device through to a container
function Test-DockerDevice($path) {
    docker run --rm --device $path debian:12-slim true *> $null
    return $LASTEXITCODE -eq 0
}

# The host having a GPU is not enough: Docker must be able to pass it in
function Test-DockerNvidia {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $false }
    docker run --rm --gpus all debian:12-slim nvidia-smi -L *> $null
    return $LASTEXITCODE -eq 0
}

if (-not $Accelerator) {
    if (Test-DockerDevice "/dev/hailo0") {
        $Accelerator = "hailo"
    } elseif (Test-DockerNvidia) {
        $Accelerator = "nvidia"
    } else {
        $Accelerator = "cpu"
    }
}

$files = @("-f", "docker-compose.edge.yml")
switch ($Accelerator) {
    "hailo" { $files += @("-f", "docker-compose.hailo.yml") }
    "nvidia" { $files += @("-f", "docker-compose.nvidia.yml") }
    "cpu" { }
    default {
        Write-Host "-Accelerator must be hailo, nvidia or cpu, not '$Accelerator'"
        exit 1
    }
}
if ($ExtraCompose) { $files += @("-f", $ExtraCompose) }

# Compose fails on a device that does not exist
if (-not $env:RENDER_DEVICE -and -not (Test-DockerDevice "/dev/dri/renderD128")) {
    $env:RENDER_DEVICE = "/dev/null"
}

$upArgs = @("up", "-d")
if ($Build) { $upArgs += "--build" }
if ($Services) { $upArgs += $Services }

Write-Host "Detection hardware: $Accelerator"
docker compose @files @upArgs
exit $LASTEXITCODE
