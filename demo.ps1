# Runs the HighOnSwift NVR demo on Windows. demo.sh is the same for macOS and Linux.
# Allow scripts in this window first:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
#
#   .\demo.ps1 start | stop | status | logs [service]
#   .\demo.ps1 cameras
#   .\demo.ps1 add-camera <name> <rtsp-url | push>
#   .\demo.ps1 add-video <file.mp4>
#   .\demo.ps1 add-videos
#   .\demo.ps1 remove-camera <name>
#   .\demo.ps1 password
#   .\demo.ps1 reset

# no param() block: it would read "--no-check" as a parameter name
$command = "$($args[0])"
$rest = @($args | Select-Object -Skip 1)

Set-Location $PSScriptRoot
$script:files = @("-f", "docker-compose.demo.yml")
$hardwareFile = "demo\runtime\hardware"

function Invoke-Compose {
    docker compose @script:files @args
}

# A setting from the shell, else from .env
function Get-DemoSetting($name) {
    $value = [Environment]::GetEnvironmentVariable($name)
    if (-not $value -and (Test-Path .env)) {
        $line = Get-Content .env | Where-Object { $_ -like "$name=*" } | Select-Object -Last 1
        if ($line) { $value = $line.Substring($name.Length + 1).Trim() }
    }
    return $value
}

function Get-UiPort {
    $port = Get-DemoSetting "DEMO_UI_PORT"
    if ($port) { return $port }
    return "8080"
}

function Confirm-Docker {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Write-Host "Docker is not installed. Install Docker Desktop first (README, step 1)."
        exit 1
    }
    docker info *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Docker is not running. Open Docker Desktop, wait until it says 'Engine running', and try again."
        exit 1
    }
}

# The host having a GPU is not enough: Docker must be able to pass it in
function Test-DockerNvidia {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $false }
    docker run --rm --gpus all debian:12-slim nvidia-smi -L *> $null
    return $LASTEXITCODE -eq 0
}

# "gpu" or "cpu". "start" decides; later commands use what it decided, so that a
# change to the cameras matches the stack that runs
function Select-Hardware([switch]$Fresh) {
    $hardware = ""
    if (-not $Fresh -and (Test-Path $hardwareFile)) {
        $hardware = (Get-Content $hardwareFile | Select-Object -First 1).Trim()
    }
    if (-not $hardware) {
        $hardware = Get-DemoSetting "DEMO_HARDWARE"
        if (-not $hardware) {
            if (Test-DockerNvidia) { $hardware = "gpu" } else { $hardware = "cpu" }
        }
        New-Item -ItemType Directory -Force demo\runtime | Out-Null
        Set-Content $hardwareFile $hardware -Encoding ascii
    }
    if ($hardware -eq "gpu") {
        $script:files = @("-f", "docker-compose.demo.yml", "-f", "docker-compose.demo.nvidia.yml")
    } elseif ($hardware -ne "cpu") {
        Write-Host "DEMO_HARDWARE must be gpu or cpu, not '$hardware'"
        exit 1
    }
}

# The camera config is changed with Frigate's own parser, inside its image
function Invoke-Cameras {
    New-Item -ItemType Directory -Force demo\runtime\config | Out-Null
    Invoke-Compose run --rm --no-deps -T --entrypoint python3 frigate /demo/cameras.py @args
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

function Get-Images {
    # a copy already here is good enough, such as when offline
    Invoke-Compose pull --ignore-pull-failures
    foreach ($image in (Invoke-Compose config --images)) {
        docker image inspect $image *> $null
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Could not download $image. See README, 'Troubleshooting'."
            exit 1
        }
    }
}

function Wait-ForUi {
    $url = "http://127.0.0.1:$(Get-UiPort)/api/version"
    Write-Host -NoNewline "Waiting for the NVR to start "
    foreach ($try in 1..90) {
        try {
            Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 5 | Out-Null
            Write-Host " ready."
            return
        } catch {
            Write-Host -NoNewline "."
            Start-Sleep -Seconds 2
        }
    }
    Write-Host ""
    Write-Host "The NVR did not answer. Run: .\demo.ps1 logs frigate"
    exit 1
}

function Restart-Nvr {
    if (Invoke-Compose ps -q --status running frigate) {
        Write-Host "Restarting the NVR to apply the change"
        Invoke-Compose restart frigate
        Wait-ForUi
    } else {
        Write-Host "Start the demo with: .\demo.ps1 start"
    }
}

function Assert-Arguments($count, $usage) {
    if ($rest.Count -lt $count) {
        Write-Host "Usage: .\demo.ps1 $usage"
        exit 1
    }
}

switch ($command) {
    "start" {
        Confirm-Docker
        New-Item -ItemType Directory -Force demo\runtime\config, test-videos | Out-Null
        Select-Hardware -Fresh
        if ($script:files -contains "docker-compose.demo.nvidia.yml") {
            Write-Host "NVIDIA GPU found: detection runs on the GPU"
        } else {
            Write-Host "Running on the processor (no NVIDIA GPU in use)"
        }
        Write-Host "Downloading the images (the first time takes a while)"
        Get-Images
        Write-Host "Preparing the cameras"
        Invoke-Cameras init
        Invoke-Compose up -d
        if ($LASTEXITCODE -ne 0) { exit 1 }
        Wait-ForUi
        Write-Host ""
        Write-Host "Open http://localhost:$(Get-UiPort) in your browser."
    }
    "stop" {
        Confirm-Docker
        Invoke-Compose down
    }
    "status" {
        Confirm-Docker
        Invoke-Compose ps
    }
    "logs" {
        Confirm-Docker
        Invoke-Compose logs --tail 200 @rest
    }
    "cameras" {
        Confirm-Docker
        Select-Hardware
        Invoke-Cameras list
    }
    "add-camera" {
        Confirm-Docker
        Assert-Arguments 2 "add-camera <name> '<rtsp-url>'"
        Select-Hardware
        Invoke-Cameras add @rest
        Restart-Nvr
    }
    "add-video" {
        Confirm-Docker
        Assert-Arguments 1 "add-video <file.mp4>"
        Select-Hardware
        Invoke-Cameras video $rest[0]
        Restart-Nvr
    }
    "add-videos" {
        Confirm-Docker
        Select-Hardware
        Invoke-Cameras videos
        Restart-Nvr
    }
    "remove-camera" {
        Confirm-Docker
        Assert-Arguments 1 "remove-camera <name>"
        Select-Hardware
        Invoke-Cameras remove $rest[0]
        Restart-Nvr
    }
    "password" {
        Confirm-Docker
        $found = Invoke-Compose logs --no-color frigate |
            Select-String -Pattern 'Password:\s*([0-9A-Za-z]+)' | Select-Object -Last 1
        if ($found) {
            Write-Host "User: admin"
            Write-Host "Password: $($found.Matches[0].Groups[1].Value)"
        } else {
            Write-Host "The first-start password is no longer in the logs. Run '.\demo.ps1 reset' for a new one."
        }
    }
    "reset" {
        Confirm-Docker
        Write-Host "This deletes the demo's recordings, events, logs, users, zones and cameras."
        if ((Read-Host "Type yes to continue") -ne "yes") {
            Write-Host "Nothing was deleted."
            exit 0
        }
        Select-Hardware
        Invoke-Compose down -v
        if (Test-Path demo\runtime) { Remove-Item demo\runtime -Recurse -Force }
        Write-Host "Done. Start again with: .\demo.ps1 start"
    }
    default {
        Get-Content $PSCommandPath -TotalCount 12 | Select-Object -Skip 4 |
            ForEach-Object { $_ -replace '^# ?', '' }
        exit 1
    }
}
