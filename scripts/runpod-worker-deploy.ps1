<#
.SYNOPSIS
  Build and push the RunPod GPU worker, check a running one, and send it models.

.DESCRIPTION
  build-push     Build edge-sidecars/gpu-worker/Dockerfile and push it to GHCR.
                 Log in first with: docker login ghcr.io -u <github user>
  check-health   Call GET /health on a running worker and fail unless every
                 model is loaded on CUDA.
  upload-models  Send the model files to a Pod with runpodctl send.

  -DryRun prints what build-push, check-health or upload-models would do.

.EXAMPLE
  .\scripts\runpod-worker-deploy.ps1 -Action build-push -DryRun

.EXAMPLE
  .\scripts\runpod-worker-deploy.ps1 -Action check-health -RemoteUrl https://<pod-id>-8000.proxy.runpod.net

.EXAMPLE
  .\scripts\runpod-worker-deploy.ps1 -Action upload-models -ModelsDir .\models
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('build-push', 'check-health', 'upload-models')]
    [string]$Action,

    [string]$RemoteUrl,

    [string]$ModelsDir,

    [switch]$DryRun
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$Image = 'ghcr.io/pandidharan-highonswift/highonswift-gpu-worker:l4'
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) { $ModelsDir = Join-Path $RepoRoot 'models' }

function Invoke-Tool {
    param([string]$Tool, [string[]]$Arguments)

    $shown = $Arguments | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    Write-Host "> $Tool $($shown -join ' ')"
    if ($DryRun) { return }
    # these tools write progress to stderr, which must not stop the script
    $ErrorActionPreference = 'Continue'
    & $Tool @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Tool $($Arguments[0]) failed with exit code $LASTEXITCODE" }
}

function Assert-Command {
    param([string]$Name)

    if (-not $DryRun -and -not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "$Name was not found on PATH"
    }
}

function Publish-WorkerImage {
    Assert-Command docker
    # edge-sidecars is the context: the Dockerfile copies analytics-engine/anpr.py
    $context = Join-Path $RepoRoot 'edge-sidecars'
    $dockerfile = Join-Path $context 'gpu-worker\Dockerfile'
    if (-not (Test-Path $dockerfile)) { throw "Dockerfile not found: $dockerfile" }

    Invoke-Tool docker @('build', '--platform', 'linux/amd64', '-f', $dockerfile, '-t', $Image, $context)
    Invoke-Tool docker @('push', $Image)
    if ($DryRun) { Write-Host 'Dry run: nothing was built or pushed.' }
    else { Write-Host "Pushed $Image" }
}

function Test-WorkerHealth {
    if (-not $RemoteUrl) { throw '-Action check-health needs -RemoteUrl' }
    $url = $RemoteUrl.TrimEnd('/') + '/health'
    Write-Host "> GET $url"
    if ($DryRun) { Write-Host 'Dry run: no request was sent.'; return }

    $health = Invoke-RestMethod -Uri $url -TimeoutSec 30
    $names = @($health.PSObject.Properties.Name)
    if ($names -notcontains 'status' -or $names -notcontains 'models') {
        throw "$url did not answer like the GPU worker"
    }

    $problems = @()
    if ($health.status -ne 'ok') { $problems += "status is '$($health.status)'" }
    # gpu_available only says the CUDA build is installed, not that a GPU is in
    # use, so each model's own provider is what counts
    foreach ($model in $health.models.PSObject.Properties) {
        $loaded = $model.Value.loaded
        $provider = $model.Value.provider
        Write-Host ('  {0,-17} loaded={1,-5} {2}' -f $model.Name, $loaded, $provider)
        if (-not $loaded) { $problems += "$($model.Name) is not loaded" }
        elseif ($provider -ne 'CUDAExecutionProvider') { $problems += "$($model.Name) runs on $provider, not CUDA" }
    }
    if (@($health.models.PSObject.Properties).Count -eq 0) { $problems += 'no models were reported' }

    if ($problems.Count) { throw "Worker is not healthy: $($problems -join '; ')" }
    Write-Host 'Healthy: every model is loaded on CUDA.'
}

function Send-Models {
    Assert-Command runpodctl
    if (-not (Test-Path $ModelsDir -PathType Container)) { throw "Models folder not found: $ModelsDir" }
    $files = @(Get-ChildItem -Path $ModelsDir -File | Where-Object { $_.Extension -eq '.onnx' })
    if (-not $files.Count) { throw "No *.onnx files in $ModelsDir" }
    # the plate OCR model does not load without its config
    $files += @(Get-ChildItem -Path $ModelsDir -File | Where-Object { $_.Name -like '*_plate_config.yaml' })

    $stage = Join-Path ([IO.Path]::GetTempPath()) "hos-models-$([guid]::NewGuid().ToString('N'))"
    $folder = Join-Path $stage 'models'
    foreach ($file in $files) { Write-Host ('  {0} ({1:N1} MB)' -f $file.Name, ($file.Length / 1MB)) }
    if (-not $DryRun) {
        New-Item -ItemType Directory -Path $folder | Out-Null
        $files | Copy-Item -Destination $folder
        Write-Host 'On the Pod, run:  cd /workspace && runpodctl receive <code printed below>'
    }
    try {
        # runpodctl zips the folder into models.zip in the current directory, so
        # run it from the staging folder: a stale models.zip elsewhere then cannot
        # make it fail, and nothing is left behind if it is interrupted
        if (-not $DryRun) { Push-Location $stage }
        # sends a folder named "models", so it arrives as /workspace/models
        Invoke-Tool runpodctl @('send', $(if ($DryRun) { $folder } else { 'models' }))
        if ($DryRun) { Write-Host 'Dry run: nothing was staged or sent.' }
        else { Write-Host 'Sent. The worker only reads models at startup: reload it (see the steps).' }
    }
    finally {
        if (-not $DryRun) { Pop-Location }
        if (Test-Path $stage) { Remove-Item -Path $stage -Recurse -Force }
    }
}

switch ($Action) {
    'build-push' { Publish-WorkerImage }
    'check-health' { Test-WorkerHealth }
    'upload-models' { Send-Models }
}
