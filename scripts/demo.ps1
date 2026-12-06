param(
    [Parameter(Position = 0)]
    [ValidateSet("Help", "Start", "Stop", "Status", "Traffic", "Drift", "Dashboard", "InferenceUI", "Mlflow", "Retrain")]
    [string]$Action = "Help",

    [ValidateRange(1, 10000)]
    [int]$Count = 25
)

$ErrorActionPreference = "Stop"
$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ApiUrl = "http://127.0.0.1:8000"
$TrafficScript = Join-Path $PSScriptRoot "demo_traffic.py"

$Python = Join-Path $RootDir "venv\python.exe"
if (-not (Test-Path $Python)) {
    $Python = Join-Path $RootDir "venv\Scripts\python.exe"
}
if (-not (Test-Path $Python)) {
    throw "Python environment not found. Expected venv\python.exe or venv\Scripts\python.exe."
}

function Invoke-Compose {
    param([Parameter(Mandatory = $true)][string[]]$ComposeArgs)

    Push-Location $RootDir
    try {
        & docker compose @ComposeArgs
        if ($LASTEXITCODE -ne 0) {
            throw "docker compose $($ComposeArgs -join ' ') failed with exit code $LASTEXITCODE."
        }
    }
    finally {
        Pop-Location
    }
}

function Wait-ForLocalApi {
    $deadline = (Get-Date).AddSeconds(120)
    $lastError = "API has not responded yet."
    do {
        try {
            $health = Invoke-RestMethod -Uri "$ApiUrl/health" -TimeoutSec 3
            if ($health.status -eq "ok") {
                return
            }
            $lastError = "API health status is '$($health.status)'."
        }
        catch {
            $lastError = $_.Exception.Message
        }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)

    throw "Local API did not become ready: $lastError"
}

function Invoke-TrafficGenerator {
    param([Parameter(Mandatory = $true)][string[]]$GeneratorArgs)

    & $Python $TrafficScript @GeneratorArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Demo traffic generator failed with exit code $LASTEXITCODE."
    }
}

function Show-DriftStatus {
    $status = Invoke-RestMethod -Uri "$ApiUrl/drift" -TimeoutSec 10
    if (-not $status.enabled) {
        Write-Output "Drift monitoring is disabled for the deployed model."
        return
    }

    if ($null -eq $status.psi) {
        $psiText = "not evaluated yet"
    }
    else {
        $psiText = "{0:N3} (threshold {1:N2})" -f $status.psi, $status.psi_threshold
    }
    Write-Output ("Drift: {0}; PSI: {1}; samples in window: {2}/{3}" -f `
        $(if ($status.drift_detected) { "ACTIVE" } else { "not active" }), `
        $psiText, $status.sample_count, $status.window_size)
}

function Start-LocalMonitoring {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw "Docker CLI was not found. Install/start Docker Desktop, then retry."
    }
    Invoke-Compose -ComposeArgs @("up", "--build", "-d", "api", "prometheus", "grafana")
    Wait-ForLocalApi
    Write-Output "Local API, Prometheus, and Grafana are ready."
    Write-Output "API:        $ApiUrl"
    Write-Output "Grafana:    http://127.0.0.1:3000"
    Write-Output "Prometheus: http://127.0.0.1:9090"
}

switch ($Action) {
    "Help" {
        @"
Local FedHealth demo helper

  .\scripts\demo.ps1 Start
  .\scripts\demo.ps1 Status
  .\scripts\demo.ps1 Traffic -Count 25
  .\scripts\demo.ps1 Drift
  .\scripts\demo.ps1 Dashboard
  .\scripts\demo.ps1 InferenceUI
  .\scripts\demo.ps1 Mlflow
  .\scripts\demo.ps1 Retrain
  .\scripts\demo.ps1 Stop

Drift restarts only the local Compose API to clear its in-memory score window,
then sends a balanced set of held-out test beats to the local API. Traffic
generation never targets Cloud Run. Dashboard, InferenceUI, and Mlflow run in
the current terminal; press Ctrl+C to stop them.
"@
    }
    "Start" {
        Start-LocalMonitoring
    }
    "Stop" {
        Invoke-Compose -ComposeArgs @("stop", "api", "prometheus", "grafana")
        Write-Output "Local API and monitoring services stopped; Prometheus/Grafana data volumes were kept."
    }
    "Status" {
        Invoke-Compose -ComposeArgs @("ps", "api", "prometheus", "grafana")
        try {
            $health = Invoke-RestMethod -Uri "$ApiUrl/health" -TimeoutSec 5
            if ($health.status -ne "ok") {
                Write-Output "API health: $($health.status)"
            }
            else {
                Write-Output "API health: ok"
                Show-DriftStatus
            }
        }
        catch {
            Write-Output "Local API is unavailable: $($_.Exception.Message)"
        }
    }
    "Traffic" {
        Wait-ForLocalApi
        Invoke-TrafficGenerator -GeneratorArgs @(
            "--mode", "traffic",
            "--count", "$Count",
            "--api-url", $ApiUrl
        )
    }
    "Drift" {
        Start-LocalMonitoring
        Write-Output "Restarting the local API to clear its in-memory drift window."
        Invoke-Compose -ComposeArgs @("restart", "api")
        Wait-ForLocalApi
        Invoke-TrafficGenerator -GeneratorArgs @(
            "--mode", "drift",
            "--api-url", $ApiUrl
        )
        Show-DriftStatus
        Write-Output "Grafana: http://127.0.0.1:3000 (select the last hour; allow up to 2 minutes for the Prometheus alert)."
    }
    "Dashboard" {
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            throw "npm was not found. Install Node.js, then retry."
        }
        $previousPort = $env:DASHBOARD_PORT
        $env:DASHBOARD_PORT = "3001"
        Push-Location (Join-Path $RootDir "dashboard")
        try {
            Write-Output "Dashboard: http://127.0.0.1:3001 (Ctrl+C to stop)"
            & npm start
            if ($LASTEXITCODE -ne 0) {
                throw "Dashboard exited with code $LASTEXITCODE."
            }
        }
        finally {
            Pop-Location
            $env:DASHBOARD_PORT = $previousPort
        }
    }
    "InferenceUI" {
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            throw "npm was not found. Install Node.js, then retry."
        }
        Wait-ForLocalApi
        $previousApiUrl = $env:INFERENCE_API_BASE_URL
        $env:INFERENCE_API_BASE_URL = $ApiUrl
        Push-Location (Join-Path $RootDir "inference-ui")
        try {
            Write-Output "Local inference UI: http://127.0.0.1:3100 (Ctrl+C to stop)"
            & npm start
            if ($LASTEXITCODE -ne 0) {
                throw "Inference UI exited with code $LASTEXITCODE."
            }
        }
        finally {
            Pop-Location
            $env:INFERENCE_API_BASE_URL = $previousApiUrl
        }
    }
    "Mlflow" {
        Write-Output "MLflow: http://127.0.0.1:5000 (Ctrl+C to stop)"
        & $Python -m mlflow ui --backend-store-uri "sqlite:///mlflow.db" --host 127.0.0.1 --port 5000
        if ($LASTEXITCODE -ne 0) {
            throw "MLflow UI exited with code $LASTEXITCODE."
        }
    }
    "Retrain" {
        Wait-ForLocalApi
        $drift = Invoke-RestMethod -Uri "$ApiUrl/drift" -TimeoutSec 10
        if (-not $drift.enabled -or -not $drift.drift_detected) {
            throw "Retraining requires enabled, currently detected drift. Check .\scripts\demo.ps1 Status."
        }
        Write-Output "This runs federated retraining and the MLflow promotion gate; it may take a long time."
        $confirmation = Read-Host "Type RETRAIN to continue"
        if ($confirmation -cne "RETRAIN") {
            Write-Output "Retraining cancelled."
            break
        }
        & $Python (Join-Path $RootDir "retrain_on_drift.py")
        if ($LASTEXITCODE -ne 0) {
            throw "Drift retraining command failed with exit code $LASTEXITCODE."
        }
    }
}
