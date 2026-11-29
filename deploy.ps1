docker compose --profile pipeline run --build --rm pipeline
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$promotionPath = Join-Path (Get-Location) "outputs\deployment\promotion.json"
if (-not (Test-Path -LiteralPath $promotionPath -PathType Leaf)) {
    throw "Pipeline did not produce a promotion decision: $promotionPath"
}

$promotion = Get-Content -LiteralPath $promotionPath -Raw -ErrorAction Stop |
    ConvertFrom-Json -ErrorAction Stop
if (
    $promotion.status -ne "promoted" -and
    $promotion.deployment_metadata_updated -ne $true
) {
    Write-Output "Promotion gate rejected the candidate; the running API is unchanged."
    exit 0
}

docker compose up --build --force-recreate -d api
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Output "API deployment refreshed. Check http://localhost:8000/health."
