$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
$results = Join-Path $root "outputs\training\m4_pyannote_ipd_640"
$logs = Join-Path $results "logs"

if (-not (Test-Path $python)) {
    throw "Python environment not found: $python"
}

New-Item -ItemType Directory -Force -Path $logs | Out-Null

foreach ($seed in @(43, 44)) {

    $output = Join-Path $results "full_seed$seed"
    $log = Join-Path $logs "seed${seed}_training.log"

    Write-Host ""
    Write-Host "====================================="
    Write-Host "M4 TRAINING - SEED $seed"
    Write-Host "====================================="

    if (Test-Path $output) {
        Write-Host "[SKIP] Output directory already exists: $output"
        continue
    }

    $command = "`"$python`" -m scripts.train_m4_pyannote_ipd --seed $seed --epochs 20 --batch-size 8 --patience 5 --cpu-threads 4 > `"$log`" 2>&1"

    & cmd.exe /d /s /c $command

    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAIL] Seed $seed. Check: $log" -ForegroundColor Red
        exit 1
    }

    $summary = Join-Path $output "summary.json"
    $checkpoint = Join-Path $output "best_model.pt"

    if (-not (Test-Path $summary) -or
        -not (Test-Path $checkpoint)) {
        Write-Host "[FAIL] Missing output for seed $seed" -ForegroundColor Red
        exit 1
    }

    Write-Host "[PASS] Seed $seed completed." -ForegroundColor Green
}

Write-Host ""
Write-Host "M4 SEEDS 43 AND 44 COMPLETED"
