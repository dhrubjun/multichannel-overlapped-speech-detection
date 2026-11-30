$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
$results = Join-Path $root "outputs\training\m3_pyannote_128"
$logs = Join-Path $results "logs"

if (-not (Test-Path $python)) {
    throw "Python environment not found: $python"
}

New-Item -ItemType Directory -Force -Path $logs | Out-Null

$seeds = @(43, 44)

foreach ($seed in $seeds) {

    $output = Join-Path $results "full_seed$seed"
    $log = Join-Path $logs "seed${seed}_training.log"

    Write-Host ""
    Write-Host "========================================="
    Write-Host "M3 PYANNOTE TRAINING - SEED $seed"
    Write-Host "========================================="

    # Never overwrite an existing experiment.
    if (Test-Path $output) {
        Write-Host "[SKIP] Seed $seed output already exists."
        Write-Host "Inspect the existing run before retrying."
        continue
    }

    # Run Python and capture stdout/stderr in a log.
    # cmd.exe avoids PowerShell 5.1 treating Python
    # stderr warnings as terminating errors.
    $command = "`"$python`" -m scripts.train_m3_pyannote --seed $seed --epochs 20 --batch-size 8 --patience 5 --cpu-threads 4 > `"$log`" 2>&1"

    & cmd.exe /d /s /c $command

    $exitCode = $LASTEXITCODE

    if ($exitCode -ne 0) {
        Write-Host "[FAIL] Seed $seed (exit code $exitCode)" -ForegroundColor Red
        Write-Host "Check log: $log"
        exit 1
    }

    $summary = Join-Path $output "summary.json"
    $checkpoint = Join-Path $output "best_model.pt"

    if (-not (Test-Path $summary) -or
        -not (Test-Path $checkpoint)) {

        Write-Host "[FAIL] Missing results for seed $seed" -ForegroundColor Red
        exit 1
    }

    Write-Host "[PASS] Seed $seed completed." -ForegroundColor Green
    Write-Host "Results: $output"
    Write-Host "Log: $log"
}

Write-Host ""
Write-Host "M3 SEEDS 43 AND 44 - BATCH FINISHED"
