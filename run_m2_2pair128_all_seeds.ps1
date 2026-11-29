$ErrorActionPreference = "Stop"

$project = "C:\Master 1st Sem\Deep Learning\Project\multichannel-overlapped-speech-detection"
Set-Location $project

$python = Join-Path $project ".venv\Scripts\python.exe"

$base = Join-Path $project "outputs\training\m2_2pair128"
$logDir = Join-Path $base "logs"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$seeds = @(42, 43, 44)

Write-Host "==============================================="
Write-Host "M2: TWO PAIRS x 128 FFT BINS"
Write-Host "THREE-SEED CPU TRAINING"
Write-Host "Seeds: 42, 43, 44"
Write-Host "Maximum epochs: 20"
Write-Host "Early stopping patience: 5"
Write-Host "==============================================="

foreach ($seed in $seeds) {

    $output = Join-Path $base "full_seed$seed"
    $log = Join-Path $logDir "seed${seed}_training.log"

    if (Test-Path $output) {
        throw "Output directory already exists: $output"
    }

    if (Test-Path $log) {
        throw "Log already exists: $log"
    }

    Write-Host ""
    Write-Host "==============================================="
    Write-Host "STARTING SEED $seed"
    Write-Host "Start time: $(Get-Date)"
    Write-Host "==============================================="

    $start = Get-Date

    & $python -u -m scripts.train_m2_2pair128 `
        --seed $seed `
        --epochs 20 `
        --batch-size 8 `
        --patience 5 `
        --cpu-threads 4 `
        --output-dir $output 2>&1 |
        Tee-Object -FilePath $log

    if ($LASTEXITCODE -ne 0) {
        throw "Training failed for seed $seed"
    }

    if (-not (Test-Path (Join-Path $output "summary.json"))) {
        throw "Seed $seed ended without summary.json"
    }

    $duration = (Get-Date) - $start

    Write-Host ""
    Write-Host "SEED $seed COMPLETED"
    Write-Host "Duration: $duration"
    Write-Host "Results: $output"
}

Write-Host ""
Write-Host "==============================================="
Write-Host "ALL THREE SEEDS COMPLETED"
Write-Host "==============================================="
