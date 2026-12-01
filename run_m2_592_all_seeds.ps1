$ErrorActionPreference = "Stop"

$seeds = @(42, 43, 44)
$project = "C:\Master 1st Sem\Deep Learning\Project\multichannel-overlapped-speech-detection"

Set-Location $project

# Use the Python interpreter from the existing virtual environment.
$python = Join-Path $project ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Python virtual environment not found: $python"
}

$logDir = Join-Path $project "outputs\training\m2_compact_592\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$startAll = Get-Date

Write-Host "==============================================="
Write-Host "M2-592: THREE-SEED CPU TRAINING"
Write-Host "Seeds: 42, 43, 44"
Write-Host "Maximum epochs: 20"
Write-Host "Early stopping patience: 5"
Write-Host "==============================================="

foreach ($seed in $seeds) {

    $output = Join-Path $project "outputs\training\m2_compact_592\full_seed$seed"
    $log = Join-Path $logDir "seed${seed}_training.log"

    # Protect existing results against accidental overwriting.
    if (Test-Path $output) {
        throw "Output directory already exists: $output. Check existing results before rerunning."
    }

    Write-Host ""
    Write-Host "==============================================="
    Write-Host "STARTING SEED $seed"
    Write-Host "Start time: $(Get-Date)"
    Write-Host "==============================================="

    $startSeed = Get-Date

    & $python -u -m scripts.train_m2_compact_592 `
        --seed $seed `
        --epochs 20 `
        --batch-size 8 `
        --patience 5 `
        --cpu-threads 4 `
        --output-dir $output 2>&1 | Tee-Object -FilePath $log

    if ($LASTEXITCODE -ne 0) {
        throw "Training failed for seed $seed. Check log: $log"
    }

    $duration = (Get-Date) - $startSeed

    Write-Host ""
    Write-Host "SEED $seed COMPLETED"
    Write-Host "Duration: $($duration.ToString())"
    Write-Host "Results: $output"
}

$totalDuration = (Get-Date) - $startAll

Write-Host ""
Write-Host "==============================================="
Write-Host "ALL THREE SEEDS COMPLETED"
Write-Host "Total duration: $($totalDuration.ToString())"
Write-Host "==============================================="
