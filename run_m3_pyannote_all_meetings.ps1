$ErrorActionPreference = "Stop"

$python = "C:\Master 1st Sem\SPAI\Project\.venv-overlap\Scripts\python.exe"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$audit = Join-Path $root "outputs\dataset_audit\official_es_is"
$amiRoot = "D:\amicorpus"
$output = "D:\DeepLearning_AMI\m3_pyannote_128"
$logs = Join-Path $root "outputs\logs\m3_pyannote"

New-Item -ItemType Directory -Force -Path $logs | Out-Null

$meetings = @()

foreach ($split in @("train", "development", "test")) {

    $file = Join-Path $audit "${split}_meetings.txt"

    if (-not (Test-Path $file)) {
        throw "Missing split file: $file"
    }

    $names = @(Get-Content $file | ForEach-Object {
        $_.Trim()
    } | Where-Object {
        $_ -ne ""
    })

    Write-Host "$split : $($names.Count) meetings"

    $meetings += $names
}

if ($meetings.Count -ne 96) {
    throw "Expected 96 meetings, found $($meetings.Count)"
}

if ((@($meetings | Select-Object -Unique)).Count -ne 96) {
    throw "Duplicate meeting IDs found"
}

$completed = 0
$skipped = 0
$failed = @()

foreach ($meeting in $meetings) {

    $featureFile = Join-Path $output "${meeting}_m3_128.npy"
    $metadataFile = Join-Path $output "${meeting}_m3_128.json"

    if ((Test-Path $featureFile) -and (Test-Path $metadataFile)) {
        Write-Host "[SKIP] $meeting : outputs already exist"
        $skipped++
        continue
    }

    if ((Test-Path $featureFile) -or (Test-Path $metadataFile)) {
        Write-Warning "[INCOMPLETE] $meeting : only one output exists"
        $failed += $meeting
        continue
    }

    Write-Host ""
    Write-Host "[RUN] $meeting" -ForegroundColor Cyan

    $log = Join-Path $logs "${meeting}.log"

    # Run Python through cmd.exe so that stderr warnings are
    # recorded in the log without becoming PowerShell errors.
    $command = "`"$python`" `"scripts\extract_m3_pyannote_meeting.py`" --meeting `"$meeting`" --cpu-threads 4 --ami-root `"$amiRoot`" --output-dir `"$output`" > `"$log`" 2>&1"

    & cmd.exe /d /s /c $command

    $exitCode = $LASTEXITCODE

    if ($exitCode -eq 0 -and
        (Test-Path $featureFile) -and
        (Test-Path $metadataFile)) {

        Write-Host "[PASS] $meeting" -ForegroundColor Green
        $completed++

    } else {

        Write-Warning "[FAIL] $meeting : inspect $log"
        $failed += $meeting
    }
}

Write-Host ""
Write-Host "M3 PYANNOTE BATCH SUMMARY"
Write-Host "===================================="
Write-Host "Completed: $completed"
Write-Host "Skipped:   $skipped"
Write-Host "Failed:    $($failed.Count)"

if ($failed.Count -gt 0) {
    Write-Host "Failed meetings: $($failed -join ', ')"
    exit 1
}

Write-Host "BATCH EXTRACTION COMPLETED"
