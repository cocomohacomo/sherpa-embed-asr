# Windows launcher for the 配布セット benchmark CLI (single WAV compare).
# For the full target-PC harness (models + CER + suite), prefer:
#   .\scripts\windows\compare_vs_suite.ps1
param(
    [Parameter(Mandatory = $true)]
    [string]$Wav,
    [string]$Root = "",
    [string]$Provider = "cpu",  # OpenVINO opt-in: "openvino:configs/openvino-cpu.config"
    [switch]$CompareSuite,
    [string]$SuiteRoot = $env:WHISPER_DIARIZATION_SUITE_ROOT,
    [string]$SuiteAsrDevice = "GPU",
    [string]$SuitePreset = "windows_uhd",
    [string]$OutDir = "benchmark_out",
    [string]$Ref = ""
)

$ErrorActionPreference = "Stop"
if (-not $Root) {
    $Root = Split-Path -Parent $PSScriptRoot
}
Set-Location $Root

$pyArgs = @(
    "$PSScriptRoot\run_benchmark.py",
    "--wav", $Wav,
    "--root", $Root,
    "--provider", $Provider,
    "--out-dir", $OutDir,
    "--suite-asr-device", $SuiteAsrDevice,
    "--suite-preset", $SuitePreset
)
if ($CompareSuite) {
    $pyArgs += "--compare-suite"
    if ($SuiteRoot) {
        $pyArgs += @("--suite-root", $SuiteRoot)
    }
}
if ($Ref) {
    $pyArgs += @("--ref", $Ref)
}

Write-Host "sherpa-embed-asr benchmark (root=$Root)"
python @pyArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$report = Join-Path $OutDir "report.html"
if (Test-Path $report) {
    Write-Host "Open report: $report"
}
