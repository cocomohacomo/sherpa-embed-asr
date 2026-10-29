# Windows launcher for the 配布セット benchmark app.
param(
    [Parameter(Mandatory = $true)]
    [string]$Wav,
    [string]$Root = "",
    [string]$Provider = "openvino:configs/openvino-cpu.config",
    [switch]$CompareSuite,
    [string]$SuiteRoot = $env:WHISPER_DIARIZATION_SUITE_ROOT,
    [string]$OutDir = "benchmark_out"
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
    "--out-dir", $OutDir
)
if ($CompareSuite) {
    $pyArgs += "--compare-suite"
    if ($SuiteRoot) {
        $pyArgs += @("--suite-root", $SuiteRoot)
    }
}

Write-Host "asr-sherpa-lfm benchmark (root=$Root)"
python @pyArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$report = Join-Path $OutDir "report.html"
if (Test-Path $report) {
    Write-Host "Open report: $report"
}
