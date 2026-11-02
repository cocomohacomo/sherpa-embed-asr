<#
.SYNOPSIS
  Same-machine sherpa-embed-asr vs whisper-diarization-suite compare harness.

.DESCRIPTION
  Ready-to-run on the target PC (D:\DX\sherpa-embed-asr). Collects host_info,
  runs Zipformer (CPU default; OpenVINO opt-in), optionally runs suite `wds transcribe`
  on the SAME WAV, and optionally runs Phase-2 CER (JSUT / CV-JA).

  Does NOT invent numbers — results are written under -OutDir for this host only.

.PARAMETER Wav
  Shared 16 kHz mono WAV (or any format soundfile/wave can read via harness).

.PARAMETER SuiteRoot
  Local whisper-diarization-suite checkout. Defaults to
  $env:WHISPER_DIARIZATION_SUITE_ROOT. Typical nearby path:
  D:\DX\whisper-diarization-suite

.PARAMETER Provider
  sherpa-embed-asr provider string. Default is cpu. For OV set
  SHERPA_ONNX_OPENVINO=1 and use openvino:configs\openvino-cpu.config
  (or openvino-gpu.config) after switch_sherpa_ort -Mode OpenVino.

.PARAMETER SuiteAsrDevice
  Suite --asr-device (UHD baseline: GPU).

.PARAMETER CerEval
  Also fetch (if needed) and run asr CER gate on -Corpus / -CerLimit.

.PARAMETER Config
  ASR harness JSON relative to repo root (default configs\asr_default.json).

.PARAMETER LowMem
  Use configs\asr_low_mem.json (1 ASR thread, polish off) for ~3.8 GB hosts.

.EXAMPLE
  $env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-diarization-suite'
  cd D:\DX\sherpa-embed-asr
  .\scripts\windows\compare_vs_suite.ps1 `
    -Wav .\testdata\fixtures\sample_16k.wav `
    -Provider 'openvino:configs\openvino-gpu.config' `
    -SuiteAsrDevice GPU `
    -CerEval -CerLimit 20

.EXAMPLE
  .\scripts\windows\compare_vs_suite.ps1 -LowMem -SkipSuite -CerEval
#>
param(
    [Parameter(Mandatory = $false)]
    [string]$Wav = ".\testdata\fixtures\sample_16k.wav",

    [string]$Root = "",

    [string]$SuiteRoot = $env:WHISPER_DIARIZATION_SUITE_ROOT,

    [string]$Provider = "cpu",

    [string]$Config = "configs\asr_default.json",

    [switch]$LowMem,

    [string]$SuiteAsrDevice = "GPU",

    [string]$SuiteBackend = "openvino",

    [string]$SuitePreset = "windows_uhd",

    [double]$SuiteWindowSeconds = 0,

    [string]$SuiteDiarizer = "community1",

    [string]$SuiteOpenvinoModelDir = $env:WDS_OPENVINO_MODEL_DIR,

    [switch]$SuiteNoOverlap,

    [string]$Ref = "",

    [string]$OutDir = "benchmark_out\target_pc_compare",

    [switch]$SkipSuite,

    [switch]$SkipFetchModels,

    [switch]$CerEval,

    [string]$Corpus = "jsut_basic5000",

    [int]$CerLimit = 20,

    [switch]$FetchEvalOnly,

    [switch]$FailOnGate
)

$ErrorActionPreference = "Stop"

function Resolve-RepoRoot {
    param([string]$Hint)
    if ($Hint -and (Test-Path (Join-Path $Hint "CMakeLists.txt"))) {
        return (Resolve-Path $Hint).Path
    }
    $candidate = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    if (Test-Path (Join-Path $candidate "CMakeLists.txt")) {
        return $candidate
    }
    $candidate2 = Split-Path -Parent $PSScriptRoot
    if (Test-Path (Join-Path $candidate2 "CMakeLists.txt")) {
        return $candidate2
    }
    throw "Cannot locate sherpa-embed-asr repo root from $PSScriptRoot"
}

$Root = Resolve-RepoRoot -Hint $Root
Set-Location $Root
if ($LowMem) {
    $Config = "configs\asr_low_mem.json"
    if ($OutDir -eq "benchmark_out\target_pc_compare") {
        $OutDir = "benchmark_out\target_pc_compare_low_mem"
    }
}
Write-Host "=== sherpa-embed-asr same-machine compare ==="
Write-Host "Root      : $Root"
Write-Host "Provider  : $Provider"
Write-Host "Config    : $Config"
Write-Host "SuiteRoot : $(if ($SuiteRoot) { $SuiteRoot } else { '(unset)' })"
Write-Host "OutDir    : $OutDir"

# --- Preconditions ---
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python not found on PATH. Install Python 3.10+ and retry."
}

$wavPath = $Wav
if (-not [System.IO.Path]::IsPathRooted($wavPath)) {
    $wavPath = Join-Path $Root $Wav
}
if (-not (Test-Path $wavPath)) {
    throw "WAV not found: $wavPath"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDirFull = (Resolve-Path $OutDir).Path

# --- Models ---
if (-not $SkipFetchModels) {
    $vad = Join-Path $Root "models\silero_vad.int8.onnx"
    $asrDir = Join-Path $Root "models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    if (-not (Test-Path $vad) -or -not (Test-Path $asrDir)) {
        Write-Host "Fetching ASR models..."
        & (Join-Path $Root "scripts\windows\fetch_models.ps1")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host "Models present under .\models"
    }
}

# --- Python package ---
Write-Host "Ensuring editable install (asr harness + cer extras)..."
python -m pip install -q -e (Join-Path $Root "python")
python -m pip install -q -e ("{0}[cer]" -f (Join-Path $Root "python"))

# Optional: suite editable if root points at a checkout
if ($SuiteRoot -and -not $SkipSuite) {
    if (-not (Test-Path $SuiteRoot)) {
        Write-Warning "SuiteRoot does not exist: $SuiteRoot (suite row will be unavailable)"
    } else {
        $env:WHISPER_DIARIZATION_SUITE_ROOT = (Resolve-Path $SuiteRoot).Path
        $SuiteRoot = $env:WHISPER_DIARIZATION_SUITE_ROOT
        $suitePy = Join-Path $SuiteRoot "pyproject.toml"
        if (Test-Path $suitePy) {
            Write-Host "Ensuring suite editable install at $SuiteRoot ..."
            python -m pip install -q -e $SuiteRoot
        }
    }
}

# --- Host snapshot ---
$hostOut = Join-Path $OutDirFull "host_info.json"
$hostArgs = @(
    "-m", "sherpa_embed_asr.host_info",
    "--asr-root", $Root,
    "--out", $hostOut
)
if ($SuiteRoot) {
    $hostArgs += @("--suite-root", $SuiteRoot)
}
$env:PYTHONPATH = "$(Join-Path $Root 'python');$env:PYTHONPATH"
python @hostArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# --- CER fetch / eval (asr side) ---
if ($FetchEvalOnly -or $CerEval) {
    Write-Host "CER corpus fetch/eval: corpus=$Corpus limit=$CerLimit"
    & (Join-Path $Root "scripts\windows\fetch_eval_data.ps1") `
        -Limit $CerLimit -Corpus $Corpus
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    if ($FetchEvalOnly) {
        Write-Host "Fetch-only done."
        exit 0
    }
    $cerOut = Join-Path $OutDirFull ("cer_{0}.json" -f $Corpus)
    $cerArgs = @(
        "-m", "sherpa_embed_asr.cer_eval",
        "--root", $Root,
        "--corpus", $Corpus,
        "--limit", "$CerLimit",
        "--provider", $Provider,
        "--config", $Config,
        "--json-out", $cerOut
    )
    if ($FailOnGate) { $cerArgs += "--fail-on-gate" }
    python @cerArgs
    $cerCode = $LASTEXITCODE
    if ($cerCode -ne 0 -and -not $FailOnGate) {
        Write-Warning "cer_eval exited $cerCode (continuing compare)"
    } elseif ($cerCode -ne 0) {
        exit $cerCode
    }
}

# --- Same-WAV compare ---
$compareOut = Join-Path $OutDirFull "compare.json"
$pyArgs = @(
    "-m", "sherpa_embed_asr.compare_suite",
    $wavPath,
    "--root", $Root,
    "--provider", $Provider,
    "--config", $Config,
    "--suite-asr-device", $SuiteAsrDevice,
    "--suite-backend", $SuiteBackend,
    "--suite-preset", $SuitePreset,
    "--suite-diarizer", $SuiteDiarizer,
    "--out", $compareOut,
    "--host-info-out", $hostOut
)
if ($SkipSuite) {
    $pyArgs += "--skip-suite"
} elseif ($SuiteRoot) {
    $pyArgs += @("--suite-root", $SuiteRoot)
}
if ($SuiteWindowSeconds -gt 0) {
    $pyArgs += @("--suite-window-seconds", "$SuiteWindowSeconds")
}
if ($SuiteOpenvinoModelDir) {
    $pyArgs += @("--suite-openvino-model-dir", $SuiteOpenvinoModelDir)
}
if ($SuiteNoOverlap) {
    $pyArgs += "--suite-no-overlap"
}
if ($Ref) {
    $refPath = $Ref
    if (-not [System.IO.Path]::IsPathRooted($refPath)) {
        $refPath = Join-Path $Root $Ref
    }
    $pyArgs += @("--ref", $refPath)
}

Write-Host "Running compare_suite (single pass; writes JSON/CSV/HTML + host_info)..."
python @pyArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# --- Manifest ---
$manifest = [ordered]@{
    created_utc     = (Get-Date).ToUniversalTime().ToString("o")
    root            = $Root
    wav             = $wavPath
    provider        = $Provider
    config          = $Config
    low_mem         = [bool]$LowMem
    suite_root      = $SuiteRoot
    suite_asr_device = $SuiteAsrDevice
    suite_preset    = $SuitePreset
    out_dir         = $OutDirFull
    gates           = @{ rtf_max = 1.2; cer_max = 0.1; language = "ja" }
    disclaimer      = "Numbers in this folder are for THIS machine only. Cloud/VM results are not target-PC proof."
}
$manifestPath = Join-Path $OutDirFull "run_manifest.json"
$manifest | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $manifestPath

Write-Host ""
Write-Host "=== Done ==="
Write-Host "Artifacts:"
Get-ChildItem $OutDirFull | ForEach-Object { Write-Host ("  " + $_.FullName) }
Write-Host "Open HTML report if present: $(Join-Path $OutDirFull 'report.html')"
Write-Host "Paste compare.json + host_info.json + cer_*.json back into the project for analysis."
