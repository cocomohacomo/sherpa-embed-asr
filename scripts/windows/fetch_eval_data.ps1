<#
.SYNOPSIS
  Fetch online JA CER corpora into .eval_cache (gitignored). Not vendored.

.DESCRIPTION
  Windows counterpart of scripts/fetch_eval_data.sh (Phase 2).
  P0: jsut_basic5000, common_voice_ja. P1 TEDx is manual.

.EXAMPLE
  cd D:\DX\sherpa-embed-asr
  .\scripts\windows\fetch_eval_data.ps1 -Limit 50 -Corpus jsut_basic5000
#>
param(
    [int]$Limit = 50,
    [string]$Corpus = "jsut_basic5000",
    [string]$Root = ""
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
    throw "Cannot locate sherpa-embed-asr repo root"
}

$Root = Resolve-RepoRoot -Hint $Root
Set-Location $Root
$Cache = Join-Path $Root ".eval_cache"
New-Item -ItemType Directory -Force -Path $Cache | Out-Null

$env:PYTHONPATH = "$(Join-Path $Root 'python');$env:PYTHONPATH"

python -c "import datasets" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing datasets (CER fetch deps; audio is decoded by the native library)..."
    python -m pip install -q "datasets>=2.14" huggingface_hub
}

Write-Host "Fetching corpus=$Corpus limit=$Limit → $Cache"
python -m sherpa_embed_asr.cer_eval `
    --root $Root `
    --cache-dir $Cache `
    --corpus $Corpus `
    --limit $Limit `
    --fetch-only
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done. Cache: $Cache\$Corpus"
Get-ChildItem (Join-Path $Cache $Corpus) | Select-Object -First 20
