<#
.SYNOPSIS
  Download a GGUF model of your choice + llama.cpp binary for Phase 4 LLM polish.

.DESCRIPTION
  Fetches -Repo / -File (a llama.cpp GGUF; no model is preselected) into
  models\polish\polish.gguf (gitignored) and ggml-org/llama.cpp Windows CPU zip (≥b11938) into
  tools\llama.cpp\. Override with -Repo / -File / -LlamaTag or env vars.

.EXAMPLE
  cd D:\DX\sherpa-embed-asr
  .\scripts\windows\fetch_polish_model.ps1
#>
param(
    [string]$Root = "",
    [string]$Repo = $env:ASR_POLISH_GGUF_REPO,
    [string]$File = $env:ASR_POLISH_GGUF_FILE,
    [string]$LlamaTag = "b11998",
    [string]$LlamaZip = "",
    [switch]$SkipLlama,
    [switch]$Force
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

function Get-CurlFile {
    param([string]$Url, [string]$OutFile)
    Write-Host "Fetching $Url → $OutFile"
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & curl.exe -L --fail --retry 3 --retry-delay 2 -o $OutFile $Url
        if ($LASTEXITCODE -ne 0) { throw "curl failed ($LASTEXITCODE)" }
    } else {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile
    }
}

$Root = Resolve-RepoRoot -Hint $Root
$OutDir = Join-Path $Root "models\polish"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
if (-not $env:ASR_POLISH_GGUF_URL -and (-not $Repo -or -not $File)) {
    throw "Specify -Repo and -File (or ASR_POLISH_GGUF_URL); no model is preselected."
}
$OutFile = Join-Path $OutDir "polish.gguf"

if ((Test-Path $OutFile) -and -not $Force -and ((Get-Item $OutFile).Length -gt 0)) {
    Write-Host "Present: $OutFile ($((Get-Item $OutFile).Length) bytes)"
} else {
    $Url = if ($env:ASR_POLISH_GGUF_URL) {
        $env:ASR_POLISH_GGUF_URL
    } else {
        "https://huggingface.co/$Repo/resolve/main/$File"
    }
    Get-CurlFile -Url $Url -OutFile $OutFile
    if (-not (Test-Path $OutFile) -or ((Get-Item $OutFile).Length -le 0)) {
        throw "Download produced empty file: $OutFile"
    }
    Write-Host "OK: $OutFile ($((Get-Item $OutFile).Length) bytes)"
}

if ($SkipLlama) {
    Write-Host "Skip llama.cpp binary (-SkipLlama)"
    exit 0
}

$ToolsDir = Join-Path $Root "tools\llama.cpp"
New-Item -ItemType Directory -Force -Path $ToolsDir | Out-Null
$ServerExe = Join-Path $ToolsDir "llama-server.exe"
if ((Test-Path $ServerExe) -and -not $Force) {
    Write-Host "Present: $ServerExe"
    exit 0
}

if (-not $LlamaZip) {
    $LlamaZip = if ($env:ASR_LLAMA_ZIP) {
        $env:ASR_LLAMA_ZIP
    } else {
        "llama-$LlamaTag-bin-win-cpu-x64.zip"
    }
}
$Tag = if ($env:ASR_LLAMA_TAG) { $env:ASR_LLAMA_TAG } else { $LlamaTag }
$ZipUrl = if ($env:ASR_LLAMA_URL) {
    $env:ASR_LLAMA_URL
} else {
    "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/$LlamaZip"
}
$ZipPath = Join-Path $ToolsDir $LlamaZip
Get-CurlFile -Url $ZipUrl -OutFile $ZipPath
Expand-Archive -Path $ZipPath -DestinationPath $ToolsDir -Force
Remove-Item -Force $ZipPath -ErrorAction SilentlyContinue
if (-not (Test-Path $ServerExe)) {
    throw "llama-server.exe missing after extract under $ToolsDir"
}
Write-Host "OK: $ServerExe (tag $Tag)"
