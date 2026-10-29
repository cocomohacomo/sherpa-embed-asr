# Download Silero VAD + JA Zipformer INT8 into .\models (D:\DX\asr-sherpa-lfm)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path (Join-Path $Root "CMakeLists.txt"))) {
    $Root = Split-Path -Parent $PSScriptRoot
}
$Models = Join-Path $Root "models"
New-Item -ItemType Directory -Force -Path $Models | Out-Null
Set-Location $Models

$VadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.int8.onnx"
$AsrUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2"
$AsrDir = "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"

if (-not (Test-Path "silero_vad.int8.onnx")) {
    Write-Host "Fetching Silero VAD int8..."
    Invoke-WebRequest -Uri $VadUrl -OutFile "silero_vad.int8.onnx"
} else {
    Write-Host "silero_vad.int8.onnx present"
}

if (-not (Test-Path $AsrDir)) {
    Write-Host "Fetching JA Zipformer..."
    Invoke-WebRequest -Uri $AsrUrl -OutFile "$AsrDir.tar.bz2"
    tar -xjf "$AsrDir.tar.bz2"
    Remove-Item "$AsrDir.tar.bz2"
} else {
    Write-Host "$AsrDir present"
}

Write-Host "Models ready under $Models"
Get-ChildItem $Models
