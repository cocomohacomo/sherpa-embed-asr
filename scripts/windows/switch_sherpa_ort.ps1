#Requires -Version 5.1
<#
.SYNOPSIS
  Switch site-packages sherpa_onnx between CPU ORT (default) and OpenVINO ORT.

.DESCRIPTION
  Thin wrapper around switch_sherpa_ort.py so non-ASCII profile paths are not
  corrupted by powershell.exe code-page capture of `python -c` output.

  CPU mode restores pip ORT + original pyd and removes OV provider DLLs.
  OpenVINO mode copies NuGet ORT + OV runtime + OV-linked pyd.
  Requires SHERPA_ONNX_OPENVINO=1 at process start; do NOT preload pip openvino.

.PARAMETER Mode
  Cpu | OpenVino
#>
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("Cpu", "OpenVino")]
    [string]$Mode
)

$ErrorActionPreference = "Stop"
$Root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$Py = $env:ASR_PYTHON
if (-not $Py) {
    foreach ($cand in @(
            "C:\py311\python.exe",
            (Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)
        )) {
        if ($cand -and (Test-Path -LiteralPath $cand)) { $Py = $cand; break }
    }
}
if (-not $Py) { throw "python not found (set ASR_PYTHON or install C:\py311\python.exe)" }

$Script = Join-Path $PSScriptRoot "switch_sherpa_ort.py"
Write-Host "Using Python: $Py"
& $Py $Script $Mode --root $Root
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
