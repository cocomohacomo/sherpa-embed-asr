#Requires -Version 5.1
<#
.SYNOPSIS
  Switch site-packages sherpa_onnx between CPU ORT (default) and OpenVINO ORT.

.DESCRIPTION
  CPU mode restores pip ORT 1.28 + original pyd and removes OV provider DLLs
  from the load path (avoids entry-point dialogs with pip OpenVINO 2026.x).

  OpenVINO mode copies NuGet ORT 1.24.1 + OV runtime + OV-linked pyd into
  sherpa_onnx/lib. Requires SHERPA_ONNX_OPENVINO=1 at process start and
  must NOT preload pip openvino first.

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
$Lib = Join-Path (python -c "import pathlib,sherpa_onnx; print(pathlib.Path(sherpa_onnx.__file__).resolve().parent / 'lib')") ""
$Lib = $Lib.TrimEnd('\', '/')
if (-not (Test-Path $Lib)) { throw "sherpa_onnx lib not found: $Lib" }

$CpuBackup = Join-Path $Lib "_cpu_backup"
$PydBackup = Get-ChildItem (Join-Path $Lib "_pyd_backup_*") -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
$OvArchive = Join-Path $Lib "_ov_injection_20261030"
$NugetLib = Join-Path $Root "third_party\onnxruntime-openvino-win-x64\lib"
$PydOv = Join-Path $Root "third_party\sherpa_openvino\pyd_ov\_sherpa_onnx.cp311-win_amd64.pyd"

function Remove-OvDlls([string]$Dir) {
    $names = @(
        "onnxruntime_providers_openvino.dll",
        "onnxruntime_providers_shared.dll",
        "openvino.dll", "openvino_c.dll",
        "openvino_auto_batch_plugin.dll", "openvino_auto_plugin.dll",
        "openvino_hetero_plugin.dll",
        "openvino_intel_cpu_plugin.dll", "openvino_intel_gpu_plugin.dll",
        "openvino_intel_npu_plugin.dll",
        "openvino_ir_frontend.dll", "openvino_jax_frontend.dll",
        "openvino_onnx_frontend.dll", "openvino_paddle_frontend.dll",
        "openvino_pytorch_frontend.dll", "openvino_tensorflow_frontend.dll",
        "openvino_tensorflow_lite_frontend.dll",
        "tbb12.dll", "tbbbind_2_5.dll", "tbbmalloc.dll", "tbbmalloc_proxy.dll"
    )
    foreach ($n in $names) {
        $p = Join-Path $Dir $n
        if (Test-Path $p) { Remove-Item $p -Force }
    }
}

if ($Mode -eq "Cpu") {
    if (-not (Test-Path (Join-Path $CpuBackup "onnxruntime.dll"))) {
        throw "Missing CPU backup: $CpuBackup\onnxruntime.dll"
    }
    Copy-Item (Join-Path $CpuBackup "onnxruntime.dll") (Join-Path $Lib "onnxruntime.dll") -Force
    foreach ($name in @("sherpa-onnx-c-api.dll", "sherpa-onnx-cxx-api.dll")) {
        $src = Join-Path $CpuBackup $name
        if (Test-Path $src) {
            Copy-Item $src (Join-Path $Lib $name) -Force
        }
    }
    if ($null -eq $PydBackup) { throw "Missing _pyd_backup_* under $Lib" }
    Copy-Item (Join-Path $PydBackup.FullName "_sherpa_onnx.cp311-win_amd64.pyd") `
        (Join-Path $Lib "_sherpa_onnx.cp311-win_amd64.pyd") -Force
    Remove-OvDlls $Lib
    $pkg = Split-Path $Lib -Parent
    Remove-OvDlls $pkg
    $ort = Join-Path $pkg "onnxruntime.dll"
    if (Test-Path $ort) { Remove-Item $ort -Force }
    Write-Host "OK: CPU ORT restored under $Lib"
    Write-Host "Leave SHERPA_ONNX_OPENVINO unset for benchmark launchers."
    exit 0
}

# OpenVino
if (-not (Test-Path (Join-Path $NugetLib "onnxruntime.dll"))) {
    throw "Missing NuGet ORT: $NugetLib"
}
if (-not (Test-Path $PydOv)) {
    if (Test-Path (Join-Path $OvArchive "_sherpa_onnx.cp311-win_amd64.pyd")) {
        $PydOv = Join-Path $OvArchive "_sherpa_onnx.cp311-win_amd64.pyd"
    } else {
        throw "Missing OV-linked pyd ($PydOv)"
    }
}
$need = @(
    "onnxruntime.dll",
    "onnxruntime_providers_openvino.dll",
    "onnxruntime_providers_shared.dll",
    "openvino.dll", "openvino_c.dll",
    "openvino_intel_cpu_plugin.dll", "openvino_intel_gpu_plugin.dll",
    "openvino_intel_npu_plugin.dll",
    "openvino_auto_plugin.dll", "openvino_hetero_plugin.dll",
    "openvino_ir_frontend.dll", "openvino_onnx_frontend.dll",
    "tbb12.dll", "tbbmalloc.dll", "tbbbind_2_5.dll"
)
foreach ($n in $need) {
    $src = Join-Path $NugetLib $n
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $Lib $n) -Force
    }
}
Copy-Item $PydOv (Join-Path $Lib "_sherpa_onnx.cp311-win_amd64.pyd") -Force
Write-Host "OK: OpenVINO ORT injected under $Lib"
Write-Host "Set SHERPA_ONNX_OPENVINO=1 and call third_party\sherpa_openvino\env.bat"
Write-Host "Do NOT run ensure_openvino_runtime (pip 2026.x) in the same process."
