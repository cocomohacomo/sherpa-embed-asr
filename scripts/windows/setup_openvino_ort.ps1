<#
.SYNOPSIS
  Install OpenVINO-enabled ONNX Runtime (Python) on the target PC.

.DESCRIPTION
  Product ASR via sherpa-onnx pip wheels is CPU-only (bundled onnxruntime.dll
  has no OpenVINO EP). This script:

  1. Installs `onnxruntime-openvino` + matching `openvino` for Python tooling
     (host_info / EP probe / future non-sherpa paths).
  2. Puts OpenVINO DLLs on PATH for the current process via
     onnxruntime.tools.add_openvino_win_libs.
  3. Prints whether OpenVINOExecutionProvider is visible.

  For sherpa-onnx itself to use OpenVINO, rebuild against an OpenVINO-enabled
  ORT (see docs/WINDOWS.md "OpenVINO + sherpa-onnx"). Swapping the pip
  sherpa DLL is unsupported.

.EXAMPLE
  cd D:\DX\sherpa-embed-asr
  .\scripts\windows\setup_openvino_ort.ps1
#>
param(
    [string]$OrtOvVersion = "1.23.0",
    [string]$OpenvinoVersion = "2025.3.0",
    [switch]$SkipUninstallCpuOrt
)

$ErrorActionPreference = "Stop"

Write-Host "=== OpenVINO ORT setup (Python) ==="
Write-Host "Note: conflicts with stock `onnxruntime` — uninstalls it first unless -SkipUninstallCpuOrt."

if (-not $SkipUninstallCpuOrt) {
    python -m pip uninstall -y onnxruntime 2>$null
}

Write-Host "Installing onnxruntime-openvino==$OrtOvVersion + openvino==$OpenvinoVersion ..."
python -m pip install -U `
    "onnxruntime-openvino==$OrtOvVersion" `
    "openvino==$OpenvinoVersion"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$probe = @'
import json
import sys

try:
    import onnxruntime as ort
    import onnxruntime.tools.add_openvino_win_libs as utils
    utils.add_openvino_libs_to_path()
except Exception as exc:
    print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
    sys.exit(1)

providers = ort.get_available_providers()
has_ov = any("OpenVINO" in p for p in providers)
print(
    json.dumps(
        {
            "ok": has_ov,
            "ort_version": ort.__version__,
            "providers": providers,
            "openvino_ep_available": has_ov,
            "sherpa_note": (
                "pip sherpa-onnx still uses its own CPU onnxruntime.dll; "
                "rebuild sherpa for product OpenVINO EP"
            ),
        },
        ensure_ascii=False,
        indent=2,
    )
)
sys.exit(0 if has_ov else 2)
'@
python -c $probe
$code = $LASTEXITCODE
Write-Host "Exit=$code (0=OpenVINO EP visible in Python ORT)"
exit $code
