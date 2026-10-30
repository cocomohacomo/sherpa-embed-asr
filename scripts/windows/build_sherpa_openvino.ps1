<#
.SYNOPSIS
  Rebuild sherpa-onnx against Intel OpenVINO-enabled ONNX Runtime (Windows).

.DESCRIPTION
  pip sherpa-onnx ships CPU-only onnxruntime.dll (here: 1.28.x). Python
  onnxruntime-openvino (1.23/1.24) cannot be DLL-swapped into that tree.

  This script:
    1. Fetches NuGet Intel.ML.OnnxRuntime.OpenVino (ORT + OV EP + OpenVINO DLLs)
    2. Clones sherpa-onnx and builds a local wheel against that ORT
    3. Installs the wheel and copies OV provider / OpenVINO native DLLs
       next to sherpa_onnx/lib/onnxruntime.dll
    4. Writes third_party/sherpa_openvino/ready.json and prints probe hints

  After success, set SHERPA_ONNX_OPENVINO=1 (launchers do this when ready.json
  exists) so harness metrics stop marking silent CPU fallback.

.PARAMETER OrtOvNuGetVersion
  NuGet version of Intel.ML.OnnxRuntime.OpenVino (default 1.24.1).

.PARAMETER SherpaTag
  sherpa-onnx git tag (default v1.13.8 to match current pip API).

.PARAMETER SkipInstall
  Build wheel only; do not pip install.

.EXAMPLE
  cd D:\DX\asr-sherpa-lfm
  .\scripts\windows\build_sherpa_openvino.ps1
#>
param(
    [string]$Root = "",
    [string]$OrtOvNuGetVersion = "1.24.1",
    [string]$SherpaTag = "v1.13.8",
    [string]$VsGenerator = "Visual Studio 17 2022",
    [switch]$SkipInstall,
    [switch]$SkipClone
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
    throw "Cannot locate asr-sherpa-lfm root"
}

$Root = Resolve-RepoRoot -Hint $Root
Set-Location $Root
Write-Host "=== build sherpa-onnx + OpenVINO ORT ==="
Write-Host "Root=$Root  NuGet=$OrtOvNuGetVersion  sherpa=$SherpaTag"

$tp = Join-Path $Root "third_party"
$ortRoot = Join-Path $tp "onnxruntime-openvino-win-x64"
$sherpaSrc = Join-Path $tp "sherpa-onnx"
$outMeta = Join-Path $tp "sherpa_openvino"
New-Item -ItemType Directory -Force -Path $tp, $outMeta | Out-Null

# --- VS env (cl.exe) ---
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere not found; install VS 2022 C++ tools"
}
$vsPath = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
if (-not $vsPath) {
    throw "VS 2022 with VC tools not found"
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat missing at $vcvars"
}

function Invoke-InVsDev {
    param([string]$CommandLine)
    $bat = Join-Path $env:TEMP "asr_sherpa_ov_build.bat"
    @"
@echo off
call "$vcvars" || exit /b 1
$CommandLine
exit /b %ERRORLEVEL%
"@ | Set-Content -Encoding ASCII $bat
    & cmd.exe /c $bat
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $CommandLine"
    }
}

# --- Fetch OpenVINO ORT NuGet ---
$nupkg = Join-Path $tp "Intel.ML.OnnxRuntime.OpenVino.$OrtOvNuGetVersion.nupkg"
$nupkgUrl = "https://www.nuget.org/api/v2/package/Intel.ML.OnnxRuntime.OpenVino/$OrtOvNuGetVersion"
if (-not (Test-Path (Join-Path $ortRoot "lib\onnxruntime.dll"))) {
    Write-Host "Downloading $nupkgUrl ..."
    curl.exe -L --fail --retry 3 -o $nupkg $nupkgUrl
    if ($LASTEXITCODE -ne 0) { throw "NuGet download failed" }
    if (Test-Path $ortRoot) { Remove-Item -Recurse -Force $ortRoot }
    New-Item -ItemType Directory -Force -Path $ortRoot | Out-Null
    $zipCopy = Join-Path $tp "Intel.ML.OnnxRuntime.OpenVino.$OrtOvNuGetVersion.zip"
    Copy-Item $nupkg $zipCopy -Force
    Write-Host "Extracting NuGet → $ortRoot"
    Expand-Archive -Path $zipCopy -DestinationPath (Join-Path $ortRoot "_nupkg") -Force
    $native = Join-Path $ortRoot "_nupkg\runtimes\win-x64\native"
    $inc = Join-Path $ortRoot "_nupkg\build\native\include"
    if (-not (Test-Path $native)) { throw "NuGet layout missing runtimes/win-x64/native" }
    New-Item -ItemType Directory -Force -Path (Join-Path $ortRoot "lib"), (Join-Path $ortRoot "include") | Out-Null
    Copy-Item "$native\*" (Join-Path $ortRoot "lib") -Force
    Copy-Item "$inc\*" (Join-Path $ortRoot "include") -Force
    Write-Host "ORT OV lib ready: $(Join-Path $ortRoot 'lib\onnxruntime.dll')"
} else {
    Write-Host "Reusing $ortRoot"
}

$ortLib = Join-Path $ortRoot "lib"
$ortInc = Join-Path $ortRoot "include"
if (-not (Test-Path (Join-Path $ortLib "onnxruntime.lib"))) {
    throw "onnxruntime.lib missing under $ortLib"
}

# --- Clone sherpa-onnx ---
if (-not $SkipClone) {
    if (-not (Test-Path (Join-Path $sherpaSrc ".git"))) {
        Write-Host "Cloning sherpa-onnx $SherpaTag ..."
        git clone --depth 1 --branch $SherpaTag `
            https://github.com/k2-fsa/sherpa-onnx.git $sherpaSrc
        if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
    } else {
        Write-Host "Reusing $sherpaSrc"
    }
}

# Fix Windows preinstalled-ORT import: v1.13.x left IMPORTED_IMPLIB empty
# unless SHERPA_ONNX_ENABLE_GPU (CUDA). Same DLL+LIB layout works for OpenVINO.
$ortCmake = Join-Path $sherpaSrc "cmake\onnxruntime.cmake"
if (Test-Path $ortCmake) {
    $cm = Get-Content -Raw -Encoding UTF8 $ortCmake
    if ($cm -match 'onnxruntime\.lib\)\s*\n\s*if\(SHERPA_ONNX_ENABLE_DIRECTML\)' `
        -and $cm -notmatch 'DLL \+ import lib \(shared ORT') {
        python -c @"
from pathlib import Path
p = Path(r'''$ortCmake''')
t = p.read_text(encoding='utf-8')
old = '''      if(SHERPA_ONNX_ENABLE_GPU)
        set(location_onnxruntime_lib \$ENV{SHERPA_ONNXRUNTIME_LIB_DIR}/onnxruntime.dll)
        set(location_onnxruntime_lib2 \$ENV{SHERPA_ONNXRUNTIME_LIB_DIR}/onnxruntime.lib)
      else()
        set(location_onnxruntime_lib \$ENV{SHERPA_ONNXRUNTIME_LIB_DIR}/onnxruntime.lib)
        if(SHERPA_ONNX_ENABLE_DIRECTML)
          include(onnxruntime-win-x64-directml)
        endif()
      endif()'''
new = '''      # DLL + import lib (shared ORT: CPU / OpenVINO / GPU).
      set(location_onnxruntime_lib \$ENV{SHERPA_ONNXRUNTIME_LIB_DIR}/onnxruntime.dll)
      set(location_onnxruntime_lib2 \$ENV{SHERPA_ONNXRUNTIME_LIB_DIR}/onnxruntime.lib)
      if(SHERPA_ONNX_ENABLE_DIRECTML)
        include(onnxruntime-win-x64-directml)
      endif()'''
if old not in t:
    raise SystemExit('onnxruntime.cmake layout changed; patch manually')
p.write_text(t.replace(old, new, 1), encoding='utf-8')
print('Patched cmake/onnxruntime.cmake for Windows ORT IMPORTED_IMPLIB')
"@
        if ($LASTEXITCODE -ne 0) { throw "Failed to patch onnxruntime.cmake" }
    } else {
        Write-Host "onnxruntime.cmake Windows IMPORTED_IMPLIB OK"
    }
}

# --- CMake C API / shared libs (also feeds Python packaging) ---
$buildDir = Join-Path $sherpaSrc "build-openvino"
$installDir = Join-Path $sherpaSrc "install-openvino"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

$cmakeCfg = @(
    "cmake -S `"$sherpaSrc`" -B `"$buildDir`" -A x64 -G `"$VsGenerator`"",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_SHARED_LIBS=ON",
    "-DSHERPA_ONNX_ENABLE_PYTHON=OFF",
    "-DSHERPA_ONNX_ENABLE_TESTS=OFF",
    "-DSHERPA_ONNX_ENABLE_CHECK=OFF",
    "-DSHERPA_ONNX_ENABLE_TTS=OFF",
    "-DSHERPA_ONNX_ENABLE_BINARY=OFF",
    "-DSHERPA_ONNX_BUILD_C_API_EXAMPLES=OFF",
    "-DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF",
    "-DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF",
    "-DSHERPA_ONNX_USE_PRE_INSTALLED_ONNXRUNTIME_IF_AVAILABLE=ON",
    "-DCMAKE_INSTALL_PREFIX=`"$installDir`""
) -join " "

Write-Host "Configuring sherpa-onnx (OpenVINO ORT)..."
$env:SHERPA_ONNXRUNTIME_INCLUDE_DIR = $ortInc
$env:SHERPA_ONNXRUNTIME_LIB_DIR = $ortLib
Invoke-InVsDev "set SHERPA_ONNXRUNTIME_INCLUDE_DIR=$ortInc&& set SHERPA_ONNXRUNTIME_LIB_DIR=$ortLib&& $cmakeCfg"

Write-Host "Building sherpa-onnx Release (shared libs; binaries off)..."
# Avoid MSVC LNK1109 races under heavy /parallel linking on some AV setups.
Invoke-InVsDev "cmake --build `"$buildDir`" --config Release --parallel 2"
Invoke-InVsDev "cmake --install `"$buildDir`" --config Release"

# --- Python wheel via setup.py (binds to same ORT) ---
Write-Host "Building Python wheel..."
$env:SHERPA_ONNXRUNTIME_INCLUDE_DIR = $ortInc
$env:SHERPA_ONNXRUNTIME_LIB_DIR = $ortLib
$env:SHERPA_ONNX_CMAKE_ARGS = "-DSHERPA_ONNX_ENABLE_TTS=OFF -DSHERPA_ONNX_ENABLE_BINARY=OFF -DSHERPA_ONNX_BUILD_C_API_EXAMPLES=OFF -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF -DSHERPA_ONNX_USE_PRE_INSTALLED_ONNXRUNTIME_IF_AVAILABLE=ON"
Invoke-InVsDev @"
set SHERPA_ONNXRUNTIME_INCLUDE_DIR=$ortInc
set SHERPA_ONNXRUNTIME_LIB_DIR=$ortLib
set SHERPA_ONNX_CMAKE_ARGS=$($env:SHERPA_ONNX_CMAKE_ARGS)
cd /d "$sherpaSrc"
python -m pip install -U pip setuptools wheel
python setup.py bdist_wheel
"@

$wheels = Get-ChildItem (Join-Path $sherpaSrc "dist") -Filter "*.whl" |
    Sort-Object LastWriteTime -Descending
if (-not $wheels) {
    throw "No wheel produced under $sherpaSrc\dist"
}
$wheel = $wheels[0].FullName
Write-Host "Wheel: $wheel"

if (-not $SkipInstall) {
    Write-Host "Installing wheel (force-reinstall)..."
    python -m pip uninstall -y sherpa-onnx sherpa-onnx-core 2>$null
    python -m pip install --force-reinstall --no-deps $wheel
    if ($LASTEXITCODE -ne 0) {
        # Some tags produce split packages; retry with deps.
        python -m pip install --force-reinstall $wheel
        if ($LASTEXITCODE -ne 0) { throw "pip install wheel failed" }
    }

    $probe = @'
import pathlib, sherpa_onnx
lib = pathlib.Path(sherpa_onnx.__file__).resolve().parent / "lib"
print(lib)
'@
    $libDir = (python -c $probe).Trim()
    if (-not (Test-Path $libDir)) {
        # flat layout fallback
        $libDir = (python -c "import pathlib,sherpa_onnx; print(pathlib.Path(sherpa_onnx.__file__).resolve().parent)").Trim()
    }
    Write-Host "Copying OpenVINO native DLLs → $libDir"
    New-Item -ItemType Directory -Force -Path $libDir | Out-Null
    $need = @(
        "onnxruntime.dll",
        "onnxruntime_providers_openvino.dll",
        "onnxruntime_providers_shared.dll",
        "openvino.dll",
        "openvino_c.dll",
        "openvino_intel_cpu_plugin.dll",
        "openvino_intel_gpu_plugin.dll",
        "openvino_intel_npu_plugin.dll",
        "openvino_auto_plugin.dll",
        "openvino_hetero_plugin.dll",
        "openvino_ir_frontend.dll",
        "openvino_onnx_frontend.dll",
        "tbb12.dll",
        "tbbmalloc.dll",
        "tbbbind_2_5.dll"
    )
    foreach ($name in $need) {
        $src = Join-Path $ortLib $name
        if (Test-Path $src) {
            Copy-Item $src (Join-Path $libDir $name) -Force
        }
    }
}

# --- Marker ---
$ready = [ordered]@{
    created_utc          = (Get-Date).ToUniversalTime().ToString("o")
    nuget_version        = $OrtOvNuGetVersion
    sherpa_tag           = $SherpaTag
    ort_lib_dir          = $ortLib
    ort_include_dir      = $ortInc
    sherpa_src           = $sherpaSrc
    install_dir          = $installDir
    wheel                = $wheel
    SHERPA_ONNX_OPENVINO = "1"
    note                 = "Launchers set PATH + SHERPA_ONNX_OPENVINO=1 when this file exists."
}
$readyPath = Join-Path $outMeta "ready.json"
$ready | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 $readyPath
# PATH helper for cmd launchers
$envLine = "set PATH=$ortLib;%PATH%"
Set-Content -Encoding ASCII (Join-Path $outMeta "path.bat") $envLine
Set-Content -Encoding ASCII (Join-Path $outMeta "env.bat") @"
set SHERPA_ONNX_OPENVINO=1
set PATH=$ortLib;%PATH%
set SHERPA_ONNX_ROOT=$installDir
"@

Write-Host ""
Write-Host "=== Done ==="
Write-Host "Marker: $readyPath"
Write-Host "Probe:"
Write-Host "  `$env:SHERPA_ONNX_OPENVINO='1'"
Write-Host "  python -m asr_sherpa_lfm.host_info"
Write-Host "  python -m asr_sherpa_lfm.harness testdata\fixtures\mic_clip_5s.wav --provider openvino:configs\openvino-cpu.config"
Write-Host "Restart ベンチマーク起動.cmd afterwards."
