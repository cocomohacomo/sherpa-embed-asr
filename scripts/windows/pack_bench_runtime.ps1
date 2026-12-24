# Stage the double-clickable benchmark app into a distro folder.
#
#   .\scripts\windows\pack_bench_runtime.ps1 -Out dist\sherpa-embed-asr
#
# Layout added under -Out:
#   python\                 embeddable CPython 3.11 + site-packages
#   benchmark\              suite UI + Zipformer factory (no CC BY-NC samples)
#   asr-bench*.cmd / ベンチマーク起動.cmd
#   testdata\fixtures\      short redistributable WAV for smoke / first run
#
# Product defaults: ASR=CPU (no OpenVINO EP), Suite samples not shipped.
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$PythonVersion = "3.11.9",
    [switch]$SkipEmbed,
    # pip without network: only the wheels already in .cache\python-embed\wheelhouse
    [switch]$Offline
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\vc_redist.ps1"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path $Out)) { throw "Out folder missing: $Out" }

function Copy-BenchmarkTree {
    param([string]$Src, [string]$Dst)
    if (Test-Path $Dst) { Remove-Item -Recurse -Force $Dst }
    New-Item -ItemType Directory -Force -Path $Dst | Out-Null
    # Exclude caches, tests, and any samples/ trees (CC BY-NC risk).
    $excludeDirs = @("__pycache__", ".pytest_cache", "samples", "tests")
    Get-ChildItem -Path $Src -Force | ForEach-Object {
        if ($_.PSIsContainer -and ($excludeDirs -contains $_.Name)) { return }
        if (-not $_.PSIsContainer -and $_.Extension -in @(".pyc", ".pyo")) { return }
        $target = Join-Path $Dst $_.Name
        if ($_.PSIsContainer) {
            & robocopy $_.FullName $target /E /NFL /NDL /NJH /NJS /nc /ns /np `
                /XD __pycache__ .pytest_cache samples tests | Out-Null
            $rc = $LASTEXITCODE
            if ($rc -ge 8) { throw "robocopy failed for $($_.Name) (exit $rc)" }
        } else {
            Copy-Item $_.FullName $target -Force
        }
    }
}

Write-Host "Staging benchmark sources → $Out\benchmark"
Copy-BenchmarkTree -Src (Join-Path $Root "benchmark") -Dst (Join-Path $Out "benchmark")

# Root launchers (resolve via benchmark\launchers\_resolve_root.cmd).
foreach ($cmd in @(
        "asr-bench.cmd",
        "asr-bench-console.cmd",
        "asr-bench-web.cmd",
        "ベンチマーク起動.cmd")) {
    $src = Join-Path $Root $cmd
    if (Test-Path $src) { Copy-Item $src (Join-Path $Out $cmd) -Force }
}

# Short redistributable fixture (synth / mic clip — not suite CC BY-NC samples).
$fixSrc = Join-Path $Root "testdata\fixtures"
$fixDst = Join-Path $Out "testdata\fixtures"
New-Item -ItemType Directory -Force -Path $fixDst | Out-Null
foreach ($wav in @("README.md", "sample_16k.wav", "ja_synth_5s.wav")) {
    $p = Join-Path $fixSrc $wav
    if (Test-Path $p) { Copy-Item $p (Join-Path $fixDst $wav) -Force }
}

# Compact README for end users (Japanese).
@(
    "# ベンチマークアプリ（同梱）",
    "",
    "ダブルクリックで起動します（CPU 既定。OpenVINO は使いません）:",
    "",
    "| ファイル | 内容 |",
    "|----------|------|",
    "| ``ベンチマーク起動.cmd`` | ブラウザ版（推奨）。コンソールなしで起動、画面の「終了」でアプリごと終了。画面の設定・声紋 DB（暗号化）・用語・ログは ``%LOCALAPPDATA%\sherpa-embed-asr\`` に保存し次回に引き継ぐ |",
    "| ``asr-bench-web.cmd`` | ブラウザ版（コンソールつき） |",
    "| ``asr-bench-console.cmd`` | コンソール版 |",
    "| ``asr-bench.cmd`` | ウィンドウ版（wx 無ければコンソール） |",
    "",
    "同梱の ``python\python.exe`` で動きます。システム Python は不要です。",
    "認識エンジンは C++ ライブラリ（``bin\sherpa_embed_asr.dll``）。``--engine python``（参照実装）は sherpa-onnx の wheel が別途必要（同梱しない）。",
    "動作確認（画面なし）: ``python\python.exe benchmark\smoke_engine.py``",
    "サンプル音声: ``testdata\fixtures\ja_synth_5s.wav``",
    "",
    "文脈補正（文字 n-gram）・語の再投入・欠落ガードは「環境」タブの「テキスト処理」で切り替え。",
    "文字起こしは「正文 / 原文」を切り替えて表示し、コピー / TXT / SRT で保存できます。",
    "",
    "suite の CC BY-NC samples は同梱していません。",
    ""
) | Set-Content -Encoding UTF8 (Join-Path $Out "BENCH_README.md")

if ($SkipEmbed) {
    Write-Host "SkipEmbed: leaving system-Python launch path only"
    exit 0
}

$cache = Join-Path $Root ".cache\python-embed"
New-Item -ItemType Directory -Force -Path $cache | Out-Null
# meson / pip unzip under %TEMP%. A Japanese user name (管理者) becomes
# mojibake in that path and the numpy source build cannot open meson.py.
# Keep TEMP/TMP on an ASCII path for this process, then put them back.
$asciiTemp = Join-Path $cache "ascii-temp"
New-Item -ItemType Directory -Force -Path $asciiTemp | Out-Null
$savedTemp = $env:TEMP
$savedTmp = $env:TMP
$env:TEMP = $asciiTemp
$env:TMP = $asciiTemp
trap {
    if ($null -ne $savedTemp) { $env:TEMP = $savedTemp } else { Remove-Item Env:TEMP -ErrorAction SilentlyContinue }
    if ($null -ne $savedTmp) { $env:TMP = $savedTmp } else { Remove-Item Env:TMP -ErrorAction SilentlyContinue }
    break
}
$embedName = "python-$PythonVersion-embed-amd64.zip"
$embedZip = Join-Path $cache $embedName
$embedUrl = "https://www.python.org/ftp/python/$PythonVersion/$embedName"
if (-not (Test-Path $embedZip)) {
    Write-Host "Downloading $embedUrl"
    Invoke-WebRequest -Uri $embedUrl -OutFile $embedZip -UseBasicParsing
}

# Host Python builds/downloads wheels; we unzip them into the embed tree
# (avoids flaky get-pip on embeddable CPython).
$hostPy = if (Test-Path "C:\py311\python.exe") { "C:\py311\python.exe" }
elseif ($env:ASR_PYTHON) { $env:ASR_PYTHON }
else { "python" }
$wheelhouse = Join-Path $cache "wheelhouse"
New-Item -ItemType Directory -Force -Path $wheelhouse | Out-Null
Write-Host "Fetching bench wheels with $hostPy → $wheelhouse"
# pip writes notices to stderr: judged by its exit code only (see pack_distro.ps1)
function Invoke-Pip([string[]]$PipArgs) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    # to the console, not into the return value (a function returns all its output)
    try { & $hostPy -m pip @PipArgs 2>&1 | Out-Host } finally { $ErrorActionPreference = $prev }
    return ($LASTEXITCODE -eq 0)
}
$deps = @("download", "-d", $wheelhouse, "--only-binary=:all:", "--python-version", "311", "--platform", "win_amd64",
          "sounddevice>=0.4", "cffi", "pycparser", "typing_extensions")  # audio files: the C++ library (no LGPL decoder)
# numpy without BLAS: the win_amd64 wheels carry OpenBLAS with the libgfortran runtime
# (GPL-3.0 + exception) linked in. The bench does no heavy linear algebra, so numpy's own
# lapack_lite (BSD) is enough. Built once from source by the host Python (3.11, as the
# embed) with the MSVC this pack already builds with; kept for later and offline packs.
$noblas = Join-Path $cache "wheelhouse-numpy-noblas"
New-Item -ItemType Directory -Force -Path $noblas | Out-Null
Remove-Item (Join-Path $wheelhouse "numpy-*.whl") -ErrorAction SilentlyContinue  # the binary wheel of earlier packs
if (-not (Get-ChildItem $noblas -Filter "numpy-*-cp311-*win_amd64.whl" -ErrorAction SilentlyContinue)) {
    $hostVer = (& $hostPy -c "import sys; print('%d.%d' % sys.version_info[:2])" | Out-String).Trim()
    if ($hostVer -ne "3.11") {
        throw "numpy is built without BLAS by the host Python, which must be 3.11 like the embed (C:\py311\python.exe or ASR_PYTHON); got $hostVer"
    }
    Write-Host "Building numpy without BLAS (once; a few minutes) → $noblas"
    # MSVC only: with a gcc on PATH meson takes that, and numpy built by MinGW crashes. pip runs
    # inside the Visual Studio environment; meson's own --vsenv fails on non-ASCII variables.
    # The .cmd is ASCII and gets the paths as variables (they may have Japanese names).
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { throw "numpy is built from source: install the Visual Studio C++ tools (vswhere.exe not found)" }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath -utf8 |
        Select-Object -First 1
    if (-not $vs) { throw "numpy is built from source: install the Visual Studio C++ tools (x64)" }
    $npCmd = Join-Path $asciiTemp "build_numpy.cmd"
    Set-Content -Path $npCmd -Encoding ascii -Value @(
        '@echo off',
        'call "%SEA_VCVARS%" >nul || exit /b 1',
        'set CC=cl',
        'set CXX=cl',
        ('"%SEA_PY%" -m pip wheel --no-deps --no-binary numpy -w "%SEA_WHEELS%" -Csetup-args=-Dallow-noblas=true ' +
         '-Csetup-args=-Dblas=none -Csetup-args=-Dlapack=none "numpy>=1.24,<2.3"'))
    $env:SEA_VCVARS = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
    $env:SEA_PY = $hostPy
    $env:SEA_WHEELS = $noblas
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $env:ComSpec /d /c $npCmd 2>&1 | Out-Host } finally {
        $ErrorActionPreference = $prev
        Remove-Item Env:SEA_VCVARS, Env:SEA_PY, Env:SEA_WHEELS -ErrorAction SilentlyContinue
    }
    $built = $LASTEXITCODE -eq 0
    if (-not $built) {
        throw ("numpy build without BLAS failed: it needs the network (numpy source and build tools; with -Offline, " +
               "pack once online so the wheel is kept in $noblas) and the Visual Studio C++ tools")
    }
}
$harness = @("wheel", "--no-deps", "-q", (Join-Path $Root "python"), "-w", $wheelhouse)
# the harness wheel is built fresh: an older version left here would be unpacked too
Remove-Item (Join-Path $wheelhouse "sherpa_embed_asr-*.whl") -ErrorAction SilentlyContinue
$ok = $false
if (-not $Offline) { $ok = (Invoke-Pip $deps) -and (Invoke-Pip $harness) }
if (-not $ok) {
    # no network (or a host Python without SSL): the wheels fetched before
    if (-not $Offline) { Write-Warning "pip could not download: using the wheels already in $wheelhouse" }
    $env:PIP_NO_INDEX = "1"
    $env:PIP_FIND_LINKS = $wheelhouse
    try {
        if (-not (Invoke-Pip $deps)) { throw "pip download bench deps failed offline: $wheelhouse lacks a wheel" }
        if (-not (Invoke-Pip $harness)) { throw "pip wheel harness failed offline (setuptools / wheel must be in $wheelhouse)" }
    } finally {
        Remove-Item Env:PIP_NO_INDEX -ErrorAction SilentlyContinue
        Remove-Item Env:PIP_FIND_LINKS -ErrorAction SilentlyContinue
    }
}

# Build embed under .cache then move (avoids locked DLLs under dist\python).
$stage = Join-Path $cache "bench-python-stage"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Expand-Archive -Path $embedZip -DestinationPath $stage -Force

$site = Join-Path $stage "Lib\site-packages"
New-Item -ItemType Directory -Force -Path $site | Out-Null

# Enable site-packages for embeddable distro.
$pth = Get-ChildItem $stage -Filter "python*._pth" | Select-Object -First 1
if (-not $pth) { throw "python*._pth not found under $stage" }
$zipName = (Get-ChildItem $stage -Filter "python*.zip" | Select-Object -First 1).Name
if (-not $zipName) { $zipName = "python311.zip" }
$pthLines = @($zipName, ".", "Lib\site-packages", "import site")
Set-Content -Path $pth.FullName -Value ($pthLines -join "`r`n") -Encoding ASCII

Write-Host "Unpacking wheels into embed site-packages"
# Windows Expand-Archive only accepts .zip; wheels are zip-compatible.
Get-ChildItem @($wheelhouse, $noblas) -Filter "*.whl" | ForEach-Object {
    $tmpZip = Join-Path $env:TEMP ("asr-whl-" + $_.BaseName + ".zip")
    Copy-Item $_.FullName $tmpZip -Force
    Expand-Archive -Path $tmpZip -DestinationPath $site -Force
    Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue
}

# Notice-only runtime: drop PortAudio's ASIO builds (Steinberg ASIO SDK; sounddevice loads them
# only with SD_ENABLE_ASIO) and the 32-bit / arm64 DLLs this x64 runtime never loads.
$paBin = Join-Path $site "_sounddevice_data\portaudio-binaries"
if (Test-Path $paBin) {
    Get-ChildItem $paBin -Filter "*.dll" | Where-Object { $_.Name -ne "libportaudio64bit.dll" } |
        Remove-Item -Force
}

Get-ChildItem -Path $site -Recurse -Directory -Filter "__pycache__" `
    -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

$py = Join-Path $stage "python.exe"
# VC++ runtime beside python.exe (same set as bin\), from the Visual Studio redist folder.
Copy-VcRuntime -Dest $stage | Out-Null

# Quick import smoke (no model load).
# no sherpa-onnx wheel: the bench runs the bundled C++ engine (bin\sherpa_embed_asr.dll), docs/DOWNSIZING.md
$prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
try { & $py -c "import numpy, sounddevice, sherpa_embed_asr; print('bench-runtime: OK')" }
finally { $ErrorActionPreference = $prevEap }
if ($LASTEXITCODE -ne 0) { throw "embed import smoke failed" }

$pyHome = Join-Path $Out "python"
if (Test-Path $pyHome) { Remove-Item -Recurse -Force $pyHome }
Move-Item $stage $pyHome
# CPython (PSF) + the libraries of the python.org Windows build: the embeddable zip's LICENSE.txt.
$pyLicense = Join-Path $pyHome "LICENSE.txt"
if (Test-Path $pyLicense) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Out "licenses") | Out-Null
    Copy-Item $pyLicense (Join-Path $Out "licenses\CPython_LICENSE.txt") -Force
}

if ($null -ne $savedTemp) { $env:TEMP = $savedTemp } else { Remove-Item Env:TEMP -ErrorAction SilentlyContinue }
if ($null -ne $savedTmp) { $env:TMP = $savedTmp } else { Remove-Item Env:TMP -ErrorAction SilentlyContinue }

Write-Host "Bench runtime staged under $Out"
exit 0
