# Build a self-contained, offline Windows distribution of the C ABI library.
#
#   .\scripts\windows\pack_distro.ps1 [-Flavor bench|python|lib] [-SherpaOnnxRoot C:\sherpa-onnx] [-NoModels] [-NoFetch] [-Out dist\sherpa-embed-asr]
#
# Three packages (docs/DISTRIBUTION.md):
#   lib     sherpa_embed_asr.dll + tools, headers, C# bindings, the C example, models, configs (no Python)
#   python  lib + the sherpa_embed_asr Python package (python\: source and wheel) for one's own Python
#   bench   the benchmark app with an embedded CPython (python\), double-clickable (default; the
#           package of earlier versions)
# 正文化 and the context correction score with the character n-gram in configs\; 正文化 needs the
# Mozc-derived kana-kanji table, which scripts\fetch_text_assets.py collects into models\ when missing
# (-NoFetch skips that). No in-process LLM: an external LLM reads llm_context (docs/LLM_INTERFACE.md).
#
# -SherpaOnnxRoot: the sherpa-onnx C API folder (include\sherpa-onnx\c-api\c-api.h
# + lib\ / bin\ *.dll). Default: $env:SHERPA_ONNX_ROOT, else the one the dev
# build was configured with (build\CMakeCache.txt, e.g. install-openvino).
#
# The packed bench app uses the C++ engine (ASR_ENGINE=auto finds
# bin\sherpa_embed_asr.dll); benchmark\smoke_engine.py checks it on the packed
# folder with the embedded Python before the zip is written (python: the host
# Python with scripts\smoke_engine.py; lib: bin\asr_events_jsonl.exe).
#
# Mirrors scripts/pack_distro.sh. Result needs no Python, no PATH edits and
# no network: sherpa_embed_asr.dll, sherpa-onnx-c-api.dll, onnxruntime.dll
# and the VC++ runtime DLLs sit together in bin\ (first-load-wins is then
# always our copy — the suite's msvcp140 / onnxruntime clash cannot occur).
param(
    [ValidateSet("bench", "python", "lib")]
    [string]$Flavor = "bench",
    [switch]$NoModels,
    [string]$Out = "",
    [string]$SherpaOnnxRoot = "",
    [switch]$NoLlm,   # accepted: there is no LLM to leave out any more
    [switch]$WithLlm, # retired: refused below
    [switch]$WithLfm, # retired: refused below
    [switch]$NoFetch,
    # no network for pip: the wheels already in .cache\python-embed\wheelhouse
    # (tried by itself when the download fails, e.g. a host Python without SSL)
    [switch]$Offline
)
$ErrorActionPreference = "Stop"
# Native tools (cmake, python, the packed exes) write warnings to stderr. With
# "Stop", Windows PowerShell 5.1 turns those lines into terminating errors once
# the output is redirected (2>&1 | Tee-Object, docs/CURSOR_PACKAGE.md): run them
# with "Continue" and judge them by their exit code only.
function Invoke-Native([scriptblock]$Block, [string]$What) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Block } finally { $ErrorActionPreference = $prev }
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit $LASTEXITCODE)" }
}
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ($WithLlm -or $WithLfm) { throw "-WithLlm / -WithLfm: the in-process LLM is retired (docs/LLM_INTERFACE.md: llm_context)" }
$Name = switch ($Flavor) { "lib" { "sherpa-embed-asr-lib" } "python" { "sherpa-embed-asr-python" } default { "sherpa-embed-asr" } }
if (-not $Out) { $Out = Join-Path $Root "dist\$Name" }
if ($SherpaOnnxRoot) { $env:SHERPA_ONNX_ROOT = $SherpaOnnxRoot }
if (-not $env:SHERPA_ONNX_ROOT) {
    $cache = Join-Path $Root "build\CMakeCache.txt"
    if (Test-Path $cache) {
        $line = Select-String -Path $cache -Pattern '^SHERPA_ONNX_ROOT:[A-Z]+=(.+)$' | Select-Object -First 1
        if ($line) { $env:SHERPA_ONNX_ROOT = $line.Matches[0].Groups[1].Value.Trim() }
    }
}
if (-not $env:SHERPA_ONNX_ROOT -or -not (Test-Path (Join-Path $env:SHERPA_ONNX_ROOT "include\sherpa-onnx\c-api\c-api.h"))) {
    throw "sherpa-onnx C API folder not found: pass -SherpaOnnxRoot (or set SHERPA_ONNX_ROOT)"
}
Write-Host "sherpa-onnx: $env:SHERPA_ONNX_ROOT"

$Build = Join-Path $Root "build-dist"
# A cache configured from another checkout (copied / renamed folder) makes cmake fail: start fresh.
$cacheFile = Join-Path $Build "CMakeCache.txt"
if (Test-Path $cacheFile) {
    $home_ = Select-String -Path $cacheFile -Pattern '^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$' | Select-Object -First 1
    if ($home_ -and ((Resolve-Path $home_.Matches[0].Groups[1].Value -ErrorAction SilentlyContinue).Path -ne (Resolve-Path $Root).Path)) {
        Write-Warning "build-dist was configured from another folder: removing it"
        Remove-Item -Recurse -Force $Build
    }
}
# VS multi-config: pass -A x64 so platform matches a prior cache (or wipe).
Invoke-Native { cmake -S $Root -B $Build -A x64 } "cmake configure"
Invoke-Native { cmake --build $Build --config Release --parallel } "cmake --build"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
Invoke-Native { cmake --install $Build --config Release --prefix $Out } "cmake --install"
if (Test-Path "$Out\share") { Remove-Item -Recurse -Force "$Out\share" }

# Ensure ORT / sherpa C API sit next to sherpa_embed_asr.dll (mirrors
# pack_distro_windows_cross.sh). Local install-openvino keeps DLLs in bin\.
New-Item -ItemType Directory -Force -Path "$Out\bin" | Out-Null
foreach ($dll in @("sherpa-onnx-c-api.dll", "onnxruntime.dll", "onnxruntime_providers_shared.dll")) {
    $dst = Join-Path "$Out\bin" $dll
    if (Test-Path $dst) { continue }
    foreach ($cand in @(
            (Join-Path $env:SHERPA_ONNX_ROOT "lib\$dll"),
            (Join-Path $env:SHERPA_ONNX_ROOT "bin\$dll"))) {
        if (Test-Path $cand) { Copy-Item $cand $dst -Force; break }
    }
}
# Drop import scaffolding cmake may have copied into bin\ from lib\.
Remove-Item -Force -ErrorAction SilentlyContinue @(
    "$Out\bin\*.lib", "$Out\bin\*.exp", "$Out\bin\*.a", "$Out\bin\*.def")

# VC++ runtime next to the DLLs (embed hosts may not have the redistributable).
foreach ($dll in @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll")) {
    $src = Join-Path $env:SystemRoot "System32\$dll"
    if (Test-Path $src) { Copy-Item $src "$Out\bin\" }
}

New-Item -ItemType Directory -Force -Path @("$Out\configs", "$Out\licenses", "$Out\csharp", "$Out\docs") | Out-Null
Copy-Item "$Root\configs\*.json", "$Root\configs\*.config", "$Root\configs\punct_ja_cv.tsv", "$Root\configs\punct_ja_conv.bin", "$Root\configs\punct_ja_gru.bin", "$Root\configs\seibunka_ngram.bin", "$Root\configs\seibunka_keep.tsv", "$Root\configs\seibunka_ranker.bin" "$Out\configs\"
# CPU ONNX Runtime only: OpenVINO configs / EP DLLs are not packed
Remove-Item -Force -ErrorAction SilentlyContinue @(
    "$Out\configs\openvino-cpu.config", "$Out\configs\openvino-gpu.config",
    "$Out\configs\asr_openvino_static.json", "$Out\configs\_ov_probe_cpu.config")
Remove-Item -Force -ErrorAction SilentlyContinue @(
    "$Out\bin\openvino*.dll", "$Out\bin\onnxruntime_providers_openvino.dll", "$Out\bin\tbb*.dll")
Copy-Item -Recurse "$Root\benchmark\licenses\*" "$Out\licenses\"
Copy-Item -Recurse "$Root\csharp\SherpaEmbedAsr" "$Out\csharp\"
Copy-Item "$Root\README.md", "$Root\docs\QUICKSTART.md" "$Out\"
Get-ChildItem "$Root\docs\PHASE1[2-9]*.md" -ErrorAction SilentlyContinue | Copy-Item -Destination "$Out\docs\"
# user-facing documents (scripts\dist_docs.txt) and the recording evaluation (docs\USER_EVAL.md)
Get-Content "$Root\scripts\dist_docs.txt" | Where-Object { $_ -and -not $_.TrimStart().StartsWith("#") } |
    ForEach-Object { Copy-Item (Join-Path "$Root\docs" $_.Trim()) "$Out\docs\" }
if ($Flavor -ne "lib") {
    New-Item -ItemType Directory -Force -Path "$Out\scripts" | Out-Null
    Copy-Item "$Root\scripts\eval_user_recordings.py", "$Root\benchmark\smoke_engine.py" "$Out\scripts\"
}

if (-not $NoModels) {
    $M = Join-Path $Root "models"
    $Asr = "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    $Seg = "sherpa-onnx-pyannote-segmentation-3-0"
    New-Item -ItemType Directory -Force -Path @("$Out\models\$Asr", "$Out\models\$Seg", "$Out\models\campplus_split") | Out-Null
    Copy-Item "$M\silero_vad.int8.onnx" "$Out\models\"
    # speaker embedding: the split CAM++ (product default); the whole model only when the split is missing
    if (-not (Test-Path (Join-Path $M "campplus_split\campplus_trunk.onnx"))) {
        Copy-Item "$M\3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "$Out\models\"
    }
    foreach ($f in @("encoder-epoch-99-avg-1.int8.onnx", "decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.int8.onnx", "tokens.txt", "README.md")) {
        Copy-Item "$M\$Asr\$f" "$Out\models\$Asr\"
    }
    foreach ($f in @("model.onnx", "LICENSE", "README.md")) { Copy-Item "$M\$Seg\$f" "$Out\models\$Seg\" }
    # Phase 24 trunk embed (RTF); host CAM++ above remains the fallback.
    foreach ($f in @("campplus_trunk.onnx", "campplus_head.onnx")) {
        $src = Join-Path $M "campplus_split\$f"
        if (Test-Path $src) { Copy-Item $src "$Out\models\campplus_split\" }
    }
    # 正文化 (default on): Mozc-derived kana-kanji table.
    $tsv = Join-Path $M "seibunka\kana_kanji.tsv"
    $hostPy = if ($env:ASR_PYTHON) { $env:ASR_PYTHON } else { "python" }
    if (-not $NoFetch -and -not (Test-Path $tsv)) {
        Invoke-Native { & $hostPy (Join-Path $Root "scripts\fetch_text_assets.py") --models $M --only seibunka } "fetch_text_assets.py"
    }
    if (Test-Path $tsv) {
        New-Item -ItemType Directory -Force -Path "$Out\models\seibunka" | Out-Null
        # only what the engine reads (10.5 -> 7.1 MB), verified to load identically (docs/DOWNSIZING.md §6)
        $pruned = "$Out\models\seibunka\kana_kanji.tsv"
        Invoke-Native { & $hostPy (Join-Path $Root "scripts\prune_kana_kanji.py") $tsv $pruned } "prune_kana_kanji.py"
        Invoke-Native { & (Join-Path $Build "Release\kana_kanji_check.exe") $tsv $pruned "$Root\configs\seibunka_keep.tsv" } `
            "kana_kanji_check (the pruned table must load identically)"
        Copy-Item (Join-Path $M "seibunka\NOTICE") "$Out\models\seibunka\"
        Copy-Item (Join-Path $M "seibunka\NOTICE") "$Out\licenses\mozc_dictionary_oss.NOTICE.txt"
    } else {
        Write-Warning "kana-kanji table missing: 正文化 off in the package"
    }
}

$hostPy = if ($env:ASR_PYTHON) { $env:ASR_PYTHON } else { "python" }
if ($Flavor -eq "bench") {
    # Benchmark app (suite UI + Zipformer) + embeddable CPython runtime.
    # CC BY-NC suite samples are excluded; OpenVINO EP stays opt-in (unset).
    & "$PSScriptRoot\pack_bench_runtime.ps1" -Out $Out -Offline:$Offline
} else {
    # short redistributable fixtures for the smoke and a first run
    New-Item -ItemType Directory -Force -Path "$Out\testdata\fixtures" | Out-Null
    foreach ($wav in @("sample_16k.wav", "mic_clip_5s.wav")) {
        $p = Join-Path $Root "testdata\fixtures\$wav"
        if (Test-Path $p) { Copy-Item $p "$Out\testdata\fixtures\" }
    }
}
if ($Flavor -eq "python") {
    # the package source (python\sherpa_embed_asr, on sys.path of scripts\*.py) and its wheel
    New-Item -ItemType Directory -Force -Path "$Out\python" | Out-Null
    Copy-Item -Recurse "$Root\python\sherpa_embed_asr" "$Out\python\"
    Get-ChildItem -Recurse -Directory -Filter "__pycache__" "$Out\python" | Remove-Item -Recurse -Force
    Invoke-Native { & $hostPy -m pip wheel --no-deps -q "$Root\python" -w "$Out\python" } "pip wheel (sherpa_embed_asr)"
    if (Test-Path "$Root\python\build") { Remove-Item -Recurse -Force "$Root\python\build" }
}

# Encoder optimized once by the shipped onnxruntime (same outputs, engine start
# about 30 % shorter: docs/DOWNSIZING.md section 5). Replaces the original; on any
# failure the original stays. The smoke below loads what is shipped.
$enc = "$Out\models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\encoder-epoch-99-avg-1.int8.onnx"
if (-not $NoModels -and (Test-Path "$Out\bin\asr_optimize_model.exe") -and (Test-Path $enc)) {
    $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & "$Out\bin\asr_optimize_model.exe" $enc "$enc.opt" } finally { $ErrorActionPreference = $prevEap }
    if ($LASTEXITCODE -eq 0 -and (Test-Path "$enc.opt") -and ((Get-Item "$enc.opt").Length -gt 0)) {
        Move-Item -Force "$enc.opt" $enc
    } else {
        Remove-Item -Force "$enc.opt" -ErrorAction SilentlyContinue
        Write-Warning "encoder not optimized (kept as it is)"
    }
}

# The packed folder must run the C++ engine from bin\ (no repo, no PATH, no
# copied DLLs). bench: the embedded Python; python: the host Python on the
# packed package (scripts\smoke_engine.py puts python\ first); lib: the tool.
$env:SHERPA_EMBED_ASR_LIB = ""
$prevEnc = [Console]::OutputEncoding
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8  # smoke prints UTF-8 JSON
$prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
if ($Flavor -eq "lib") {
    try {
        Push-Location $env:SystemRoot  # outside the tree: the tool finds its install root by itself
        $smoke = if ($NoModels) { & "$Out\bin\asr_bundle_check.exe" } else {
            & "$Out\bin\asr_events_jsonl.exe" "$Out\testdata\fixtures\mic_clip_5s.wav" --options "emit_partials=0" 2>$null
        }
        $smokeRc = $LASTEXITCODE
    } finally { Pop-Location; $ErrorActionPreference = $prevEap }
    if ($smokeRc -eq 0 -and -not $NoModels -and -not ($smoke | Select-String '"type":"final"')) { $smokeRc = 1 }
} else {
    $smokePy = if ($Flavor -eq "bench") { "$Out\python\python.exe" } else { $hostPy }
    $smokeScript = if ($Flavor -eq "bench") { "$Out\benchmark\smoke_engine.py" } else { "$Out\scripts\smoke_engine.py" }
    # -I on the host Python: no user site / PYTHONPATH (an installed sherpa_embed_asr must not win)
    $smokeArgs = if ($Flavor -eq "bench") { @("-B") } else { @("-I", "-B") }
    $smokeArgs += @($smokeScript, "--root", $Out, "--engine", "native")
    if (Test-Path "$Out\models\seibunka\kana_kanji.tsv") { $smokeArgs += "--expect-seibunka"; $smokeArgs += "--expect-textcore" }
    if ($NoModels) { $smokeArgs += "--load-only" }
    try { $smoke = & $smokePy @smokeArgs; $smokeRc = $LASTEXITCODE } finally { $ErrorActionPreference = $prevEap }
}
[Console]::OutputEncoding = $prevEnc
Write-Host "engine smoke ($Flavor): $smoke"
if ($smokeRc -ne 0) { throw "engine smoke failed on the packed folder (exit $smokeRc): $smoke" }

# Manifest = install-root marker + integrity list.
$pv = (Select-String -Path "$Root\CMakeLists.txt" -Pattern 'project\(sherpa_embed_asr VERSION ([0-9.]+)').Matches[0].Groups[1].Value
$sufMatch = Select-String -Path "$Root\CMakeLists.txt" -Pattern 'VERSION_STRING="\$\{PROJECT_VERSION\}(-[a-z0-9]+)"'
$suf = if ($sufMatch) { $sufMatch.Matches[0].Groups[1].Value } else { "" }  # no suffix on a release
$version = "$pv$suf"
$files = Get-ChildItem -Recurse -File $Out | ForEach-Object {
    [ordered]@{
        path   = $_.FullName.Substring($Out.Length + 1).Replace('\', '/')
        bytes  = $_.Length
        sha256 = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLower()
    }
} | Sort-Object { $_.path }
[ordered]@{ name = "sherpa-embed-asr"; version = $version; flavor = $Flavor; models_included = (-not $NoModels); files = @($files) } |
    ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 "$Out\sherpa_embed_asr_manifest.json"

Write-Host "Distro staged at $Out"
Invoke-Native { & "$Out\bin\asr_bundle_check.exe" } "asr_bundle_check"
$zip = Join-Path (Split-Path -Parent $Out) "$Name-$version-windows-x64.zip"
if (Test-Path $zip) { Remove-Item $zip }
# Compress-Archive can silently omit large trees; ZipFile includes every file.
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $Out, $zip,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $true)
(Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower() + "  " + (Split-Path -Leaf $zip) | Set-Content -Encoding ASCII "$zip.sha256"
Write-Host "Archive: $zip"
