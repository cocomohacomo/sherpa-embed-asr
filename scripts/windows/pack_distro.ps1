# Build a self-contained, offline Windows distribution of the C ABI library.
#
#   $env:SHERPA_ONNX_ROOT = 'C:\sherpa-onnx'   # include\sherpa-onnx\c-api\c-api.h + lib\*.dll/*.lib
#   .\scripts\windows\pack_distro.ps1 [-NoModels] [-Out dist\asr-sherpa-lfm]
#
# Mirrors scripts/pack_distro.sh. Result needs no Python, no PATH edits and
# no network: asr_sherpa_lfm.dll, sherpa-onnx-c-api.dll, onnxruntime.dll
# and the VC++ runtime DLLs sit together in bin\ (first-load-wins is then
# always our copy — the suite's msvcp140 / onnxruntime clash cannot occur).
param(
    [switch]$NoModels,
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Out) { $Out = Join-Path $Root "dist\asr-sherpa-lfm" }
if (-not $env:SHERPA_ONNX_ROOT) { throw "Set SHERPA_ONNX_ROOT to the sherpa-onnx C API folder" }

$Build = Join-Path $Root "build-dist"
cmake -S $Root -B $Build -DCMAKE_BUILD_TYPE=Release | Out-Null
cmake --build $Build --config Release --parallel | Out-Null
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
cmake --install $Build --config Release --prefix $Out | Out-Null
if (Test-Path "$Out\share") { Remove-Item -Recurse -Force "$Out\share" }

# VC++ runtime next to the DLLs (embed hosts may not have the redistributable).
foreach ($dll in @("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll")) {
    $src = Join-Path $env:SystemRoot "System32\$dll"
    if (Test-Path $src) { Copy-Item $src "$Out\bin\" }
}

New-Item -ItemType Directory -Force -Path @("$Out\configs", "$Out\licenses", "$Out\csharp", "$Out\docs") | Out-Null
Copy-Item "$Root\configs\*.json", "$Root\configs\*.config", "$Root\configs\punct_ja_cv.tsv", "$Root\configs\punct_ja_conv.bin" "$Out\configs\"
Copy-Item -Recurse "$Root\benchmark\licenses\*" "$Out\licenses\"
Copy-Item -Recurse "$Root\csharp\AsrSherpaLfm" "$Out\csharp\"
Copy-Item "$Root\README.md", "$Root\docs\QUICKSTART.md" "$Out\"
Get-ChildItem "$Root\docs\PHASE1[2-9]*.md" -ErrorAction SilentlyContinue | Copy-Item -Destination "$Out\docs\"

if (-not $NoModels) {
    $M = Join-Path $Root "models"
    $Asr = "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    $Seg = "sherpa-onnx-pyannote-segmentation-3-0"
    New-Item -ItemType Directory -Force -Path @("$Out\models\$Asr", "$Out\models\$Seg") | Out-Null
    Copy-Item "$M\silero_vad.int8.onnx", "$M\3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "$Out\models\"
    foreach ($f in @("encoder-epoch-99-avg-1.int8.onnx", "decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.int8.onnx", "tokens.txt", "README.md")) {
        Copy-Item "$M\$Asr\$f" "$Out\models\$Asr\"
    }
    foreach ($f in @("model.onnx", "LICENSE", "README.md")) { Copy-Item "$M\$Seg\$f" "$Out\models\$Seg\" }
}

# Manifest = install-root marker + integrity list.
$pv = (Select-String -Path "$Root\CMakeLists.txt" -Pattern 'project\(asr_sherpa_lfm VERSION ([0-9.]+)').Matches[0].Groups[1].Value
$suf = (Select-String -Path "$Root\CMakeLists.txt" -Pattern 'VERSION_STRING="\$\{PROJECT_VERSION\}(-[a-z0-9]+)"').Matches[0].Groups[1].Value
$version = "$pv$suf"
$files = Get-ChildItem -Recurse -File $Out | ForEach-Object {
    [ordered]@{
        path   = $_.FullName.Substring($Out.Length + 1).Replace('\', '/')
        bytes  = $_.Length
        sha256 = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLower()
    }
} | Sort-Object { $_.path }
[ordered]@{ name = "asr-sherpa-lfm"; version = $version; models_included = (-not $NoModels); files = @($files) } |
    ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 "$Out\asr_sherpa_lfm_manifest.json"

Write-Host "Distro staged at $Out"
& "$Out\bin\asr_bundle_check.exe"
$zip = Join-Path (Split-Path -Parent $Out) "asr-sherpa-lfm-$version-windows-x64.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path $Out -DestinationPath $zip
(Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower() + "  " + (Split-Path -Leaf $zip) | Set-Content -Encoding ASCII "$zip.sha256"
Write-Host "Archive: $zip"
