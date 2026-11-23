# Build llama.cpp (C API: include\llama.h, lib\llama.lib, bin\llama.dll + ggml*.dll) for the
# context correction's LLM (llm-jp-3-150m, docs/LFM_ALTERNATIVES.md) into .cache\llama_sdk.
#
#   .\scripts\windows\build_llama_sdk.ps1 [-Tag b11998] [-Out .cache\llama_sdk] [-Force]
#
# Downloads the source of the pinned tag from GitHub and builds it with the same
# MSVC / CMake as the engine (shared libraries, no tools or tests, no OpenMP so no
# vcomp140.dll, AVX2 / FMA / F16C as the baseline). pack_distro.ps1 calls it when
# .cache\llama_sdk is missing. The header and the libraries must come from the same
# build (the engine is compiled against this llama.h).
param(
    [string]$Tag = "b11998",
    [string]$Out = "",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Out) { $Out = Join-Path $Root ".cache\llama_sdk" }
if ((Test-Path (Join-Path $Out "include\llama.h")) -and (Test-Path (Join-Path $Out "lib\llama.lib")) -and -not $Force) {
    Write-Host "present: $Out"
    exit 0
}
function Invoke-Native([scriptblock]$Block, [string]$What) {
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $Block } finally { $ErrorActionPreference = $old }
    if ($LASTEXITCODE -ne 0) { throw "$What failed ($LASTEXITCODE)" }
}
$Work = Join-Path $Root ".cache\llama_src"
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$Zip = Join-Path $Work "llama.cpp-$Tag.zip"
if (-not (Test-Path $Zip)) {
    $Url = "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$Tag.zip"
    Write-Host "GET $Url"
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) { Invoke-Native { & curl.exe -L --fail --retry 3 -o "$Zip.part" $Url } "download llama.cpp $Tag" }
    else { Invoke-WebRequest -Uri $Url -OutFile "$Zip.part" }
    Move-Item -Force "$Zip.part" $Zip
}
$Src = Join-Path $Work "llama.cpp-$Tag"
if (-not (Test-Path (Join-Path $Src "CMakeLists.txt"))) { Expand-Archive -Force -Path $Zip -DestinationPath $Work }
$Bld = Join-Path $Work "build-$Tag"
Invoke-Native { cmake -S $Src -B $Bld -A x64 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF `
    -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON } "cmake configure llama.cpp"
Invoke-Native { cmake --build $Bld --config Release --parallel } "cmake --build llama.cpp"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
Invoke-Native { cmake --install $Bld --config Release --prefix $Out } "cmake --install llama.cpp"
foreach ($f in @("include\llama.h", "lib\llama.lib", "bin\llama.dll")) {
    if (-not (Test-Path (Join-Path $Out $f))) { throw "llama.cpp SDK incomplete: $f missing in $Out" }
}
Write-Host "llama.cpp $Tag SDK: $Out"
