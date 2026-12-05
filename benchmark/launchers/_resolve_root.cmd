@echo off
REM Resolve ASR_ROOT for distro root, repo root, or benchmark\launchers\,
REM then set the shared benchmark environment (model paths, ASR_PY) and
REM cd to the root. Caller (inside setlocal): call "%~dp0_resolve_root.cmd"
set "ASR_ROOT="
set "_HERE=%~dp0"

if exist "%_HERE%benchmark\asr_bench.py" (
  rem Distro / repo root (cmd copied next to benchmark\)
  for %%I in ("%_HERE%.") do set "ASR_ROOT=%%~fI\"
  goto :_ok
)
if exist "%_HERE%asr_bench.py" (
  rem cmd lives in benchmark\
  for %%I in ("%_HERE%..") do set "ASR_ROOT=%%~fI\"
  goto :_ok
)
if exist "%_HERE%..\asr_bench.py" (
  rem cmd lives in benchmark\launchers\
  for %%I in ("%_HERE%..\..") do set "ASR_ROOT=%%~fI\"
  goto :_ok
)

echo [error] Cannot locate benchmark\asr_bench.py from "%_HERE%"
echo         Put this launcher at distro root, or keep it under benchmark\launchers\.
pause
exit /b 1

:_ok
if not exist "%ASR_ROOT%benchmark\asr_bench.py" (
  echo [error] Missing "%ASR_ROOT%benchmark\asr_bench.py"
  pause
  exit /b 1
)
REM onnxruntime.dll needs the Microsoft Visual C++ 2015-2022 runtime (x64): next to it in
REM bin\ (packed on Windows with Visual Studio) or installed. A package packed without
REM Visual Studio (e.g. the Linux cross pack) does not carry it: send the user to Microsoft.
if exist "%ASR_ROOT%bin\msvcp140_1.dll" if exist "%ASR_ROOT%bin\vcruntime140_1.dll" goto :_vc_ok
if exist "%SystemRoot%\System32\msvcp140_1.dll" if exist "%SystemRoot%\System32\vcruntime140_1.dll" goto :_vc_ok
echo [error] The Microsoft Visual C++ Redistributable (x64) is not installed.
echo         Install it from Microsoft, then start this again:
echo           https://aka.ms/vs/17/release/vc_redist.x64.exe
echo         (or: winget install Microsoft.VCRedist.2015+.x64)
choice /c YN /m "Open the download now"
if errorlevel 2 exit /b 1
start "" "https://aka.ms/vs/17/release/vc_redist.x64.exe"
exit /b 1
:_vc_ok
set "SHERPA_EMBED_ASR_ROOT=%ASR_ROOT%"
set "WDS_INSTALL_ROOT=%ASR_ROOT%"
set "ASR_ZIPFORMER_MODEL_DIR=%ASR_ROOT%models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
set "ASR_VAD_MODEL=%ASR_ROOT%models\silero_vad.int8.onnx"
REM 話者分離はライブラリ既定 OFF。ON にするときだけ set ASR_ENABLE_DIARIZATION=1
REM Bundled embeddable Python first (distro), else python on PATH.
set "ASR_PY=python"
if exist "%ASR_ROOT%python\python.exe" set "ASR_PY=%ASR_ROOT%python\python.exe"
cd /d "%ASR_ROOT%"
exit /b 0
