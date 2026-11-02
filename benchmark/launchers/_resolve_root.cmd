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
set "SHERPA_EMBED_ASR_ROOT=%ASR_ROOT%"
set "WDS_INSTALL_ROOT=%ASR_ROOT%"
set "ASR_ZIPFORMER_MODEL_DIR=%ASR_ROOT%models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
set "ASR_VAD_MODEL=%ASR_ROOT%models\silero_vad.int8.onnx"
REM 話者分離はライブラリ既定 OFF。ON にするときだけ set ASR_ENABLE_DIARIZATION=1
set "OPENVINO_DISABLE_TELEMETRY=1"
REM Bundled embeddable Python first (distro), else python on PATH.
set "ASR_PY=python"
if exist "%ASR_ROOT%python\python.exe" set "ASR_PY=%ASR_ROOT%python\python.exe"
cd /d "%ASR_ROOT%"
REM OpenVINO ORT is opt-in only. Call env.bat yourself or set
REM SHERPA_ONNX_OPENVINO=1 before launch. Auto-calling env.bat mixed pip
REM OpenVINO 2026.x with NuGet OV EP 2025.x and raised entry-point dialogs.
if /I "%SHERPA_ONNX_OPENVINO%"=="1" (
  if exist "%ASR_ROOT%third_party\sherpa_openvino\env.bat" (
    call "%ASR_ROOT%third_party\sherpa_openvino\env.bat"
  )
)
exit /b 0
