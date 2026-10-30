@echo off
REM Resolve ASR_ROOT for distro root, repo root, or benchmark\launchers\.
REM Caller: call "%~dp0_resolve_root.cmd"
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
REM OpenVINO ORT is opt-in only. Call env.bat yourself or set
REM SHERPA_ONNX_OPENVINO=1 before launch. Auto-calling env.bat mixed pip
REM OpenVINO 2026.x with NuGet OV EP 2025.x and raised entry-point dialogs.
if /I "%SHERPA_ONNX_OPENVINO%"=="1" (
  if exist "%ASR_ROOT%third_party\sherpa_openvino\env.bat" (
    call "%ASR_ROOT%third_party\sherpa_openvino\env.bat"
  )
)
exit /b 0
