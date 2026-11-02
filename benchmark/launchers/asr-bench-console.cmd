@echo off
REM sherpa-embed-asr: ベンチマーク（コンソール版）
setlocal EnableExtensions
call "%~dp0_resolve_root.cmd" || exit /b 1
echo sherpa-embed-asr benchmark --console  root=%ASR_ROOT%
"%ASR_PY%" "%ASR_ROOT%benchmark\asr_bench.py" --console %*
set "EC=%ERRORLEVEL%"
if not "%EC%"=="0" (
  echo.
  echo [error] exit code %EC%
  pause
)
endlocal & exit /b %EC%
