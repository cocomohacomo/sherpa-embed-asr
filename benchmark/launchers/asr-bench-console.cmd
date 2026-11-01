@echo off
REM asr-sherpa-lfm: ベンチマーク（コンソール版）
setlocal EnableExtensions
call "%~dp0_resolve_root.cmd" || exit /b 1
set "ASR_SHERPA_LFM_ROOT=%ASR_ROOT%"
set "WDS_INSTALL_ROOT=%ASR_ROOT%"
set "ASR_ZIPFORMER_MODEL_DIR=%ASR_ROOT%models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
set "ASR_VAD_MODEL=%ASR_ROOT%models\silero_vad.int8.onnx"
if not defined ASR_ENABLE_DIARIZATION set "ASR_ENABLE_DIARIZATION=1"
set "OPENVINO_DISABLE_TELEMETRY=1"
cd /d "%ASR_ROOT%"
echo asr-sherpa-lfm benchmark --console  root=%ASR_ROOT%
if exist "%ASR_ROOT%python\python.exe" (
  "%ASR_ROOT%python\python.exe" "%ASR_ROOT%benchmark\asr_bench.py" --console %*
) else (
  python "%ASR_ROOT%benchmark\asr_bench.py" --console %*
)
set "EC=%ERRORLEVEL%"
if not "%EC%"=="0" (
  echo.
  echo [error] exit code %EC%
  pause
)
endlocal & exit /b %EC%
