@echo off
REM asr-sherpa-lfm 配布セット: ベンチマーク（ウィンドウ版 → 無ければコンソール）
set "ASR_SHERPA_LFM_ROOT=%~dp0"
set "WDS_INSTALL_ROOT=%~dp0"
set "ASR_ZIPFORMER_MODEL_DIR=%~dp0models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
set "ASR_VAD_MODEL=%~dp0models\silero_vad.int8.onnx"
set "OPENVINO_DISABLE_TELEMETRY=1"
cd /d "%~dp0"
if exist "%~dp0python\python.exe" (
  "%~dp0python\python.exe" "%~dp0benchmark\asr_bench.py" %*
) else (
  python "%~dp0benchmark\asr_bench.py" %*
)
if errorlevel 1 pause
