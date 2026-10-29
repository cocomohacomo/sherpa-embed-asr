# Windows DX path — `D:\DX\asr-sherpa-lfm`

## Layout

Mirror this repository under `D:\DX\asr-sherpa-lfm`. GitHub product name target: **asr-sherpa-lfm** (current remote may still be `ASR-sherpa-onnx_zipformer` until rename).

## Quick start

```powershell
cd D:\DX\asr-sherpa-lfm
.\scripts\windows\fetch_models.ps1
python -m pip install -e .\python
.\benchmark\run_benchmark.ps1 -Wav .\testdata\fixtures\sample_16k.wav
.\scripts\windows\pack_distro.ps1
```

## Native DLL for C#

1. Build sherpa-onnx (OpenVINO EP preferred) and set `SHERPA_ONNX_ROOT`.
2. `cmake -S . -B build -A x64 && cmake --build build --config Release`
3. P/Invoke `asr_sherpa_lfm.dll` via `csharp/AsrSherpaLfm` (stub in Phase 1).

## Capture note

WASAPI shared 16 kHz mono is preferred for mic capture (Phase 1 ships file/PCM push; mic demo follows with PortAudio/WASAPI).
