# Windows DX path — `D:\DX\asr-sherpa-lfm`

## Layout

Mirror this repository under `D:\DX\asr-sherpa-lfm`. GitHub product name target: **asr-sherpa-lfm** (current remote may still be `ASR-sherpa-onnx_LFM2.5` / zipformer until rename).

## Quick start

```powershell
cd D:\DX\asr-sherpa-lfm
git pull   # need Phase 2 on main (CER + diarization)
.\scripts\windows\fetch_models.ps1
python -m pip install -e .\python
python -m pip install -e ".\python[cer]"
.\benchmark\run_benchmark.ps1 -Wav .\testdata\fixtures\sample_16k.wav
.\scripts\windows\pack_distro.ps1
```

## Same-machine vs whisper-diarization-suite

Set the suite checkout (often nearby under `D:\DX\`):

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-diarization-suite'
cd D:\DX\asr-sherpa-lfm
.\scripts\windows\compare_vs_suite.ps1 `
  -Wav .\testdata\fixtures\sample_16k.wav `
  -Provider 'openvino:configs\openvino-gpu.config' `
  -SuiteAsrDevice GPU `
  -CerEval -CerLimit 20
```

Artifacts land in `benchmark_out\target_pc_compare\` (`compare.json`, `host_info.json`, `cer_*.json`, `report.html`).  
Cloud/VM numbers are **not** a substitute for this host — only results from this laptop count for RTF ≤ 1.2 / CER < 0.1 gates.

Eval corpora (JSUT / CV-JA) alone:

```powershell
.\scripts\windows\fetch_eval_data.ps1 -Limit 50 -Corpus jsut_basic5000
```

## Native DLL for C#

1. Build sherpa-onnx (OpenVINO EP preferred) and set `SHERPA_ONNX_ROOT`.
2. `cmake -S . -B build -A x64 && cmake --build build --config Release`
3. P/Invoke `asr_sherpa_lfm.dll` via `csharp/AsrSherpaLfm` (stub in Phase 1).

## Capture note

WASAPI shared 16 kHz mono is preferred for mic capture (Phase 1 ships file/PCM push; mic demo follows with PortAudio/WASAPI).
