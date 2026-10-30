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

# Suite UI ベンチ（ダブルクリック可）
.\ベンチマーク起動.cmd
# または .\asr-bench-web.cmd / .\asr-bench-console.cmd / .\asr-bench.cmd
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

## OpenVINO ORT (Python) + sherpa-onnx

```powershell
# (A) Python ORT EP only — host_info / suite tools (does NOT fix sherpa Zipformer)
.\scripts\windows\setup_openvino_ort.ps1
python -m asr_sherpa_lfm.host_info   # openvino_ep_available should be true

# (B) Product Zipformer on OpenVINO — rebuild sherpa against Intel OV ORT NuGet
.\scripts\windows\build_sherpa_openvino.ps1
# → third_party/sherpa_openvino/ready.json ; then restart ベンチマーク起動.cmd
```

詳細: [SHERPA_OPENVINO.md](SHERPA_OPENVINO.md)

- `onnxruntime-openvino` enables **Python** `OpenVINOExecutionProvider` (host_info / suite-adjacent tooling).
- **pip `sherpa-onnx` is CPU-only** until (B). After rebuild, launchers set `SHERPA_ONNX_OPENVINO=1`.
- Do not swap sherpa’s DLL with the pip OV ORT DLL (ABI / version mismatch; sherpa often ships ORT 1.28 vs OV EP 1.24).

## Native DLL for C# (Phase 5)

1. Build sherpa-onnx (OpenVINO EP preferred) and set `SHERPA_ONNX_ROOT`.
2. `cmake -S . -B build -A x64 && cmake --build build --config Release`
3. `dotnet build csharp/AsrSherpaLfm.sln -c Release`
4. Run `AsrDemo` with DLL on PATH / beside the exe:

```powershell
dotnet run --project csharp/AsrDemo -c Release -- `
  .\testdata\fixtures\sample_16k.wav --provider cpu --low-mem
```

See [PHASE5_CSHARP_LOW_MEM.md](PHASE5_CSHARP_LOW_MEM.md). Low-mem compare:

```powershell
.\scripts\windows\compare_vs_suite.ps1 -LowMem -SkipSuite
```

## Capture note

WASAPI shared 16 kHz mono is preferred for mic capture (Phase 1 ships file/PCM push; mic demo follows with PortAudio/WASAPI).
