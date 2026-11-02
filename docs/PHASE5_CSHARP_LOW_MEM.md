# Phase 5 — C# sample + low_mem + target-PC vs-suite

## Goals

1. **Full C# consumer** for Windows DX (`csharp/SherpaEmbedAsr` + `AsrDemo`)
2. **`low_mem` profile** for ~3.8 GB laptops (i5-10310U / UHD)
3. **Official numbers** from `scripts/windows/compare_vs_suite.ps1` on this host
   (cloud/VM figures do not count)

## C# surface

| Layer | Path |
|-------|------|
| Library | `csharp/SherpaEmbedAsr` — P/Invoke + `AsrEngine` events |
| Demo | `csharp/AsrDemo` — file WAV demo (`--low-mem`, `--polish`, `--provider`) |
| Native | `asr_config_init_low_mem` + existing `asr_*` / `asr_polish_*` |

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
dotnet build csharp/SherpaEmbedAsr.sln -c Release
# Place sherpa_embed_asr.dll next to AsrDemo.exe (or on PATH)
dotnet run --project csharp/AsrDemo -c Release -- `
  .\testdata\fixtures\sample_16k.wav --provider cpu --low-mem
```

## low_mem knobs

| Knob | Default | low_mem |
|------|---------|---------|
| `num_threads_asr` | 2 | **1** |
| `max_speech_sec` | 20 | **15** |
| `polish_level` | off | **off** (LLM stays lazy; RSS ceiling if enabled) |
| `emit_partials` (Python) | true | **false** |
| diarization `soft_cap` / `speaker_memory` | 32 / 50 | **8 / 8** |

- JSON: `configs/asr_low_mem.json`
- C ABI: `asr_config_init_low_mem`
- C#: `AsrEngineOptions.CreateLowMem()`
- Compare: `.\scripts\windows\compare_vs_suite.ps1 -LowMem`

## Official vs-suite / gates (this laptop)

Run on the target PC only:

```powershell
# ASR-only smoke (suite checkout optional)
.\scripts\windows\compare_vs_suite.ps1 -SkipSuite -LowMem

# Full same-machine row when suite is nearby
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-diarization-suite'
.\scripts\windows\compare_vs_suite.ps1 -CerEval -CerLimit 20
```

Artifacts under `benchmark_out\target_pc_compare\` (or `*_low_mem`).
Paste `compare.json` + `host_info.json` + `cer_*.json` for analysis.

### Gate snapshot (measured on this host)

| Metric | Value | Source |
|--------|-------|--------|
| CER (JSUT n=20, VAD+pad, no partial) | **0.057** | `benchmark_out/cer_jsut20_vadfix_nopartial.json` |
| RTF (default CER path) | **0.25** | same |
| Gates | CER & RTF **pass** | same |
| low_mem RTF (mic 5s, `asr_low_mem.json`, cpu) | **0.20–0.24** | `benchmark_out/target_pc_compare_low_mem/` |
| low_mem soft_cap | **8** | metrics `diarization_soft_cap` |

Suite row requires a local `whisper-diarization-suite` checkout; without it
`compare_vs_suite.ps1 -SkipSuite` still writes the sherpa-embed-asr row +
`host_info` under `benchmark_out/target_pc_compare[_low_mem]/`.
