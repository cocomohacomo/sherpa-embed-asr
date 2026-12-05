# C# wrapper (Phase 5)

P/Invoke surface for `sherpa_embed_asr.dll` / Windows DX.

## Build

```powershell
# Native DLL first (from repo root)
cmake -S . -B build -A x64
cmake --build build --config Release

# Managed
dotnet build csharp/SherpaEmbedAsr.sln -c Release
```

Copy `sherpa_embed_asr.dll` (and sherpa-onnx deps) next to `AsrDemo.exe`, or put
the Release output dir on `PATH`.

## API map

| C ABI | C# |
|-------|-----|
| `asr_engine_create` / `destroy` | `AsrEngine` (`IDisposable`) |
| `asr_engine_push_pcm` | `PushPcm` |
| `asr_engine_flush` / `reset` | `Flush` / `Reset` |
| `AsrEventCallback` | events: `Partial`, `Final`, `Polished`, `Metrics`, … |
| `asr_config_init_defaults` | `AsrEngineOptions.CreateDefaults()` |
| `asr_config_init_low_mem` | `AsrEngineOptions.CreateLowMem()` |
| `asr_polish_request` | `RequestPolish`（0.20.0 で退役: 常に失敗。外部 LLM は `llm_context`） |
| `asr_engine_export_settings` / `asr_engine_import_settings` | `ExportSettings` / `ImportSettings`（設定パック SEASET01） |
| `asr_engine_enroll_speaker` / `voiceprint_delete` / `voiceprint_reload` | `EnrollSpeaker` / `DeleteVoiceprint` / `ReloadVoiceprints` |
| `asr_voiceprint_db_*`（エンジン無しの声紋 DB） | `VoiceprintDb`（`List` / `Get` / `Enroll` / `EnrollFile` / `Delete` / `RemoveSample` / `Rename` / `SetActive`。docs/VOICEPRINT_DB.md） |

The provider is `cpu` (the only product provider; OpenVINO is not on the product path).
Use `--low-mem` / `CreateLowMem()` on ~3.8 GB laptops (`num_threads_asr=1`).

## Demo

```powershell
dotnet run --project csharp/AsrDemo -c Release -- `
  .\testdata\fixtures\sample_16k.wav --provider cpu --low-mem
```

## 設定ファイル

`AsrEngineOptions.ConfigPath = "configs/asr_diarization.json"` で、Python ハーネスと同じ設定ファイルを使える（`docs/CONFIG.md`）。`ExtraOptions` はファイルの値より優先される。
