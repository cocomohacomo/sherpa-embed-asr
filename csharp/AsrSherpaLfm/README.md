# C# wrapper (Phase 5 stub)

P/Invoke surface for `asr_sherpa_lfm.dll` / Windows DX.

Phase 1 ships headers + native library only. Bindings will map:

- `asr_engine_create` / `destroy`
- `asr_engine_push_pcm`
- `AsrEventCallback` → C# events (`Partial`, `Final`, `Metrics`)

OpenVINO remains the default provider string from `configs/asr_default.json`.
