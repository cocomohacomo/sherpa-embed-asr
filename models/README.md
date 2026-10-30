# Models (not vendored)

Run `scripts/fetch_models.sh` or `scripts/windows/fetch_models.ps1`.

| File / dir | Role |
|------------|------|
| `silero_vad.int8.onnx` | Silero VAD |
| `sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/` | JA Zipformer INT8 (+ decoder fp32) |
| `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` | Speaker embedding (Phase 3; override `ASR_EMB_URL`) |

Upstream ASR: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models  
Upstream embeddings: https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models
