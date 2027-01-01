# Models (not vendored)

Run `scripts/fetch_models.sh` or `scripts/windows/fetch_models.ps1`.
Large ONNX / archives are gitignored — never commit them.

| File / dir | Role |
|------------|------|
| `silero_vad.int8.onnx` | Silero VAD |
| `sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/` | JA Zipformer INT8 (+ decoder fp32) |
| `campplus_ja_k2.onnx` | Speaker embedding (diarization, voiceprints): CAM++ trained further on Japanese speech |
| `3dspeaker_speech_campplus_sv_zh-cn_16k-common.int8.onnx` | Opt-in INT8 CAM++ (Phase 21 P4; `scripts/quantize_campplus_int8.py`) |
| `campplus_split/campplus_{trunk,head}.onnx` | The same model split, the engine's default (from `scripts/split_campplus_trunk.py`) |
| `sherpa-onnx-pyannote-segmentation-3-0/` | Overlap / aizuchi (segmentation-3.0) |

## Fetch (Windows)

```powershell
# ASR + VAD (required)
.\scripts\windows\fetch_models.ps1

# + speaker embedding (~28 MB)
$env:ASR_FETCH_EMBEDDING = '1'
.\scripts\windows\fetch_models.ps1
```

## Fetch (Unix)

```bash
./scripts/fetch_models.sh
ASR_FETCH_EMBEDDING=1 ./scripts/fetch_models.sh
```

Upstream ASR: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models  
Speaker embedding: https://github.com/cocomohacomo/sherpa-embed-asr/releases/tag/speaker-model-campplus-ja-k2  
Upstream embeddings: https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models  
Without the embedding model, diarization falls back to a band-energy fingerprint.
Notice: `licenses/3dspeaker.NOTICE.txt`.
