# Models (not vendored)

Run `scripts/fetch_models.sh` or `scripts/windows/fetch_models.ps1`.
Large ONNX / archives are gitignored — never commit them.

| File / dir | Role |
|------------|------|
| `silero_vad.int8.onnx` | Silero VAD |
| `sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/` | JA Zipformer INT8 (+ decoder fp32) |
| `diarization/` | community-1 segmentation + embedding (**opt-in**; not product default) |
| `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` | Embedding fallback (**opt-in**) |

## Fetch (Windows)

```powershell
# ASR + VAD (required)
.\scripts\windows\fetch_models.ps1

# + community-1 diarization (~27 MB; Phase 10 opt-in batch/experimental)
$env:ASR_FETCH_COMMUNITY1 = '1'
.\scripts\windows\fetch_models.ps1

# + 3dspeaker embedding fallback (~40 MB)
$env:ASR_FETCH_EMBEDDING = '1'
.\scripts\windows\fetch_models.ps1
```

## Fetch (Unix)

```bash
./scripts/fetch_models.sh
ASR_FETCH_COMMUNITY1=1 ./scripts/fetch_models.sh
ASR_FETCH_EMBEDDING=1 ./scripts/fetch_models.sh
```

Upstream ASR: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models  
Upstream embeddings: https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models  
community-1 ONNX: Hugging Face `altunenes/…` + `welcomyou/…` (CC BY 4.0) —
see `benchmark/licenses/community1.NOTICE.txt`.

Without community-1 ONNX, diarization falls back to embedding / fingerprint.
Notice: `benchmark/licenses/3dspeaker.NOTICE.txt`.
