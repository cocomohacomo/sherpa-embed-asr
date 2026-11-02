# Python harness (measurement only)

Not the product API. Install:

```bash
pip install -e .
pip install -e ".[cer]"   # online JSUT / CV-JA fetch
# Every evaluation: python -m sherpa_embed_asr.eval <command> (docs/EVAL.md)
python -m sherpa_embed_asr.eval rtf ../testdata/fixtures/sample_16k.wav --root ..
python -m sherpa_embed_asr.eval compare-suite ../testdata/fixtures/sample_16k.wav --root .. --skip-suite
python -m sherpa_embed_asr.host_info --asr-root ..

# Same WAV vs suite (set WHISPER_DIARIZATION_SUITE_ROOT or --suite-root)
python -m sherpa_embed_asr.eval compare-suite ../testdata/fixtures/sample_16k.wav \
  --root .. --provider openvino:configs/openvino-cpu.config \
  --suite-root "$WHISPER_DIARIZATION_SUITE_ROOT" --suite-asr-device GPU

# CER gate (suite normalize_for_cer; product CER < 0.1 / RTF ≤ 1.2)
python -m sherpa_embed_asr.eval cer --list-corpora
python -m sherpa_embed_asr.eval cer --corpus jsut_basic5000 --limit 20 --root .. --provider cpu
```

Windows one-shot: `..\scripts\windows\compare_vs_suite.ps1`.

CER normalizer and EditOps mirror
[whisper-diarization-suite `text/cer.py`](https://github.com/cocomohacomo/whisper-diarization-suite).
Diarization is **unbounded** `spk_N` with soft_cap (do not copy suite hard N=3).

Engine layout (`sherpa_embed_asr/pipeline/`, imported as `sherpa_embed_asr.pipeline`):
`config` (AsrHarnessConfig, diarizer choice) · `engine` (SimulateStreamingAsr: VAD,
partials, flush) · `decode` (recognizer calls) · `stages` (diarize → decode → emit) ·
`jobs` (parallel finalizer) · `commit` (early / turn / sentence commits) · `text`
(dictionary, hotwords, punctuation) · `ring` (PCM ring).
