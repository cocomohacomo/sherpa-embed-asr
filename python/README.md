# Python harness (measurement only)

Not the product API. Install:

```bash
pip install -e .
pip install -e ".[cer]"   # online JSUT / CV-JA fetch
python -m asr_sherpa_lfm.harness ../testdata/fixtures/sample_16k.wav --root ..
python -m asr_sherpa_lfm.compare_suite ../testdata/fixtures/sample_16k.wav --root .. --skip-suite

# CER gate (suite normalize_for_cer; product CER < 0.1 / RTF ≤ 1.2)
python -m asr_sherpa_lfm.cer_eval --list-corpora
python -m asr_sherpa_lfm.cer_eval --corpus jsut_basic5000 --limit 20 --root .. --provider cpu
```

CER normalizer and EditOps mirror
[whisper-diarization-suite `text/cer.py`](https://github.com/cocomohacomo/whisper-diarization-suite).
Diarization is **unbounded** `spk_N` with soft_cap (do not copy suite hard N=3).
