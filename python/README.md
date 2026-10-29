# Python harness (measurement only)

Not the product API. Install:

```bash
pip install -e .
python -m asr_sherpa_lfm.harness ../testdata/fixtures/sample_16k.wav --root ..
python -m asr_sherpa_lfm.compare_suite ../testdata/fixtures/sample_16k.wav --root .. --skip-suite
```
