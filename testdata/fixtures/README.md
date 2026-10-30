# Fixtures

| File | Role |
|------|------|
| `sample_16k.wav` | Short 1 s smoke clip |
| `mic_clip_5s.wav` | ~5 s mic clip (CER/RTF / live regression) |
| `multi_spk_synth_16k.wav` | Phase 7 synthetic 2-speaker (pitch-shifted halves) |
| `multi_spk_synth_16k.rttm` | Reference RTTM for `der_eval` |

Regenerate multi-speaker:

```bash
C:/py311/python.exe scripts/make_multispeaker_fixture.py --root .
```

Real JA dialogue / suite `samples/` (CC BY-NC) must **not** be committed here.
