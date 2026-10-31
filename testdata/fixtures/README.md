# Fixtures

| File | Role |
|------|------|
| `sample_16k.wav` | Short 1 s smoke clip |
| `mic_clip_5s.wav` | ~5 s mic clip (CER/RTF / live regression) |
| `multi_spk_synth_16k.wav` | Phase 7 synthetic 2-speaker (pitch + gap) |
| `multi_spk_synth_16k.rttm` | Reference RTTM for `der_eval` |
| `multi_spk_synth_16k.reference.json` | Suite-compatible `turns[]` |
| `ja_meeting_synth_16k.wav` | Phase 9 meeting-like 3-speaker synth |
| `ja_meeting_synth_16k.rttm` | Reference RTTM |
| `ja_meeting_synth_16k.reference.json` | Suite-compatible `turns[]` |

## Regenerate multi-speaker

```bash
C:/py311/python.exe scripts/make_multispeaker_fixture.py --root .
# Longer turns (tile source):
C:/py311/python.exe scripts/make_multispeaker_fixture.py --root . --repeats 2 --gap-sec 0.6

# Phase 9 meeting-like (3 speakers / 6 turns):
C:/py311/python.exe scripts/make_ja_meeting_synth_fixture.py --root .
```

## Real JA / suite samples (do not commit)

Suite checkout（例: `D:\DX\whisper-suite`）の `samples/multispk/` は
IngCrowd 由来・**CC BY-NC**。配布物・本 repo へのコピー禁止。

実会議 WAV+RTTM はユーザー提供（repo 外）。手順は
[docs/PHASE9_JA_MEETING_DER.md](../../docs/PHASE9_JA_MEETING_DER.md)。

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-suite'
C:\py311\python.exe scripts\suite_reference_to_rttm.py `
  --reference "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --out benchmark_out\suite_dialogue01.rttm --max-end 180
C:\py311\python.exe scripts\phase9_ja_meeting_der.py --root .
```

DER / 合算 RTF 手順は [docs/PHASE7_DIARIZATION.md](../../docs/PHASE7_DIARIZATION.md)。
