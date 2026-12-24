# Fixtures

No recording of a person: the speech is synthetic (Open JTalk).

| File | Role |
|------|------|
| `sample_16k.wav` | 1 s 440 Hz tone (smoke: no speech) |
| `ja_synth_5s.wav` | one sentence, one voice (package smoke, live regression) |
| `multi_spk_synth_16k.wav` | 2 voices, 3 turns |
| `ja_meeting_synth_16k.wav` | meeting-like, 3 voices, 6 turns |
| `*.rttm` | reference for `der_eval` |
| `*.reference.json` | suite-compatible `turns[]` with the spoken text |
| `../../python/tests/data/head_drop_12s.wav` | a long utterance whose first phrase the plain decode loses |

Regenerate: `python scripts/make_synth_fixtures.py --voices <folder>` (the script names the packages).

## Voice credits (CC BY 3.0, https://creativecommons.org/licenses/by/3.0/)

- HTS Voice "Mei" and HTS Voice "Takumi", released by MMDAgent Project Team (http://www.mmdagent.jp/),
  Copyright (c) 2009-2018 Nagoya Institute of Technology, Department of Computer Science
- HTS Voice "NIT ATR503 M001", released by HTS Working Group (http://open-jtalk.sourceforge.net/),
  Copyright (c) 2003-2012 Nagoya Institute of Technology, Department of Computer Science;
  2003-2008 Tokyo Institute of Technology, Interdisciplinary Graduate School of Science and Engineering

Changes: the clips are speech synthesised with these voices, resampled to 16 kHz, levelled, joined with
pauses and a faint noise.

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
