#!/usr/bin/env python3
"""Make the speech fixtures of the tests from HTS synthetic voices.

No recording of a person is in the repository: every clip here is Open JTalk
speech of three voices (CC BY 3.0, credits in testdata/fixtures/README.md).

    apt-get install open-jtalk open-jtalk-mecab-naist-jdic hts-voice-nitech-jp-atr503-m001
    # mei_normal.htsvoice, takumi_normal.htsvoice: Voice/ of MMDAgent_Example-1.8
    #   https://sourceforge.net/projects/mmdagent/files/MMDAgent_Example/
    python scripts/make_synth_fixtures.py --voices <folder with the two files>

Writes testdata/fixtures/{ja_synth_5s,multi_spk_synth_16k,ja_meeting_synth_16k}.wav
(the last two with .rttm and .reference.json) and python/tests/data/head_drop_12s.wav.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.api import Resampler  # noqa: E402
from sherpa_embed_asr.audio_io import read_wav, write_wav  # noqa: E402

SR = 16000
DIC = "/var/lib/mecab/dic/open-jtalk/naist-jdic"
NITECH = "/usr/share/hts-voice/nitech-jp-atr503-m001/nitech_jp_atr503_m001.htsvoice"
PEAK = 0.35
NOISE = 2e-4  # a quiet room, not digital silence

# (speaker, text, pause after it in seconds)
CLIP = [("A", "本日の会議は、午後三時から第二会議室で行います。", 0.3)]
TWO = [
    ("A", "資料の準備はできていますか。来週の月曜日までに必要です。", 0.6),
    ("B", "はい、昨日までに全部まとめて、共有フォルダに入れてあります。", 0.6),
    ("A", "ありがとうございます。あとで確認します。", 0.3),
]
MEETING = [
    ("A", "それでは定例会議を始めます。最初に、先週の作業の報告をお願いします。", 0.7),
    ("B", "先週は新しい機能の設計を進めて、試験の計画を作りました。", 0.7),
    ("A", "わかりました。次に、予算の状況を教えてください。", 0.7),
    ("C", "予算は計画のとおりで、今月の残りは全体の三割ほどです。", 0.7),
    ("B", "試験の機材を一台追加したいので、あとで相談させてください。", 0.7),
    ("A", "では、その件は来週の会議で決めましょう。", 0.3),
]
# asr_head_gap_sec (docs/CER_TARGET.md): the decode of the long utterance loses its first phrase
HEAD_DROP = [
    ("B", "今日の予定を確認します。", 1.2),
    ("B", "点検のため停止中です。", 0.1),
    ("B", "それ以外の皆さんは揃っているので、午後の見学会を予定どおり始めていきましょう。", 1.0),
]


class Voices:
    def __init__(self, folder: Path) -> None:
        self.path = {"A": folder / "mei_normal.htsvoice", "B": folder / "takumi_normal.htsvoice", "C": Path(NITECH)}
        for p in self.path.values():
            if not p.is_file():
                raise SystemExit(f"voice missing: {p}")

    def say(self, spk: str, text: str) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "a.wav"
            subprocess.run(["open_jtalk", "-x", DIC, "-m", str(self.path[spk]), "-ow", str(out)],
                           input=text.encode("utf-8"), check=True)
            pcm, sr = read_wav(out)
        x = np.asarray(Resampler(sr, SR)(pcm) if sr != SR else pcm, dtype=np.float32)
        loud = np.flatnonzero(np.abs(x) > 0.01)
        x = x[max(0, loud[0] - 400): loud[-1] + 400]
        return x * (PEAK / float(np.abs(x).max()))


def build(voices: Voices, script: list[tuple[str, str, float]], lead: float = 0.3) -> tuple[np.ndarray, list[dict]]:
    parts = [np.zeros(int(lead * SR), np.float32)]
    turns, n = [], parts[0].size
    for spk, text, pause in script:
        x = voices.say(spk, text)
        turns.append({"start": round(n / SR, 3), "end": round((n + x.size) / SR, 3), "speaker": spk, "text": text})
        parts += [x, np.zeros(int(pause * SR), np.float32)]
        n += x.size + parts[-1].size
    pcm = np.concatenate(parts)
    return pcm + np.random.default_rng(0).normal(0.0, NOISE, pcm.size).astype(np.float32), turns


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--voices", type=Path, required=True, help="folder of mei_normal / takumi_normal .htsvoice")
    ap.add_argument("--out", type=Path, default=REPO, help="repository root to write into")
    a = ap.parse_args()
    voices = Voices(a.voices)
    fixtures = a.out / "testdata/fixtures"
    for path, script, reference in (
        (fixtures / "ja_synth_5s.wav", CLIP, False),
        (fixtures / "multi_spk_synth_16k.wav", TWO, True),
        (fixtures / "ja_meeting_synth_16k.wav", MEETING, True),
        (a.out / "python/tests/data/head_drop_12s.wav", HEAD_DROP, False),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm, turns = build(voices, script)
        write_wav(path, pcm, SR)
        print(f"{path.name}: {pcm.size / SR:.2f} s")
        if reference:
            path.with_suffix(".rttm").write_text("".join(
                f"SPEAKER {path.stem} 1 {t['start']:.3f} {t['end'] - t['start']:.3f} <NA> <NA> {t['speaker']} <NA> <NA>\n"
                for t in turns), encoding="utf-8")
            meta = {"kind": path.stem, "sample_rate": SR, "duration_sec": pcm.size / SR, "n_turns": len(turns),
                    "source": "scripts/make_synth_fixtures.py (Open JTalk, CC BY 3.0 voices)"}
            path.with_suffix("").with_suffix(".reference.json").write_text(
                json.dumps({"turns": turns, "meta": meta}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
