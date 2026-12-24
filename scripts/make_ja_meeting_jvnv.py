#!/usr/bin/env python3
"""Japanese meeting-like eval set from JVNV (4 real speakers, CC BY-SA 4.0).

Phase 17. Turns of 3–4 JVNV speakers alternate with 0.12–0.9 s gaps (most
below VAD min_silence, like real turn-taking), so DER, finalization latency
and *speaker-attributed* CER can be measured on Japanese speech.

Input: a manifest JSON list of {wav (16 kHz mono), spk, text, ok} — built
from the JVNV corpus (e.g. the asahi417/jvnv-emotional-speech-corpus mirror,
transcripts from litagin/jvnv_corpus_v1_no_nv). Output per file:
``meetNN.wav``, ``meetNN.rttm`` and ``meetNN.json`` (turns with text).
Audio stays outside git (CC BY-SA; regenerate locally).

    python scripts/make_ja_meeting_jvnv.py --files 10          # .cache/eval/jvnv → .cache/eval/ja_meet
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sherpa_embed_asr.der_eval import _read_wav_f32  # noqa: E402

SR = 16000
EVAL_DATA = Path(__file__).resolve().parents[1] / ".cache" / "eval"  # not /tmp (gitignored)


def _trim(a: np.ndarray) -> np.ndarray:
    e = np.convolve(a.astype(np.float64) ** 2, np.ones(160) / 160, "same")
    idx = np.where(e > 1e-5)[0]
    return a[max(0, idx[0] - 400) : idx[-1] + 400] if idx.size else a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(EVAL_DATA / "jvnv" / "manifest.json"))
    ap.add_argument("--out-dir", default=str(EVAL_DATA / "ja_meet"))
    ap.add_argument("--files", type=int, default=10)
    ap.add_argument("--gap-min", type=float, default=0.12)
    ap.add_argument("--gap-max", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--short-opening", action="store_true",
                    help="the first turn is 0.7-1.6 s of a clip: an uncertain voice opens the meeting")
    ap.add_argument("--turns", type=int, default=0, help="turns per file (0 = all clips shared out)")
    ap.add_argument("--speakers", type=int, default=0, help="voices per file (0 = 4 and 3 in turn)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    clips = [m for m in json.loads(Path(args.manifest).read_text(encoding="utf-8")) if m.get("ok", True)]
    by_spk: dict[str, list[dict]] = {}
    for m in clips:
        by_spk.setdefault(m["spk"], []).append(m)
    for v in by_spk.values():
        rng.shuffle(v)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_file = args.turns or max(4, len(clips) // args.files)
    for f in range(args.files):
        spks = sorted(by_spk)
        if args.speakers:
            spks = [spks[(f + i) % len(spks)] for i in range(args.speakers)]
        elif f % 2:  # odd files: 3 speakers
            spks = rng.sample(spks, 3)
        pcm = [np.zeros(int(0.5 * SR), np.float32)]
        t = 0.5
        turns = []
        prev = None
        for n in range(per_file):
            choices = [s for s in spks if (s != prev or len(spks) == 1) and by_spk[s]]
            if not choices:
                break
            spk = rng.choice(choices)
            m = by_spk[spk].pop()
            wav = Path(m["wav"])
            if not wav.is_absolute() and not wav.is_file():  # relative to the manifest
                wav = Path(args.manifest).parent / wav
            a = _trim(_read_wav_f32(wav)[0])
            text = m["text"]
            short = args.short_opening and n == 0
            if short:
                a, text = a[: int(rng.uniform(0.7, 1.6) * SR)], ""  # the words of the cut are unknown
            turns.append({"start": round(t, 3), "end": round(t + a.size / SR, 3), "spk": spk, "text": text})
            pcm.append(a)
            t += a.size / SR
            gap = 0.7 if short else rng.uniform(args.gap_min, args.gap_max)
            pcm.append(np.zeros(int(gap * SR), np.float32))
            t += int(gap * SR) / SR
            prev = None if short else spk  # the same voice or another goes on
        pcm.append(np.zeros(SR, np.float32))
        x = np.concatenate(pcm)
        name = f"meet{f:02d}"
        with wave.open(str(out / f"{name}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        with open(out / f"{name}.rttm", "w", encoding="utf-8") as fh:
            for tr in turns:
                fh.write(f"SPEAKER {name} 1 {tr['start']:.3f} {tr['end'] - tr['start']:.3f} <NA> <NA> {tr['spk']} <NA> <NA>\n")
        (out / f"{name}.json").write_text(json.dumps(turns, ensure_ascii=False, indent=0), encoding="utf-8")
        print(name, f"{x.size / SR:.1f}s", len(turns), "turns", sorted({tr['spk'] for tr in turns}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
