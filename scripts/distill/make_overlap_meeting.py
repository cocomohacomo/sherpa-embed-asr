#!/usr/bin/env python3
"""Meetings with voices over one another, for eval_native_meeting.py.

scripts/make_ja_meeting_jvnv.py leaves a pause between turns, so the
segmentation model (overlap, backchannels) hardly shows there. Here turns may
start before the last one ends and short voices are laid over long turns.
Speakers come from <speaker>/*.wav (scripts/prepare_jvs_spk.py); no text.

    python scripts/distill/make_overlap_meeting.py --speakers .cache/eval/jvs_spk --out .cache/eval/overlap
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, read_audio  # noqa: E402
from evaluate_segmentation import trim  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--files", type=int, default=10)
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    names = sorted(d.name for d in a.speakers.iterdir() if d.is_dir())
    a.out.mkdir(parents=True, exist_ok=True)
    for f in range(a.files):
        who = [str(q) for q in rng.choice(names, 2 + f % 3, replace=False)]
        clips = {w: [trim(read_audio(p)) for p in sorted((a.speakers / w).glob("*.wav"))] for w in who}
        clips = {w: [0.07 * c / (np.sqrt(np.mean(c ** 2)) + 1e-9) for c in v if len(c) > SR] for w, v in clips.items()}
        turns, put, t, prev = [], [], 0.5, None
        for _ in range(a.turns):
            w = str(rng.choice([q for q in who if q != prev]))
            c = clips[w][int(rng.integers(len(clips[w])))]
            put.append((t, c))
            turns.append((t, t + len(c) / SR, w))
            if len(c) > 3 * SR and rng.random() < 0.5:  # a short voice over it
                o = str(rng.choice([q for q in who if q != w]))
                b = clips[o][int(rng.integers(len(clips[o])))][: int(rng.uniform(0.4, 1.0) * SR)]
                s = t + rng.uniform(0.8, len(c) / SR - 1.5)
                put.append((s, b))
                turns.append((s, s + len(b) / SR, o))
            t += len(c) / SR + rng.uniform(-1.5, 0.7)
            prev = w
        x = np.zeros(int((max(e for _, e, _ in turns) + 1) * SR), np.float32)
        for s, c in put:
            i = int(s * SR)
            x[i: i + len(c)] += c
        x += 5e-4 * rng.standard_normal(len(x)).astype(np.float32)
        turns.sort()
        stem = a.out / f"meet{f:02d}"
        with wave.open(str(stem.with_suffix(".wav")), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        stem.with_suffix(".rttm").write_text("".join(
            f"SPEAKER {stem.name} 1 {s:.3f} {e - s:.3f} <NA> <NA> {w} <NA> <NA>\n" for s, e, w in turns), encoding="utf-8")
        stem.with_suffix(".json").write_text(json.dumps(
            [{"start": s, "end": e, "spk": w, "text": ""} for s, e, w in turns]), encoding="utf-8")
        print(stem.name, f"{len(x) / SR:.0f} s, {len(who)} voices")
    return 0


if __name__ == "__main__":
    sys.exit(main())
