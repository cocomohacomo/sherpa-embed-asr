#!/usr/bin/env python3
"""Segmentation models on simulated Japanese talk with overlaps.

10 s windows of 2-3 voices from <speaker>/*.wav: turns that start before the
last one ends or after a pause, and short backchannels laid over a turn.
Frame scores, with the best naming of the model's local speakers:

  err      missed + false + confused speaker frames / reference speaker frames
  miss, false alarm, confusion: its parts
  overlap  precision / recall / F1 of "two voices at once"
  short    recall of the frames of the overlaid short voices

    python scripts/distill/evaluate_segmentation.py --speakers .cache/eval/jvs_spk \\
        --model old=models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx --model new=...
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, read_audio  # noqa: E402

WIN = 10 * SR
SHIFT, SIZE = 270, 991
SETS = ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2))  # segmentation-3.0's powerset


def trim(x: np.ndarray) -> np.ndarray:
    e = np.convolve(x.astype(np.float64) ** 2, np.ones(160) / 160, "same")
    i = np.where(e > 1e-5)[0]
    return x[i[0]: i[-1] + 1] if i.size else x


def voiced(x: np.ndarray) -> np.ndarray:
    """Where the clip is speech: pauses of 0.3 s or more are not."""
    e = np.convolve(x.astype(np.float64) ** 2, np.ones(320) / 320, "same") > 1e-5
    on = e.copy()
    i = 0
    while i < len(e):
        if not e[i]:
            j = i
            while j < len(e) and not e[j]:
                j += 1
            on[i:j] = j - i < 0.3 * SR
            i = j
        else:
            i += 1
    return on


def window(rng, spk: dict, clips: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    names = list(rng.choice(sorted(spk), int(rng.integers(2, 4)), replace=False))
    x = np.zeros(WIN, np.float32)
    act = np.zeros((3, WIN), bool)
    short = np.zeros((3, WIN), bool)
    gain = {n: 10 ** (rng.uniform(-6, 0) / 20) for n in names}

    def put(who: int, a: np.ndarray, at: int, brief: bool) -> None:
        a = a[: max(0, WIN - at)]
        if len(a) < 400:
            return
        on = voiced(a)
        x[at: at + len(a)] += gain[names[who]] * a
        act[who, at: at + len(a)] |= on
        if brief:
            short[who, at: at + len(a)] |= on

    t, prev = int(rng.uniform(0, 0.8) * SR), -1
    while t < WIN:
        who = int(rng.choice([i for i in range(len(names)) if i != prev]))
        a = clips[rng.choice(spk[names[who]])]
        n = min(len(a), int(rng.uniform(1.0, 5.0) * SR))
        s = int(rng.integers(0, len(a) - n + 1))
        put(who, a[s: s + n], t, False)
        if n > 2 * SR and rng.random() < 0.5:  # a short voice over the turn
            o = int(rng.choice([i for i in range(len(names)) if i != who]))
            b = clips[rng.choice(spk[names[o]])]
            m = int(rng.uniform(0.3, 0.9) * SR)
            q = int(rng.integers(0, max(1, len(b) - m)))
            put(o, b[q: q + m], t + int(rng.uniform(0.3, n / SR - 1.0) * SR), True)
        t += n + int(rng.uniform(-1.0, 0.8) * SR)
        t = max(t, 0)
        prev = who
    snr = rng.uniform(10, 35)
    p = float(np.mean(x ** 2)) + 1e-9
    x += (np.sqrt(p / 10 ** (snr / 10)) * rng.standard_normal(WIN)).astype(np.float32)
    return x / max(1.0, float(np.abs(x).max())), act, short


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, help="name=path")
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import onnxruntime as ort

    clips: dict[str, np.ndarray] = {}
    spk: dict[str, list[str]] = {}
    for d in sorted(q for q in a.speakers.iterdir() if q.is_dir()):
        for w in sorted(d.glob("*.wav")):
            c = trim(read_audio(w))
            if len(c) >= SR:
                clips[str(w)] = 0.1 * c / (np.sqrt(np.mean(c ** 2)) + 1e-9)
                spk.setdefault(d.name, []).append(str(w))
    rng = np.random.default_rng(a.seed)
    data = [window(rng, spk, clips) for _ in range(a.windows)]
    out = {}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    for spec in a.model:
        name, path = spec.split("=", 1)
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = s.get_inputs()[0].name
        ref = miss = fa = conf = tp = op = on = sh = shn = 0
        for x, act, short in data:
            y = s.run(None, {inp: x[None, None]})[0][0].argmax(-1)
            c = np.minimum(np.arange(len(y)) * SHIFT + SIZE // 2, WIN - 1)
            r, b = act[:, c], short[:, c]
            h = np.zeros((3, len(y)), bool)
            for k, who in enumerate(SETS):
                for i in who:
                    h[i] |= y == k
            h = max((h[list(p)] for p in itertools.permutations(range(3))), key=lambda z: int((z & r).sum()))
            nr, nh, ok = r.sum(0), h.sum(0), (r & h).sum(0)
            ref += int(nr.sum())
            miss += int(np.maximum(nr - nh, 0).sum())
            fa += int(np.maximum(nh - nr, 0).sum())
            conf += int((np.minimum(nr, nh) - ok).sum())
            tp += int(((nr > 1) & (nh > 1)).sum())
            op += int((nh > 1).sum())
            on += int((nr > 1).sum())
            sh += int((b & h).sum())
            shn += int(b.sum())
        pr, rc = tp / max(1, op), tp / max(1, on)
        out[name] = {"err": (miss + fa + conf) / ref, "miss": miss / ref, "fa": fa / ref, "conf": conf / ref,
                     "ov_p": pr, "ov_r": rc, "ov_f1": 2 * pr * rc / max(1e-9, pr + rc), "short": sh / max(1, shn)}
        print(name, " ".join(f"{k} {v:.3f}" for k, v in out[name].items()), flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
