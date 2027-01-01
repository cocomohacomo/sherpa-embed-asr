#!/usr/bin/env python3
"""Voiceprint calibration (``voiceprint_calibration``) for a new speaker model.

The engine turns the cosine between a piece and an enrolled voice into a
log-likelihood ratio: b0*s + b1*s*log(dur) + b2*log(dur) + b3. Another model
has other cosines, so the same numbers mean another degree of caution. Two
candidates are written:

* ``match``: as cautious as the shipped model with ``--beta`` (least squares,
  per piece length, on the 99th percentile of the other voices and the median
  of the own voice)
* ``fit``: balanced logistic regression on the new model's own scores

Use voices that are in no evaluation meeting (make_jvs_meetings.py --voices).

    python scripts/distill/fit_calibration.py --clips .cache/eval/jvs_spk --voices 1-50 \\
        --shipped models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \\
        --new models/k2/campplus.onnx --out .cache/calib
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, l2n, read_audio  # noqa: E402
from evaluate import OrtEmbedder  # noqa: E402

CROPS = (1.0, 1.5, 2.5, 4.0)


def feats(s: np.ndarray, dur: float) -> np.ndarray:
    ld = np.log(dur)
    return np.stack([s, s * ld, np.full_like(s, ld), np.ones_like(s)], -1)


def scores(model: str, voices: dict[str, list[np.ndarray]], enroll: int) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Cosines (own voice, other voices) per piece length."""
    emb = OrtEmbedder(model)
    cents = np.stack([l2n(np.mean([l2n(emb(x)) for x in xs[:enroll]], 0)) for xs in voices.values()])
    out = {}
    for d in CROPS:
        rng = np.random.default_rng(0)  # the same pieces for every model
        own, other = [], []
        for i, xs in enumerate(voices.values()):
            for x in xs[enroll:]:
                n = int(d * SR)
                if len(x) < n:
                    continue
                a = int(rng.integers(0, len(x) - n + 1))
                c = cents @ l2n(emb(x[a: a + n]))
                own.append(c[i])
                other.extend(np.delete(c, i))
        out[d] = (np.array(own), np.array(other))
    return out


def match(ref: dict, new: dict, beta: np.ndarray) -> np.ndarray:
    rows, want = [], []
    for d in CROPS:
        for k, q in ((0, 50), (1, 99)):
            rows.append(feats(np.array([np.percentile(new[d][k], q)]), d)[0])
            want.append(float(feats(np.array([np.percentile(ref[d][k], q)]), d)[0] @ beta))
    return np.linalg.lstsq(np.array(rows), np.array(want), rcond=None)[0]


def fit(new: dict) -> np.ndarray:
    x = np.concatenate([feats(s, d) for d in CROPS for s in new[d]])
    y = np.concatenate([np.full(len(s), 1.0 - k) for d in CROPS for k, s in enumerate(new[d])])
    w = np.where(y > 0, 0.5 / y.sum(), 0.5 / (1 - y).sum())
    b = np.zeros(4)
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(x @ b, -50, 50)))
        h = (x * (w * p * (1 - p))[:, None]).T @ x + 1e-6 * np.eye(4)
        step = np.linalg.solve(h, x.T @ (w * (y - p)) - 1e-6 * b)
        b += step
        if np.abs(step).max() < 1e-6:
            break
    return b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, required=True, help="<voice>/*.wav")
    ap.add_argument("--voices", default="1-50")
    ap.add_argument("--shipped", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--beta", default="12,0,0,-4", help="calibration used with the shipped model (the engine's default)")
    ap.add_argument("--enroll-clips", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.voices.split("-"))
    voices = {d.name: [read_audio(w) for w in sorted(d.glob("*.wav"))]
              for d in sorted(a.clips.iterdir()) if d.is_dir() and lo <= int(d.name[3:]) <= hi}
    beta = np.array([float(v) for v in a.beta.split(",")])
    ref, new = scores(a.shipped, voices, a.enroll_clips), scores(a.new, voices, a.enroll_clips)
    a.out.mkdir(parents=True, exist_ok=True)
    todo = (("shipped", ref, beta), ("new_same", new, beta), ("match", new, match(ref, new, beta)), ("fit", new, fit(new)))
    for name, s, b in todo:
        for d in CROPS:
            own, other = (feats(v, d) @ b for v in s[d])
            print(f"{name:9s} {d:.1f} s  own voice LLR>0 {np.mean(own > 0):.3f}  other voices LLR>0 {np.mean(other > 0):.4f}"
                  f"  median {np.median(own):.2f} / {np.median(other):.2f}")
        if name in ("match", "fit"):
            (a.out / f"{name}.json").write_text(json.dumps({"beta": [float(v) for v in b]}))
            print(name, np.round(b, 3).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
