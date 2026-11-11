#!/usr/bin/env python3
"""Label-free linear correction of CAM++ embeddings for Japanese (A2).

Within-speaker scatter from several short pieces of the same utterance
(same speaker by construction), between-speaker scatter from the utterance
means (ReazonSpeech: TV programmes, mostly different speakers). No speaker
labels, so any Japanese speech works (no JVS, whose terms limit commercial
use). Variants:

* ``wccn``  x -> x L, L L^T = (Sw + a I)^-1 (whitens the within-speaker
            spread, i.e. what changes between two 1.5 s pieces of one voice)
* ``lda``   the top d generalized eigenvectors of (Sb, Sw + a I)

Then the separability of JVNV (never used for fitting) with each transform,
measured as in scripts/distill/evaluate.py (meeting mean removed after the
transform, as the engine does).

    python scripts/fit_embed_transform.py --fit .cache/reazon_lda --eval .cache/eval/jvnv/manifest.json \\
        --out models/campplus_ja_wccn.npy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "distill"))
import evaluate as ev  # noqa: E402
from common import SR, l2n, read_audio  # noqa: E402

MODEL = REPO / "models" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"


def fit_embeddings(embed, files: list[Path], crops: list[float], per_len: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    pieces, owner = [], []
    for u, f in enumerate(files):
        x = read_audio(f)
        for c in crops:
            n = int(c * SR)
            if len(x) < n + SR // 4:
                continue
            for _ in range(per_len):
                a = int(rng.integers(0, len(x) - n))
                pieces.append(embed(x[a: a + n]))
                owner.append(u)
        if (u + 1) % 500 == 0:
            print(f"  embedded {u + 1}/{len(files)} utterances, {len(pieces)} pieces", flush=True)
    return l2n(np.stack(pieces).astype(np.float64)), np.array(owner)


def scatters(e: np.ndarray, owner: np.ndarray):
    mu = e.mean(axis=0)
    ids = np.unique(owner)
    means = np.stack([e[owner == i].mean(axis=0) for i in ids])
    dev = e - means[np.searchsorted(ids, owner)]
    sw = dev.T @ dev / len(e)
    db = means - mu
    sb = db.T @ db / len(ids)
    return mu, sw, sb


def wccn(sw: np.ndarray, alpha: float) -> np.ndarray:
    d = sw.shape[0]
    inv = np.linalg.inv(sw + alpha * np.trace(sw) / d * np.eye(d))
    return np.linalg.cholesky(inv)  # x @ L


def lda(sw: np.ndarray, sb: np.ndarray, alpha: float, dim: int) -> np.ndarray:
    from scipy.linalg import eigh

    d = sw.shape[0]
    w, v = eigh(sb, sw + alpha * np.trace(sw) / d * np.eye(d))
    return v[:, np.argsort(w)[::-1][:dim]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", type=Path, required=True, help="folder of Japanese speech (wav)")
    ap.add_argument("--eval", required=True, help="labelled set (manifest or <spk>/*.wav)")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--max-files", type=int, default=3000)
    ap.add_argument("--crops", default="1.0,1.5,3.0")
    ap.add_argument("--per-len", type=int, default=2)
    ap.add_argument("--meetings", type=int, default=60)
    ap.add_argument("--out", type=Path, help="save the best transform (.npy, x @ T)")
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    embed = ev.OrtEmbedder(str(a.model), 4)
    files = sorted(a.fit.rglob("*.wav"))[: a.max_files]
    crops = [float(v) for v in a.crops.split(",")]
    print(f"fit: {len(files)} utterances, pieces {crops} x {a.per_len}", flush=True)
    e, owner = fit_embeddings(embed, files, crops, a.per_len)
    mu, sw, sb = scatters(e, owner)
    print(f"pieces {len(e)}, utterances {len(np.unique(owner))}; tr(Sw) {np.trace(sw):.3f} tr(Sb) {np.trace(sb):.3f}")

    items = ev.load_set(a.eval)
    spk = [s for _, s in items]
    meets = ev.meetings(spk, a.meetings)
    cache: dict = {}
    raw = {p: l2n(ev.embed_all(embed, items, p, cache).astype(np.float64)) for p in (0.0, 1.5, 1.0)}
    cands = {"none": np.eye(sw.shape[0])}
    for al in (0.01, 0.1, 0.3):
        cands[f"wccn_a{al}"] = wccn(sw, al)
    for al in (0.1, 0.3):
        for dim in (64, 128):
            cands[f"lda{dim}_a{al}"] = lda(sw, sb, al, dim)
    report = {}
    for name, t in cands.items():
        r = {}
        for p, x in raw.items():
            r["full" if p == 0 else f"{p:g}s"] = ev.separability(((x - mu) @ t).astype(np.float32), spk, meets)
        report[name] = r
        print(f"{name:14} " + "  ".join(f"{k}: {v['oracle']:.3f}/{v['fixed']:.3f}@{v['fixed_th']}" for k, v in r.items()), flush=True)
    best = max((n for n in cands if n != "none"),
               key=lambda n: report[n]["1.5s"]["oracle"] + report[n]["1s"]["oracle"] + report[n]["full"]["oracle"])
    print(f"best: {best}")
    if a.out:
        np.save(a.out, {"mean": mu.astype(np.float32), "T": cands[best].astype(np.float32), "name": best}, allow_pickle=True)
    if a.report:
        a.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
