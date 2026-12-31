#!/usr/bin/env python3
"""Speaker separability of embedding models on labelled Japanese clips.

Same measure as docs/DIAR_SAME_GENDER.md §1: simulated meetings of 16 clips
from 3-4 speakers; embed each clip (whole, or a 1.5 s piece); subtract the
meeting mean (as the engine's relabel does); average-linkage clustering on
cosine distance; the share of clips on the right speaker at the best
threshold (optimal speaker mapping). Mean over the meetings.

Also reports the best single threshold over all meetings (closer to the
engine, which uses one fixed threshold) and the embedding time.

    python scripts/distill/evaluate.py --set jvnv=.cache/eval/jvnv/manifest.json \\
        --set jvs=.cache/eval/jvs_spk \\
        --model base=models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \\
        --model teacher=.cache/distill/eres2netv2.onnx \\
        --model student=.cache/distill/campplus_ja_distill.onnx

A set is a JSON manifest (list of {"wav", "spk"}, paths relative to it) or a
directory laid out as <speaker>/*.wav (scripts/prepare_jvs_spk.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, fbank, l2n, read_audio  # noqa: E402


def load_set(spec: str, max_per_spk: int = 40) -> list[tuple[str, str]]:
    p = Path(spec)
    items: list[tuple[str, str]] = []
    if p.is_file():
        rows = json.loads(p.read_text(encoding="utf-8"))
        for r in rows:
            if r.get("ok", True):
                items.append((str((p.parent / r["wav"]).resolve()), str(r["spk"])))
    else:
        for d in sorted(q for q in p.iterdir() if q.is_dir()):
            for w in sorted(d.glob("*.wav"))[:max_per_spk]:
                items.append((str(w), d.name))
    if not items:
        raise SystemExit(f"empty set: {spec}")
    return items


def pieces(x: np.ndarray, piece_sec: float) -> np.ndarray:
    """The middle ``piece_sec`` of the clip (whole clip when 0 or shorter)."""
    n = int(piece_sec * SR)
    if piece_sec <= 0 or len(x) <= n:
        return x
    a = (len(x) - n) // 2
    return x[a: a + n]


class OrtEmbedder:
    """An ONNX speaker model. Input ``x`` = the engine's fbank (3D-Speaker
    exports); an input of rank 2 = the waveform itself (e.g. ReDimNet2, which
    carries its own front end)."""

    def __init__(self, path: str, threads: int = 0) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.s = ort.InferenceSession(path, so, providers=prov)
        self.seconds = 0.0
        inp = self.s.get_inputs()[0]
        self.input = inp.name
        self.waveform = len(inp.shape) == 2

    def __call__(self, x: np.ndarray) -> np.ndarray:
        f = np.asarray(x, dtype=np.float32)[None] if self.waveform else fbank(x)[None]
        t0 = time.perf_counter()
        e = self.s.run(None, {self.input: f})[0][0]
        self.seconds += time.perf_counter() - t0
        return e


def embed_all(embed, items, piece_sec: float, audio_cache: dict) -> np.ndarray:
    out = []
    for path, _ in items:
        if path not in audio_cache:
            audio_cache[path] = read_audio(path)
        out.append(embed(pieces(audio_cache[path], piece_sec)))
    return np.stack(out).astype(np.float32)


def meetings(spk: list[str], n_meet: int = 60, n_clip: int = 16, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    by: dict[str, list[int]] = {}
    for i, s in enumerate(spk):
        by.setdefault(s, []).append(i)
    names = sorted(by)
    out = []
    for _ in range(n_meet):
        k = int(rng.integers(3, 5)) if len(names) >= 4 else len(names)
        chosen = rng.choice(names, size=min(k, len(names)), replace=False)
        pool = np.concatenate([by[c] for c in chosen])
        idx = rng.choice(pool, size=min(n_clip, len(pool)), replace=False)
        out.append(np.sort(idx))
    return out


def _accuracy(labels: np.ndarray, truth: list[str]) -> float:
    from scipy.optimize import linear_sum_assignment

    t_names = sorted(set(truth))
    t = np.array([t_names.index(s) for s in truth])
    m = np.zeros((labels.max() + 1, len(t_names)))
    for a, b in zip(labels, t):
        m[a, b] += 1
    r, c = linear_sum_assignment(-m)
    return float(m[r, c].sum() / len(truth))


THRESHOLDS = np.round(np.arange(0.30, 1.21, 0.025), 3)


def separability(emb: np.ndarray, spk: list[str], meets: list[np.ndarray]) -> dict:
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist

    per = np.zeros((len(meets), len(THRESHOLDS)))
    for m, idx in enumerate(meets):
        e = emb[idx]
        e = l2n(l2n(e) - l2n(e).mean(axis=0, keepdims=True))
        z = linkage(pdist(e, "cosine"), "average")
        truth = [spk[i] for i in idx]
        for j, th in enumerate(THRESHOLDS):
            per[m, j] = _accuracy(fcluster(z, th, "distance") - 1, truth)
    return {
        "oracle": float(per.max(axis=1).mean()),  # best threshold per meeting
        "fixed": float(per.mean(axis=0).max()),   # one threshold for all
        "fixed_th": float(THRESHOLDS[int(per.mean(axis=0).argmax())]),
    }


def evaluate(embed, items, piece_list=(0.0, 1.5), n_meet: int = 60, audio_cache: dict | None = None) -> dict:
    cache = {} if audio_cache is None else audio_cache
    spk = [s for _, s in items]
    meets = meetings(spk, n_meet)
    out = {}
    for p in piece_list:
        emb = embed_all(embed, items, p, cache)
        out["full" if p <= 0 else f"{p:g}s"] = separability(emb, spk, meets)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="name=manifest.json|dir")
    ap.add_argument("--model", action="append", required=True, help="name=model.onnx")
    ap.add_argument("--pieces", default="0,1.5,1.0", help="piece lengths in s (0 = whole clip)")
    ap.add_argument("--meetings", type=int, default=60)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    piece_list = [float(v) for v in a.pieces.split(",")]
    sets = {s.split("=", 1)[0]: load_set(s.split("=", 1)[1]) for s in a.set}
    report: dict = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        emb = OrtEmbedder(path, a.threads)
        for sname, items in sets.items():
            r = evaluate(emb, items, piece_list, a.meetings)
            report.setdefault(sname, {})[name] = r
            cells = "  ".join(f"{k}: {v['oracle']:.3f}/{v['fixed']:.3f}" for k, v in r.items())
            print(f"{sname:8} {name:12} {cells}", flush=True)
        print(f"{'':8} {name:12} embed time {emb.seconds:.1f} s total", flush=True)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("cells: oracle (best threshold per meeting) / fixed (one threshold for all)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
