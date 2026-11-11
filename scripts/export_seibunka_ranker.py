#!/usr/bin/env python3
"""Export the 正文化 candidate ranker (scripts/train_seibunka_ranker.py) for the library.

``SBRANK01`` little endian: uint32 V, E, H, CTX; uint32 code point[V] (0 for
<pad> / <sep> / <unk>); float16 arrays (PyTorch GRU layout, gates r, z, n):
embedding[V][E]; per direction (forward, backward): W_ih[3H][E], W_hh[3H][H],
b_ih[3H], b_hh[3H]; head W1[H][4H], b1[H], W2[H], b2[1].

``RankerNumpy`` is the reference of src/seibunka_ranker.cpp (same padding:
left context left-padded to CTX, all candidates padded to the longest).

    python scripts/export_seibunka_ranker.py .cache/seibunka/ranker configs/seibunka_ranker.bin
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

MAGIC = b"SBRANK01"


def export(d: Path, out: Path) -> int:
    import torch

    sd = torch.load(d / "ranker.pt")
    meta = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    chars = meta["chars"]
    V, E, H, ctx = len(chars), meta["emb"], meta["hidden"], meta["ctx"]
    cps = [0 if i < 3 else ord(c) for i, c in enumerate(chars)]
    parts = [MAGIC, np.array([V, E, H, ctx], "<u4").tobytes(), np.array(cps, "<u4").tobytes()]
    names = ["emb.weight"]
    for sfx in ("", "_reverse"):
        names += [f"rnn.weight_ih_l0{sfx}", f"rnn.weight_hh_l0{sfx}", f"rnn.bias_ih_l0{sfx}", f"rnn.bias_hh_l0{sfx}"]
    names += ["head.0.weight", "head.0.bias", "head.2.weight", "head.2.bias"]
    for n in names:
        parts.append(sd[n].detach().float().numpy().astype("<f2").tobytes())
    data = b"".join(parts)
    out.write_bytes(data)
    return len(data)


class RankerNumpy:
    def __init__(self, path: Path) -> None:
        raw = Path(path).read_bytes()
        assert raw[:8] == MAGIC
        V, E, H, self.ctx = (int(x) for x in np.frombuffer(raw, "<u4", 4, 8))
        off = 24
        cps = np.frombuffer(raw, "<u4", V, off)
        off += 4 * V
        self.stoi = {int(c): i for i, c in enumerate(cps) if c}

        def take(*shape):
            nonlocal off
            n = int(np.prod(shape))
            a = np.frombuffer(raw, "<f2", n, off).astype(np.float32).reshape(shape)
            off += 2 * n
            return a

        self.emb = take(V, E)
        self.g = [(take(3 * H, E), take(3 * H, H), take(3 * H), take(3 * H)) for _ in range(2)]
        self.w1, self.b1, self.w2, self.b2 = take(H, 4 * H), take(H), take(1, H), take(1)
        self.H = H

    def _enc(self, s: str) -> list[int]:
        return [self.stoi.get(ord(c), 2) for c in s]

    def _run(self, ids: list[int], d: int) -> np.ndarray:
        W, R, bi, bh = self.g[d]
        H = self.H
        h = np.zeros(H, np.float32)
        out = np.zeros((len(ids), H), np.float32)
        order = range(len(ids)) if d == 0 else range(len(ids) - 1, -1, -1)
        for t in order:
            x = self.emb[ids[t]]
            gi = W @ x + bi
            gh = R @ h + bh
            r = 1 / (1 + np.exp(-(gi[:H] + gh[:H])))
            z = 1 / (1 + np.exp(-(gi[H:2 * H] + gh[H:2 * H])))
            n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            h = ((1 - z) * n + z * h).astype(np.float32)
            out[t] = h
        return out

    def scores(self, left: str, cands: list[str], right: str) -> list[float]:
        """log-softmax over the candidates (cands[0] = the kana)."""
        L = self._enc(left[-self.ctx:])
        seqs = [[0] * (self.ctx - len(L)) + L + [1] + self._enc(c) + [1] + self._enc(right[: self.ctx]) for c in cands]
        T = max(len(s) for s in seqs)
        raw = []
        for c, s in zip(cands, seqs):
            ids = s + [0] * (T - len(s))
            f, b = self._run(ids, 0), self._run(ids, 1)
            h = np.concatenate([f, b], axis=1)
            s1, s2 = self.ctx, self.ctx + 1 + len(c)
            z = np.tanh(self.w1 @ np.concatenate([h[s1], h[s2]]) + self.b1)
            raw.append(float((self.w2 @ z + self.b2)[0]))
        m = max(raw)
        lse = m + math.log(sum(math.exp(x - m) for x in raw))
        return [x - lse for x in raw]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    print(f"{a.out}: {export(a.model_dir, a.out) / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
