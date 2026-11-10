#!/usr/bin/env python3
"""Hashed character n-gram LM (interpolated Kneser-Ney) — a tiny scorer for 正文化.

The 正文化 stage only compares spellings of one reading in one sentence
(ざんしん / 斬新), so a local character model may do what LFM2.5 does there.
Every n-gram is keyed by a 64-bit hash of its characters; n-grams seen fewer
than ``--min-count`` times (orders >= 3) are pruned. Per order k the file
stores sorted keys with counts:

* ``k{k}`` / ``c{k}``: the n-gram and its count;
* ``hk{k}`` / ``h{k}`` / ``n{k}``: its history, the history count and the
  number of distinct chars seen after it (N1+, for the KN weight).

Order 1 uses continuation counts (KN unigram). A lookup that misses is a zero
count (no hash buckets, so no collision noise).

``--bin`` also writes the shipped format read by the library
(src/ngram_scorer.cpp, little endian): ``SBNGRAM1``, uint32 order, uint32
vocab, float64 total1, float64 discount[order] (orders 1..order); per order
uint32 n, uint32 fingerprint[n] (high 32 bits of the hash, sorted), uint16
count[n]; for orders >= 2 also uint32 m, uint32 history fingerprint[m],
uint16 history count[m], uint16 distinct continuations[m]. Counts are
``round(log2(v + 1) * 2048)`` (0.03 % steps).

    python scripts/train_char_ngram.py --out .cache/seibunka/ng6.npz --order 6 --min-count 2 \\
        text=.cache/seibunka/lm_text.txt
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

BOS = "\x02"
M1 = np.uint64(0x9E3779B97F4A7C15)
M2 = np.uint64(0xC2B2AE3D27D4EB4F)


def _ids(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)


def _hashes(ids: np.ndarray, order: int) -> list[np.ndarray]:
    """hs[k][i]: hash of the k-gram ending at i (k = 1..order); 0-padded."""
    hs = [None]
    cur = np.zeros_like(ids)
    for k in range(1, order + 1):
        prev = np.concatenate([np.zeros(1, np.uint64), cur[:-1]]) if k > 1 else np.zeros_like(ids)
        with np.errstate(over="ignore"):
            cur = (prev * M1 + ids + np.uint64(k)) * M2
            cur ^= cur >> np.uint64(29)
        hs.append(cur.copy())
    return hs


MAGIC = b"SBNGRAM1"
QSTEP = 2048.0


def qcount(v: np.ndarray) -> np.ndarray:
    return np.minimum(np.round(np.log2(np.asarray(v, np.float64) + 1.0) * QSTEP), 65535).astype(np.uint16)


def dqcount(q: np.ndarray) -> np.ndarray:
    return np.exp2(np.asarray(q, np.float64) / QSTEP) - 1.0


def _fp_merge(keys64: np.ndarray, *vals: np.ndarray):
    """64-bit keys -> sorted unique 32-bit fingerprints, values summed on collision."""
    fp = (keys64 >> np.uint64(32)).astype(np.uint32)
    u, inv = np.unique(fp, return_inverse=True)
    return (u,) + tuple(np.bincount(inv, weights=v.astype(np.float64), minlength=len(u)) for v in vals)


def write_bin(npz: Path, out: Path) -> int:
    z = np.load(npz)
    order = int(z["order"])
    parts = [MAGIC, np.array([order, int(z["vocab"])], "<u4").tobytes(), np.array([float(z["total1"])], "<f8").tobytes(),
             np.array([0.0] + [float(x) for x in z["discount"]], "<f8").tobytes()]
    for k in range(1, order + 1):
        u, c = _fp_merge(z[f"k{k}"], z[f"c{k}"])
        parts += [np.array([len(u)], "<u4").tobytes(), u.astype("<u4").tobytes(), qcount(c).astype("<u2").tobytes()]
        if k >= 2:
            hu, h, n = _fp_merge(z[f"hk{k}"], z[f"h{k}"], z[f"n{k}"])
            parts += [np.array([len(hu)], "<u4").tobytes(), hu.astype("<u4").tobytes(),
                      qcount(h).astype("<u2").tobytes(), qcount(n).astype("<u2").tobytes()]
    data = b"".join(parts)
    out.write_bytes(data)
    return len(data)


class CharNgram:
    def __init__(self, path: str | Path) -> None:
        if Path(path).read_bytes()[:8] == MAGIC:
            self._load_bin(Path(path))
            return
        self.fp = False
        z = np.load(path)
        self.order = int(z["order"])
        self.discount = [0.0, 0.0] + [float(x) for x in z["discount"]]  # index = order
        self.k, self.c, self.hk, self.h, self.n = {}, {}, {}, {}, {}
        for o in range(1, self.order + 1):
            self.k[o], self.c[o] = z[f"k{o}"], z[f"c{o}"].astype(np.float64)
            if o > 1:
                self.hk[o], self.h[o], self.n[o] = z[f"hk{o}"], z[f"h{o}"].astype(np.float64), z[f"n{o}"].astype(np.float64)
        self.total1 = float(z["total1"])
        self.vocab = float(z["vocab"])

    def _load_bin(self, path: Path) -> None:
        raw = path.read_bytes()
        self.fp = True
        self.order, vocab = (int(x) for x in np.frombuffer(raw, "<u4", 2, 8))
        self.vocab = float(vocab)
        self.total1 = float(np.frombuffer(raw, "<f8", 1, 16)[0])
        disc = np.frombuffer(raw, "<f8", self.order, 24)
        self.discount = [0.0] + [float(x) for x in disc]
        off = 24 + 8 * self.order
        self.k, self.c, self.hk, self.h, self.n = {}, {}, {}, {}, {}

        def take(dtype: str, n: int):
            nonlocal off
            a = np.frombuffer(raw, dtype, n, off)
            off += a.nbytes
            return a

        for k in range(1, self.order + 1):
            n = int(take("<u4", 1)[0])
            self.k[k], self.c[k] = take("<u4", n), dqcount(take("<u2", n))
            if k >= 2:
                m = int(take("<u4", 1)[0])
                self.hk[k], self.h[k], self.n[k] = take("<u4", m), dqcount(take("<u2", m)), dqcount(take("<u2", m))

    def _find(self, keys: np.ndarray, vals: np.ndarray, key: int) -> float:
        if self.fp:
            k = np.uint32(key >> 32)
            i = int(np.searchsorted(keys, k))
            return float(vals[i]) if i < len(keys) and keys[i] == k else 0.0
        k = np.uint64(key)
        i = int(np.searchsorted(keys, k))
        return float(vals[i]) if i < len(keys) and keys[i] == k else 0.0

    def logprob_text(self, text: str, prefix: str = "") -> float:
        """log P(text | prefix) (natural log), sentence starts with BOS."""
        s = BOS + prefix + text
        ids = [ord(ch) for ch in s]
        start = 1 + len(prefix)
        total = 0.0
        for i in range(start, len(ids)):
            total += math.log(self._prob(ids, i))
        return total

    def _prob(self, ids: list[int], i: int) -> float:
        # forward hashes of the k-grams ending at i and of their histories
        # (same recurrence as training: h_k(i) = f(h_{k-1}(i-1), id_i, k))
        out, hist = {}, {}
        prev = [0] * (self.order + 1)  # prev[k]: k-gram hash ending at the previous position
        for p in range(max(0, i - self.order + 1), i + 1):
            cur = [0] * (self.order + 1)
            for k in range(1, min(self.order, p - max(0, i - self.order + 1) + 1) + 1):
                h = ((prev[k - 1] * 0x9E3779B97F4A7C15 + ids[p] + k) * 0xC2B2AE3D27D4EB4F) & 0xFFFFFFFFFFFFFFFF
                cur[k] = h ^ (h >> 29)
            if p == i:
                for k in range(1, self.order + 1):
                    if cur[k]:
                        out[k] = cur[k]
                        if k > 1:
                            hist[k] = prev[k - 1]
            prev = cur
        p = (self._find(self.k[1], self.c[1], out[1]) + 0.5) / (self.total1 + 0.5 * self.vocab)
        for k in range(2, self.order + 1):
            if k not in out:
                break
            hc = self._find(self.hk[k], self.h[k], hist[k])
            if hc <= 0:
                break
            d = self.discount[k]
            ck = self._find(self.k[k], self.c[k], out[k])
            nk = self._find(self.hk[k], self.n[k], hist[k])
            p = max(ck - d, 0.0) / hc + d * max(nk, 1.0) / hc * p
        return max(p, 1e-12)


def _quant(a: np.ndarray) -> np.ndarray:
    """uint8 log scale: 0 -> 0, v -> round(log2(v)*16)+1 (max 2^15.9)."""
    q = np.zeros(a.shape, np.uint8)
    nz = a > 0
    q[nz] = np.minimum(np.round(np.log2(a[nz].astype(np.float64)) * 16) + 1, 255).astype(np.uint8)
    return q


def _dequant(q: np.ndarray) -> np.ndarray:
    a = np.zeros(q.shape, np.float64)
    nz = q > 0
    a[nz] = np.exp2((q[nz].astype(np.float64) - 1) / 16)
    return a


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("texts", nargs="*", help="name=path (one sentence per line)")
    ap.add_argument("--out", type=Path, default=None, help=".npz (counts with 64-bit keys)")
    ap.add_argument("--order", type=int, default=6)
    ap.add_argument("--min-count", type=int, default=2, help="prune n-grams (orders >= 3) seen fewer times")
    ap.add_argument("--min-count2", type=int, default=1, help="prune bigrams seen fewer times")
    ap.add_argument("--max-chars", type=int, default=0)
    ap.add_argument("--bin", type=Path, default=None, help="also write the shipped binary format")
    ap.add_argument("--from-npz", type=Path, default=None, help="only convert an .npz to --bin")
    a = ap.parse_args()
    if a.from_npz:
        size = write_bin(a.from_npz, a.bin)
        print(f"{a.bin}: {size / 1e6:.1f} MB", flush=True)
        return 0
    if a.out is None:
        ap.error("--out is required for training")
    lines: list[str] = []
    n = 0
    for spec in a.texts:
        _, _, path = spec.partition("=")
        for line in open(path, encoding="utf-8"):
            t = line.strip()
            if t:
                lines.append(BOS + t)
                n += len(t) + 1
                if a.max_chars and n >= a.max_chars:
                    break
    ids = _ids("".join(lines))
    del lines
    print(f"chars {len(ids):,}", flush=True)
    vocab = len(np.unique(ids))
    hs = _hashes(ids, a.order)
    is_bos = ids == ord(BOS)
    last_bos = np.maximum.accumulate(np.where(is_bos, np.arange(len(ids)), -1))
    pos = np.arange(len(ids))
    out = {"order": a.order, "vocab": vocab}
    discounts = []
    entries = 0
    for k in range(1, a.order + 1):
        valid = (pos - k + 1 >= 0) & (pos - k + 1 >= last_bos) & ~is_bos
        idx = np.flatnonzero(valid)
        full = hs[k][idx]
        uniq, first, cnt = np.unique(full, return_index=True, return_counts=True)
        if k == 1:
            # KN unigram: distinct left contexts per char (continuation count)
            v2 = np.flatnonzero((pos >= 1) & ~is_bos)
            _, f2 = np.unique(hs[2][v2], return_index=True)
            chars_u, ccount = np.unique(ids[v2][f2], return_counts=True)
            ck = _hashes(chars_u.astype(np.uint64), 1)[1]
            o = np.argsort(ck)
            out["k1"], out["c1"] = ck[o], np.minimum(ccount[o], 65535).astype(np.uint16)
            out["total1"] = float(ccount.sum())
            discounts.append(0.0)
            entries += len(ck)
            print(f"order 1: {len(ck):,} chars", flush=True)
            continue
        n1 = float((cnt == 1).sum())
        n2 = float((cnt == 2).sum())
        d = n1 / (n1 + 2 * n2) if n1 + 2 * n2 else 0.7
        discounts.append(d)
        hist = hs[k - 1][idx - 1]
        # history stats from all occurrences (before pruning)
        hu, hinv, hcount = np.unique(hist, return_inverse=True, return_counts=True)
        hn = np.bincount(hinv[first], minlength=len(hu))
        keep = cnt >= (a.min_count if k >= 3 else a.min_count2)
        kk, kc = uniq[keep], cnt[keep]
        used_h = np.unique(hist[first[keep]])
        sel = np.isin(hu, used_h)
        out[f"k{k}"], out[f"c{k}"] = kk, np.minimum(kc, 65535).astype(np.uint16)
        out[f"hk{k}"] = hu[sel]
        out[f"h{k}"] = np.minimum(hcount[sel], 2**31 - 1).astype(np.uint32)
        out[f"n{k}"] = np.minimum(hn[sel], 65535).astype(np.uint16)
        entries += len(kk) + int(sel.sum())
        print(f"order {k}: {len(uniq):,} n-grams, kept {len(kk):,}, histories {int(sel.sum()):,}, D={d:.3f}", flush=True)
    out["discount"] = np.array(discounts[1:], np.float64)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    if a.bin:
        print(f"{a.bin}: {write_bin(a.out, a.bin) / 1e6:.1f} MB", flush=True)
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.1f} MB (npz); deployable ~{entries * 5 / 1e6:.1f} MB "
          f"({entries:,} entries x 4-byte fingerprint + 1-byte count)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
