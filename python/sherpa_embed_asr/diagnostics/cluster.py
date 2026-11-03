"""Small clustering helpers (NumPy only; scipy is not a dependency)."""

from __future__ import annotations

import itertools
from typing import Sequence

import numpy as np


def l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def centred(x: np.ndarray) -> np.ndarray:
    """Session mean removal (what relabel_center / live_center do)."""
    y = l2(x)
    return l2(y - y.mean(axis=0))


def ahc_average(x: np.ndarray, threshold: float) -> np.ndarray:
    """Average-linkage clustering on cosine similarity: merge the closest
    pair while its mean similarity is >= ``threshold``. Same partition as
    scipy ``linkage(method="average", metric="cosine")`` cut at distance
    ``1 - threshold`` (average linkage is monotone)."""
    sim = l2(x) @ l2(x).T
    clusters: list[list[int]] = [[i] for i in range(len(sim))]
    while len(clusters) > 1:
        best, pair = -np.inf, (0, 1)
        for a, b in itertools.combinations(range(len(clusters)), 2):
            s = sim[np.ix_(clusters[a], clusters[b])].mean()
            if s > best:
                best, pair = s, (a, b)
        if best < threshold:
            break
        a, b = pair
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
    labels = np.empty(len(sim), dtype=np.int64)
    for k, members in enumerate(clusters):
        labels[members] = k
    return labels


def assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost one-to-one assignment (Hungarian algorithm), rectangular
    matrices allowed: min(rows, cols) pairs (row, col)."""
    cost = np.asarray(cost, dtype=np.float64)
    n_r, n_c = cost.shape
    n = max(n_r, n_c)
    if n == 0:
        return []
    c = np.zeros((n, n))
    c[:n_r, :n_c] = cost
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int64)  # p[j] = row matched to column j (1-based)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = np.inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = c[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    pairs = [(int(p[j]) - 1, j - 1) for j in range(1, n + 1) if p[j] > 0]
    return sorted((r, k) for r, k in pairs if r < n_r and k < n_c)


def mapped_accuracy(labels: Sequence, reference: Sequence) -> float:
    """Share of items whose cluster maps to their reference speaker under
    the best one-to-one cluster -> speaker mapping."""
    hyp = sorted(set(labels), key=str)
    ref = sorted(set(reference), key=str)
    m = np.zeros((len(hyp), len(ref)))
    for h, r in zip(labels, reference):
        m[hyp.index(h), ref.index(r)] += 1
    return float(sum(m[i, j] for i, j in assignment(-m)) / max(1, len(labels)))


def dprime(x: np.ndarray, speakers: Sequence[str], *, same_group_only: bool = False) -> float:
    """d' between same-speaker and other-speaker cosine similarities.
    ``same_group_only``: other speakers of the same group only (the first
    character of the label, e.g. F1/F2 vs M1/M2 = same gender)."""
    sim = l2(x) @ l2(x).T
    same, other = [], []
    for i, j in itertools.combinations(range(len(speakers)), 2):
        if speakers[i] == speakers[j]:
            same.append(sim[i, j])
        elif not same_group_only or speakers[i][:1] == speakers[j][:1]:
            other.append(sim[i, j])
    if len(same) < 2 or len(other) < 2:
        return float("nan")
    a, b = np.asarray(same), np.asarray(other)
    return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-12))
