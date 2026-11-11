#!/usr/bin/env python3
"""Candidate ranking accuracy on held-out text: n-gram vs the BiGRU ranker (docs/SEIBUNKA_RANKER.md).

Examples from scripts/train_seibunka_ranker.py (test_examples.json): left
context, candidates (kana first), the answer, right context. Reports top-1
accuracy, accuracy on APPLY (kanji answers) and KEEP (kana answers), and —
the safety view — how often a confident APPLY decision (score margin over the
kana >= threshold) is wrong.

    python scripts/eval_seibunka_ranking.py --ranker .cache/seibunka/ranker --ngram configs/seibunka_ngram.bin
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def ngram_scores(lm, ex):
    left, cands, _, right = ex
    return [lm.logprob_text(c + right, left) for c in cands]


class TorchRanker:
    def __init__(self, d: Path):
        import torch
        from torch import nn

        from train_seibunka_ranker import CTX, SEP, Vocab, build_model, encode

        meta = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        self.voc = Vocab(meta["chars"][3:])
        self.m = build_model(len(meta["chars"]), meta["emb"], meta["hidden"], torch, nn)
        self.m.load_state_dict(torch.load(d / "ranker.pt"))
        self.m.eval()
        self.torch, self.encode, self.CTX, self.SEP = torch, encode, CTX, SEP

    def scores(self, ex):
        import numpy as np

        seqs, _ = self.encode(ex, self.voc)
        T = max(len(s) for s in seqs)
        ids = np.zeros((len(seqs), T), np.int64)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
        s1 = [self.CTX] * len(seqs)
        s2 = [s.index(self.SEP, self.CTX + 1) for s in seqs]
        with self.torch.no_grad():
            out = self.m(self.torch.from_numpy(ids), self.torch.tensor(s1), self.torch.tensor(s2))
        import math

        sc = out.tolist()
        m = max(sc)
        lse = m + math.log(sum(math.exp(x - m) for x in sc))
        return [x - lse for x in sc]   # log-softmax: gains are log-odds


def report(name, exs, score_fn, margins=(1.0, 3.0, 5.0)):
    n = ok = app = app_ok = kp = kp_ok = 0
    conf = {m: [0, 0] for m in margins}   # confident applies: total, wrong
    for ex in exs:
        sc = score_fn(ex)
        ans = ex[2]
        best = max(range(len(sc)), key=lambda i: sc[i])
        n += 1
        ok += best == ans
        if ans == 0:
            kp += 1
            kp_ok += best == 0
        else:
            app += 1
            app_ok += best == ans
        if best != 0:
            for m in margins:
                if sc[best] - sc[0] >= m:
                    conf[m][0] += 1
                    conf[m][1] += best != ans
    res = {"top1": round(ok / n, 4), "apply_acc": round(app_ok / max(1, app), 4), "keep_acc": round(kp_ok / max(1, kp), 4)}
    for m, (t, w) in conf.items():
        res[f"applied@{m}"] = t
        res[f"wrong@{m}"] = round(w / max(1, t), 4)
    print(name, json.dumps(res), flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ranker", type=Path, default=REPO / ".cache/seibunka/ranker")
    ap.add_argument("--ngram", default=str(REPO / "configs/seibunka_ngram.bin"))
    ap.add_argument("--count", type=int, default=5000)
    ap.add_argument("--sentences", type=int, default=300_000, help="as in the training run")
    a = ap.parse_args()
    # the held-out sentences of the training run (same seed), APPLY and KEEP mixed
    import random

    from train_seibunka_ranker import load_table, make_examples

    readmap, reading_of = load_table(REPO / "models/seibunka/kana_kanji.tsv")
    lines = [l for l in (REPO / ".cache/seibunka/lm_text.txt").read_text(encoding="utf-8").splitlines() if l]
    random.Random(0).shuffle(lines)
    held = lines[: a.sentences][-20000:]
    exs = make_examples(held, readmap, reading_of, random.Random(1))
    random.Random(2).shuffle(exs)
    exs = exs[: a.count]
    print(f"{len(exs)} examples, KEEP {sum(e[2] == 0 for e in exs) / len(exs):.2f}", flush=True)
    from train_char_ngram import CharNgram

    lm = CharNgram(a.ngram)
    report("ngram", exs, lambda ex: ngram_scores(lm, ex))
    r = TorchRanker(a.ranker)
    report("ranker", exs, r.scores)

    def hybrid(ex, w=0.5):
        x, y = ngram_scores(lm, ex), r.scores(ex)
        bx = [v - x[0] for v in x]
        by = [v - y[0] for v in y]
        return [w * p + (1 - w) * q for p, q in zip(bx, by)]

    report("hybrid", exs, hybrid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
