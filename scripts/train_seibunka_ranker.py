#!/usr/bin/env python3
"""Tiny BiGRU candidate ranker for 正文化 (docs/SEIBUNKA_RANKER.md).

The 正文化 stage asks one question per kana span: keep the kana, or which
same-reading spelling (models/seibunka/kana_kanji.tsv)? This model scores
each candidate in its context: left context + [SEP] + candidate + [SEP] +
right context through a character BiGRU, the two SEP states through a small
MLP -> one score; a softmax over {kana, spellings} is trained listwise.

Training examples come from the 正文化 LM text (scripts/build_seibunka_lm_text.py,
CC BY-SA) without labels:
* a kanji word of the table in the text -> its reading becomes the span, the
  original spelling is the answer (APPLY);
* a kana string that is a reading of the table -> the kana is the answer
  (KEEP), so conventions (ください, すごい) and pieces of words (やり|がい) are
  learned rather than listed.

    python scripts/train_seibunka_ranker.py --out .cache/seibunka/ranker
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
CTX = 16           # chars of left / right context
MAX_CANDS = 4      # spellings per reading (+ the kana)
SEP, PAD, UNK = 1, 0, 2
KANJI = re.compile(r"[一-龯々〆ヶ]")
OKURI = re.compile(r"^[一-龯々〆ヶ]+[ぁ-ゖ]*$")


def load_table(path: Path):
    """reading -> [spelling] (commonest first, like the library: kanji + matching okurigana,
    within 2500 of the best cost, best cost <= 6000), spelling -> reading."""
    from sherpa_embed_asr.seibunka import KANA_KEEP

    readmap, reading_of = {}, {}
    for line in open(path, encoding="utf-8"):
        r, _, rest = line.rstrip("\n").partition("\t")
        if len(r) < 2 or r in KANA_KEEP:
            continue
        items = [(x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for x in rest.split(",") if ":" in x]
        if not items or items[0][1] > 6000:
            continue
        best = items[0][1]
        keep = []
        for s, c in items:
            if not OKURI.match(s) or c > best + 2500:
                continue
            tail = re.sub(r"^[一-龯々〆ヶ]+", "", s)
            if tail and not r.endswith(tail):
                continue
            keep.append(s)
        if keep:
            readmap[r] = keep[:MAX_CANDS]
            for s in keep[:MAX_CANDS]:
                reading_of.setdefault(s, r)
    return readmap, reading_of


def make_examples(lines, readmap, reading_of, rng, keep_ratio=1.0):
    """(left, [cands], answer index, right) with cands[0] = the kana."""
    surfaces = sorted(reading_of, key=len, reverse=True)
    by_first = {}
    for s in surfaces:
        by_first.setdefault(s[0], []).append(s)
    out_apply, out_keep = [], []
    for t in lines:
        i = 0
        while i < len(t):
            hit = None
            for s in by_first.get(t[i], ()):
                if t.startswith(s, i):
                    hit = s
                    break
            if hit:
                r = reading_of[hit]
                cands = [r] + readmap[r]
                left = t[max(0, i - CTX):i]
                right = t[i + len(hit):i + len(hit) + CTX]
                out_apply.append((left, cands, cands.index(hit), right))
                i += len(hit)
                continue
            i += 1
        # kana occurrences of readings: KEEP examples (sampled)
        for m in re.finditer(r"[ぁ-ゖ]{2,10}", t):
            run, base = m.group(0), m.start()
            for a in range(len(run)):
                for b in range(min(len(run), a + 10), a + 1, -1):
                    r = run[a:b]
                    if r in readmap and rng.random() < 0.25:
                        i0 = base + a
                        out_keep.append((t[max(0, i0 - CTX):i0], [r] + readmap[r], 0, t[i0 + len(r):i0 + len(r) + CTX]))
                        break
    n_keep = min(len(out_keep), int(len(out_apply) * keep_ratio))
    rng.shuffle(out_keep)
    return out_apply + out_keep[:n_keep]


class Vocab:
    def __init__(self, chars):
        self.chars = ["<pad>", "<sep>", "<unk>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    def enc(self, s):
        return [self.stoi.get(c, UNK) for c in s]


def encode(ex, voc):
    """One sequence per candidate: left SEP cand SEP right (left-padded to CTX)."""
    left, cands, ans, right = ex
    seqs = []
    for c in cands:
        ids = voc.enc(left[-CTX:])
        ids = [PAD] * (CTX - len(ids)) + ids + [SEP] + voc.enc(c) + [SEP] + voc.enc(right[:CTX])
        seqs.append(ids)
    return seqs, ans


def build_model(V, E, H, torch, nn):
    class Ranker(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, E, padding_idx=0)
            self.rnn = nn.GRU(E, H, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(4 * H, H), nn.Tanh(), nn.Linear(H, 1))

        def forward(self, ids, s1, s2):  # ids [B, T]; s1 / s2: SEP positions
            h, _ = self.rnn(self.emb(ids))
            b = torch.arange(ids.shape[0])
            return self.head(torch.cat([h[b, s1], h[b, s2]], dim=-1)).squeeze(-1)

    return Ranker()


def main() -> int:
    import torch
    from torch import nn

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--text", type=Path, default=REPO / ".cache/seibunka/lm_text.txt")
    ap.add_argument("--table", type=Path, default=REPO / "models/seibunka/kana_kanji.tsv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sentences", type=int, default=600_000)
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/ckpt.pt (same arguments)")
    ap.add_argument("--save-every", type=int, default=2000)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    rng = random.Random(0)
    a.out.mkdir(parents=True, exist_ok=True)
    readmap, reading_of = load_table(a.table)
    lines = [l for l in a.text.read_text(encoding="utf-8").splitlines() if l]
    rng.shuffle(lines)
    lines = lines[: a.sentences]
    held = lines[-20000:]
    train_lines = lines[:-20000]
    t0 = time.time()
    train = make_examples(train_lines, readmap, reading_of, rng)
    test = make_examples(held, readmap, reading_of, random.Random(1))
    rng.shuffle(train)
    from collections import Counter

    freq = Counter(c for ex in train[:400000] for part in (ex[0], ex[3], *ex[1]) for c in part)
    voc = Vocab([c for c, _ in freq.most_common(a.vocab)])
    keep_share = sum(1 for e in train if e[2] == 0) / len(train)
    print(f"examples train {len(train):,} test {len(test):,} (KEEP {keep_share:.2f}) vocab {len(voc.chars)} "
          f"{time.time() - t0:.0f}s", flush=True)
    model = build_model(len(voc.chars), a.emb, a.hidden, torch, nn)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)

    def batch_tensors(exs):
        seqs, owner, ans, s1, s2 = [], [], [], [], []
        for k, ex in enumerate(exs):
            ss, an = encode(ex, voc)
            ans.append(len(seqs) + an)
            for s in ss:
                s1.append(CTX)
                s2.append(s.index(SEP, CTX + 1))
                seqs.append(s)
                owner.append(k)
        T = max(len(s) for s in seqs)
        ids = np.zeros((len(seqs), T), np.int64)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = s
        return (torch.from_numpy(ids), torch.tensor(s1), torch.tensor(s2), torch.tensor(owner),
                torch.tensor(ans), len(exs))

    def listwise_loss(scores, owner, ans, n):
        # log-softmax per example over its candidates
        m = torch.full((n,), -1e9).scatter_reduce(0, owner, scores, reduce="amax")
        z = torch.zeros(n).scatter_add(0, owner, torch.exp(scores - m[owner]))
        lse = m + torch.log(z)
        return (lse - scores[ans]).mean()

    def evaluate(exs):
        model.eval()
        ok = kk = keep_n = 0
        with torch.no_grad():
            for i in range(0, len(exs), 512):
                ids, s1, s2, owner, ans, n = batch_tensors(exs[i:i + 512])
                sc = model(ids, s1, s2)
                for k in range(n):
                    idx = (owner == k).nonzero().squeeze(-1)
                    pred = int(idx[sc[idx].argmax()])
                    ok += pred == int(ans[k])
                    if int(ans[k]) == int(idx[0]):
                        keep_n += 1
                        kk += pred == int(idx[0])
        model.train()
        return ok / len(exs), kk / max(1, keep_n)

    steps = int(a.epochs * len(train) / a.batch)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    start = 0
    ck = a.out / "ckpt.pt"
    if a.resume and ck.is_file():  # the examples are rebuilt identically (fixed seeds)
        st = torch.load(ck, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start = st["step"]
        print(f"resumed at step {start}/{steps}", flush=True)
    t0 = time.time()
    for step in range(start, steps):
        exs = train[(step * a.batch) % len(train):(step * a.batch) % len(train) + a.batch]
        ids, s1, s2, owner, ans, n = batch_tensors(exs)
        loss = listwise_loss(model(ids, s1, s2), owner, ans, n)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % a.save_every == 0:
            tmp = ck.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step + 1}, tmp)
            tmp.replace(ck)
        if (step + 1) % 500 == 0 or step + 1 == steps:
            acc, keep_acc = evaluate(test[:5000])
            print(f"step {step + 1}/{steps} loss {loss.item():.3f} held top1 {acc:.3f} keep {keep_acc:.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
    model.eval()
    acc, keep_acc = evaluate(test)
    torch.save(model.state_dict(), a.out / "ranker.pt")
    (a.out / "vocab.json").write_text(json.dumps({"chars": voc.chars, "ctx": CTX, "emb": a.emb, "hidden": a.hidden},
                                                 ensure_ascii=False), encoding="utf-8")
    json.dump(test[:20000], open(a.out / "test_examples.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({"held_top1": round(acc, 4), "held_keep_acc": round(keep_acc, 4), "test": len(test)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
