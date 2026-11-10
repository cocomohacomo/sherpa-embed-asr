#!/usr/bin/env python3
"""Tiny character BiGRU punctuation model (docs/PUNCT_NN.md).

Same task and corpus as the Phase 18 log-linear model
(scripts/build_punct_corpus.py ``train_join.tsv``): after each character,
classes none / 、 / 。 / ？ (inner) and, at the end of a segment, 。 / ？ /
continues. The forward GRU state at a position only sees the left context,
so the end head also scores any prefix (commit cuts).

* inner(i)  = W_in · [fw_i ; bw_{i+1}]  (4 classes)
* end(j)    = W_end · fw_j               (3 classes)

Exported as ONNX (ids [1, T] → inner [1, T, 4], end [1, T, 3] log-probs);
``NnPunct`` mirrors ``punct_model.LogLinearPunct`` (inner_logprobs /
end_logprobs / punctuate) so scripts/eval_punct_conv.py can evaluate and
tune it unchanged.

    python scripts/train_punct_nn.py --data .cache/eval/punct_data --out .cache/punct_nn/punct_gru.onnx
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


class NnPunct:
    """ONNX scorer with the LogLinearPunct decision rule (thresholds tuned the same way)."""

    def __init__(self, path: str | Path, **kw) -> None:
        import onnxruntime as ort

        from sherpa_embed_asr.punct_model import LogLinearPunct

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        meta = json.loads(Path(str(path) + ".vocab.json").read_text(encoding="utf-8"))
        self.stoi = {c: i for i, c in enumerate(meta["chars"])}
        self.rule = LogLinearPunct(**{**meta.get("params", {}), **kw})
        self.rule.inner_logprobs = self.inner_logprobs
        self.rule.end_logprobs = self.end_logprobs
        self._key = None
        self._inner = self._end = None

    def _run(self, s: str) -> None:
        if s == self._key:
            return
        ids = np.array([[self.stoi.get(c, 1) for c in s]], dtype=np.int64)
        self._inner, self._end = (x[0] for x in self.sess.run(None, {"ids": ids}))
        self._key = s

    def inner_logprobs(self, s: str, i: int) -> list[float]:
        self._run(s)
        return [float(x) for x in self._inner[i]]

    def end_logprobs(self, s: str) -> list[float]:
        self._run(s)
        return [float(x) for x in self._end[len(s) - 1]]

    def punctuate(self, text: str, char_times=None, **kw) -> str:  # noqa: ANN001
        return self.rule.punctuate(text, char_times, **kw)

    def __getattr__(self, name: str):  # thresholds etc. of the rule
        return getattr(self.__dict__["rule"], name)


def main() -> int:
    import torch
    from torch import nn

    from sherpa_embed_asr.punct_model import ll_boundaries

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=REPO / ".cache/eval/punct_data")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=int, default=4000)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=120)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)

    def load(split: str) -> list[tuple[str, list[int]]]:
        rows = []
        for line in open(a.data / f"{split}_join.tsv", encoding="utf-8"):
            _, t = line.rstrip("\n").split("\t", 1)
            plain, lab = ll_boundaries(t)
            if 2 <= len(plain) <= a.max_len:
                rows.append((plain, lab))
        return rows

    train, dev = load("train"), load("dev")
    freq = Counter(c for p, _ in train for c in p)
    chars = ["<pad>", "<unk>"] + [c for c, _ in freq.most_common(a.vocab)]
    stoi = {c: i for i, c in enumerate(chars)}
    print(f"train {len(train):,} dev {len(dev):,} vocab {len(chars)}", flush=True)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(len(chars), a.emb, padding_idx=0)
            self.rnn = nn.GRU(a.emb, a.hidden, num_layers=a.layers, batch_first=True, bidirectional=True)
            self.inner = nn.Linear(2 * a.hidden, 4)
            self.end = nn.Linear(a.hidden, 3)

        def forward(self, ids):  # noqa: ANN001
            h, _ = self.rnn(self.emb(ids))
            fw, bw = h[..., : a.hidden], h[..., a.hidden :]
            bw_next = torch.cat([bw[:, 1:], torch.zeros_like(bw[:, :1])], dim=1)
            inner = torch.log_softmax(self.inner(torch.cat([fw, bw_next], dim=-1)), dim=-1)
            end = torch.log_softmax(self.end(fw), dim=-1)
            return inner, end

    net = Net()
    print("params", sum(p.numel() for p in net.parameters()), flush=True)

    def batch(rows: list[tuple[str, list[int]]], rng: random.Random):
        """ids, inner labels (-100 = ignore), end targets at one position per row.

        A forward GRU over padded rows would see the padding only after the
        last real char, so fw states are unaffected; the backward direction
        is handled by packing.
        """
        T = max(len(p) for p, _ in rows)
        ids = np.zeros((len(rows), T), np.int64)
        lab = np.full((len(rows), T), -100, np.int64)
        lens = np.zeros(len(rows), np.int64)
        epos = np.zeros(len(rows), np.int64)
        ecls = np.zeros(len(rows), np.int64)
        for r, (p, l) in enumerate(rows):
            n = len(p)
            ids[r, :n] = [stoi.get(c, 1) for c in p]
            lab[r, : n - 1] = l[: n - 1]
            lens[r] = n
            # end example: the real end (class from its mark) or a random cut
            if l[-1] in (2, 3) and rng.random() < 0.5:
                epos[r], ecls[r] = n - 1, 0 if l[-1] == 2 else 1
            else:
                j = rng.randrange(0, n - 1) if n > 1 else 0
                epos[r] = j
                ecls[r] = 0 if l[j] == 2 else 1 if l[j] == 3 else 2
        return (torch.from_numpy(ids), torch.from_numpy(lab), torch.from_numpy(lens),
                torch.from_numpy(epos), torch.from_numpy(ecls))

    def run(ids, lens):  # noqa: ANN001
        packed = nn.utils.rnn.pack_padded_sequence(net.emb(ids), lens, batch_first=True, enforce_sorted=False)
        h, _ = net.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=ids.shape[1])
        fw, bw = h[..., : a.hidden], h[..., a.hidden :]
        bw_next = torch.cat([bw[:, 1:], torch.zeros_like(bw[:, :1])], dim=1)
        inner = torch.log_softmax(net.inner(torch.cat([fw, bw_next], dim=-1)), dim=-1)
        end = torch.log_softmax(net.end(fw), dim=-1)
        return inner, end

    # class weights: commas are rare and the target metric is F1
    counts = np.bincount(np.concatenate([np.array(l[:-1], np.int64) for _, l in train[:200000]]), minlength=4)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.3, dtype=torch.float32)
    w = w / w[0]
    print("class counts", counts.tolist(), "weights", [round(x, 2) for x in w.tolist()], flush=True)
    steps = int(a.epochs * len(train) / a.batch)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    rng = random.Random(0)
    # length-bucketed batches (less padding)
    order = sorted(range(len(train)), key=lambda i: len(train[i][0]))
    chunks = [order[i : i + a.batch] for i in range(0, len(order), a.batch)]
    t0 = time.time()
    step = 0

    def dev_eval() -> str:
        net.eval()
        tp = fp = fn = 0
        etp = efp = efn = 0
        with torch.no_grad():
            r2 = random.Random(1)
            for i in range(0, min(len(dev), 6000), 256):
                ids, lab, lens, _, _ = batch(dev[i : i + 256], r2)
                inner, _ = run(ids, lens)
                pred = inner.argmax(-1)
                m = lab != -100
                tp += int(((pred == 1) & (lab == 1) & m).sum())
                fp += int(((pred == 1) & (lab != 1) & m).sum())
                fn += int(((pred != 1) & (lab == 1) & m).sum())
                pe, le = (pred >= 2) & m, (lab >= 2) & m
                etp += int((pe & le).sum())
                efp += int((pe & ~le).sum())
                efn += int((~pe & le).sum())
        net.train()
        f = 2 * tp / max(1, 2 * tp + fp + fn)
        fe = 2 * etp / max(1, 2 * etp + efp + efn)
        return f"dev comma F1 {f:.3f} end F1 {fe:.3f}"

    while step < steps:
        rng.shuffle(chunks)
        for ch in chunks:
            if step >= steps:
                break
            ids, lab, lens, epos, ecls = batch([train[i] for i in ch], rng)
            inner, end = run(ids, lens)
            loss_i = nn.functional.nll_loss(inner.reshape(-1, 4), lab.reshape(-1), weight=w, ignore_index=-100)
            loss_e = nn.functional.nll_loss(end[torch.arange(len(ch)), epos], ecls)
            loss = loss_i + 0.5 * loss_e
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0 and step % 1000:
                print(f"step {step}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
            if step % 1000 == 0 or step == steps:
                print(f"step {step}/{steps} loss {loss.item():.3f} {dev_eval()} {time.time() - t0:.0f}s", flush=True)
    net.eval()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, torch.ones(1, 8, dtype=torch.int64), str(a.out), input_names=["ids"],
                      output_names=["inner", "end"], dynamic_axes={"ids": {1: "T"}, "inner": {1: "T"}, "end": {1: "T"}},
                      opset_version=17, dynamo=False)
    meta = {"chars": chars, "params": {}}
    Path(str(a.out) + ".vocab.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    from onnxruntime.quantization import QuantType, quantize_dynamic

    q = a.out.with_name(a.out.stem + ".int8.onnx")
    quantize_dynamic(str(a.out), str(q), weight_type=QuantType.QInt8)
    Path(str(q) + ".vocab.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.2f} MB, int8 {q.stat().st_size / 1e6:.2f} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
