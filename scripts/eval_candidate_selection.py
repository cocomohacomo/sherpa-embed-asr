#!/usr/bin/env python3
"""Correction candidate selection: which model picks the right word? (docs/CONTEXT_CORRECTION.md)

The selection step of detect → generate → select. Items come from real
Zipformer errors (``.cache/ctxcorr/<tag>_asr.json`` from
eval_context_correction.py): every aligned error span (1–6 characters on
either side) becomes a question

    sentence with the span left open, candidates = {correct, ASR's, ...}

* pair: correct vs ASR's version (the decision a corrector must make)
* four: + two distractors (correct spans of other items, same length if any)

Selectors (``--selector``):

* ``lfm:<gguf>`` — sentence log-likelihood under the LLM (one forward pass
  per candidate, no generation; llama-cpp-python), highest wins.
* ``onnx:<model.onnx>`` — the same log-likelihood on an LFM2 ONNX export
  (e.g. LiquidAI/LFM2.5-230M-ONNX model_q4.onnx) through onnxruntime,
  prefill only with empty caches; tokenizer.json is looked up next to the
  model or one directory up.
* ``hf:<model dir or Hub id>`` — the same log-likelihood with Hugging Face
  transformers on the CPU (FP32), for models with no GGUF yet (screening).
* ``kev:<server URL>`` — a running Kev server (TypeSafe System One API,
  POST /v1/systemone) asked a ``choice`` question; needs the Kev repository
  and its weights, which this script does not install.

    python scripts/eval_candidate_selection.py --tag jvnv --selector lfm:models/lfm/LFM2.5-230M-Q8_0.gguf
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
CACHE = REPO / ".cache" / "ctxcorr"


def _align(ref: str, hyp: str) -> list[tuple[str, int, int, int, int]]:
    """Edit-alignment ops as (op, ref_i, ref_j, hyp_i, hyp_j) runs of non-matches."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            path.append(("M" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif j > 0 and d[i, j] == d[i, j - 1] + 1:
            path.append(("I", i, j - 1))
            j -= 1
        else:
            path.append(("D", i - 1, j))
            i -= 1
    path.reverse()
    runs, cur = [], None
    for op, ri, hj in path:
        if op == "M":
            if cur:
                runs.append(cur)
                cur = None
            continue
        if cur is None:
            cur = [ri, ri, hj, hj]
        if op in ("S", "D"):
            cur[1] = ri + 1
        if op in ("S", "I"):
            cur[3] = hj + 1
        cur[0] = min(cur[0], ri)
        cur[2] = min(cur[2], hj)
    if cur:
        runs.append(cur)
    return [("E", a, b, c, e) for a, b, c, e in runs]


def build_items(tag: str, seed: int = 7) -> list[dict]:
    from sherpa_embed_asr.cer import normalize_for_cer

    rows = json.loads((CACHE / f"{tag}_asr.json").read_text(encoding="utf-8"))
    items = []
    for r in rows:
        ref, hyp = normalize_for_cer(r["ref"]), normalize_for_cer(r["hyp"])
        for _op, a, b, c, e in _align(ref, hyp):
            rs, hs = ref[a:b], hyp[c:e]
            if not rs or not hs or len(rs) > 6 or len(hs) > 6:
                continue  # pure insertions / deletions have no candidate pair
            items.append({"left": ref[:a], "right": ref[b:], "correct": rs, "asr": hs})
    rng = random.Random(seed)
    for it in items:
        pool = [x["correct"] for x in items if x["correct"] not in (it["correct"], it["asr"])]
        same = [p for p in pool if len(p) == len(it["correct"])] or pool
        it["distractors"] = rng.sample(same, k=min(2, len(same)))
    return items


class LfmSelector:
    def __init__(self, gguf: str, threads: int) -> None:
        from llama_cpp import Llama

        self.llm = Llama(model_path=gguf, n_ctx=1024, n_threads=threads, logits_all=True, verbose=False)
        self.name = f"lfm:{Path(gguf).name}"

    def _loglik(self, text: str) -> float:
        bos = self.llm.tokenize(b"", add_bos=True)
        toks = self.llm.tokenize(text.encode("utf-8"), add_bos=False)
        self.llm.reset()
        self.llm.eval(bos + toks)
        sc = np.array(self.llm.scores[: len(bos) + len(toks)])
        total = 0.0
        for k, t in enumerate(toks):
            row = sc[len(bos) + k - 1]
            m = row.max()
            total += row[t] - (m + math.log(np.exp(row - m).sum()))
        return float(total)

    def choose(self, left: str, right: str, options: list[str]) -> list[float]:
        ll = np.array([self._loglik(left + o + right) for o in options])
        p = np.exp(ll - ll.max())
        return list(p / p.sum())


class HfSelector:
    """Sentence log-likelihood with transformers (CPU, FP32): screening of a model before a GGUF exists."""

    def __init__(self, model: str, threads: int) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(max(1, threads))
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float32).eval()
        self.bos = [self.tok.bos_token_id] if self.tok.bos_token_id is not None else []
        self.name = f"hf:{model}"

    def _loglik(self, text: str) -> float:
        toks = self.tok(text, add_special_tokens=False)["input_ids"]
        ids = self.bos + toks
        start = len(self.bos)
        if not self.bos:  # no BOS: the first token is not scored
            start = 1
        with self.torch.no_grad():
            logits = self.model(self.torch.tensor([ids])).logits[0].double()
        lp = self.torch.log_softmax(logits, dim=-1)
        return float(sum(lp[k - 1, ids[k]] for k in range(start, len(ids))))

    def choose(self, left: str, right: str, options: list[str]) -> list[float]:
        ll = np.array([self._loglik(left + o + right) for o in options])
        p = np.exp(ll - ll.max())
        return list(p / p.sum())


class OnnxSelector:
    """Prefill-only LFM2 scoring on onnxruntime (no KV-cache loop, no server)."""

    def __init__(self, path: str, threads: int) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model = Path(path)
        tok = next(p for p in (model.with_name("tokenizer.json"), model.parent.parent / "tokenizer.json")
                   if p.is_file())
        self.tok = Tokenizer.from_file(str(tok))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
        self.cache = {}
        for i in self.sess.get_inputs():
            if i.name.startswith(("past_conv", "past_key_values")):
                shape = [1 if d == "batch_size" else 0 if isinstance(d, str) else d for d in i.shape]
                self.cache[i.name] = np.zeros(shape, dtype=np.float32)
        self.bos = 1
        self.name = f"onnx:{model.name}"

    def logprobs(self, text: str) -> tuple[list[int], np.ndarray]:
        """Token ids of ``text`` and log P(token | prefix) for each."""
        toks = self.tok.encode(text, add_special_tokens=False).ids
        ids = np.array([[self.bos, *toks]], dtype=np.int64)
        n = ids.shape[1]
        feeds = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                 "position_ids": np.arange(n, dtype=np.int64)[None], **self.cache}
        logits = self.sess.run(["logits"], feeds)[0][0, :-1]
        m = logits.max(axis=1, keepdims=True)
        lse = (m + np.log(np.exp(logits - m).sum(axis=1, keepdims=True)))[:, 0]
        return toks, logits[np.arange(len(toks)), toks] - lse

    def _loglik(self, text: str) -> float:
        return float(self.logprobs(text)[1].sum())

    choose = LfmSelector.choose


class KevSelector:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/") + "/v1/systemone"
        self.name = f"kev:{url}"

    def choose(self, left: str, right: str, options: list[str]) -> list[float]:
        body = {
            "state": f"音声認識の結果: {left}［？］{right}",
            "model": "kev-latest",
            "questions": {"fill": {"type": "choice", "options": options,
                                   "instructions": "［？］に入る正しい語はどれですか。"}},
        }
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"),
                                     headers={"content-type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        probs = out["choices"]["fill"]["probabilities"]  # TypeSafe System One response
        return [float(probs.get(o, 0.0)) for o in options]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="jvnv")
    ap.add_argument("--selector", required=True, help="lfm:<gguf> | hf:<model> | onnx:<model.onnx> | kev:<url>")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    items = build_items(a.tag)
    if a.limit:
        items = items[: a.limit]
    kind, _, arg = a.selector.partition(":")
    sel = {"lfm": LfmSelector, "hf": HfSelector, "onnx": OnnxSelector}[kind](arg, a.threads) if kind != "kev" else KevSelector(arg)
    res = {"pair": [0, 0], "four": [0, 0]}
    brier = {"pair": 0.0, "four": 0.0}
    t0 = time.perf_counter()
    calls = 0
    rng = random.Random(3)
    for it in items:
        for mode, opts in (("pair", [it["correct"], it["asr"]]), ("four", [it["correct"], it["asr"], *it["distractors"]])):
            if mode == "four" and len(opts) < 4:
                continue
            order = list(range(len(opts)))
            rng.shuffle(order)  # no position bias
            shown = [opts[i] for i in order]
            p = sel.choose(it["left"], it["right"], shown)
            calls += 1
            pick = int(np.argmax(p))
            correct_pos = order.index(0)
            res[mode][0] += int(pick == correct_pos)
            res[mode][1] += 1
            brier[mode] += sum((p[k] - (1.0 if k == correct_pos else 0.0)) ** 2 for k in range(len(p)))
    wall = time.perf_counter() - t0
    report = {"tag": a.tag, "selector": sel.name, "items": len(items),
              "pair_accuracy": round(res["pair"][0] / max(1, res["pair"][1]), 3),
              "four_accuracy": round(res["four"][0] / max(1, res["four"][1]), 3),
              "pair_brier": round(brier["pair"] / max(1, res["pair"][1]), 3),
              "four_brier": round(brier["four"] / max(1, res["four"][1]), 3),
              "sec_per_decision": round(wall / max(1, calls), 3)}
    print(json.dumps(report, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
