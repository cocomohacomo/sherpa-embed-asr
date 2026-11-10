#!/usr/bin/env python3
"""Automatic hotword feedback from the transcript (docs/LFM_HOTWORDS.md).

Idea: terms recognized earlier in a session (katakana / kanji words) go back
into the decoder as hotwords, so later occurrences come out right. Measured
in three parts because these corpora barely repeat domain terms:

1. ``gain``  — beam search with the utterance's own reference terms as
   hotwords (the best case: the term was recognized right earlier);
2. ``harm``  — beam search with 50 terms of other utterances (what a pool
   holds that does not belong to this utterance), and both together;
3. ``pool``  — which terms taken from the ASR output are right (appear in
   the reference): no filter / ASR confidence / ASR + LFM surprisal. A wrong
   term in the pool would push the same error into later finals.

    python scripts/eval_auto_hotwords.py
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
TERM = re.compile(r"[ァ-ヴー]{3,}|[一-龯々]{2,}")
CORPORA = (("reazon", REPO / ".cache/reazon_gate", 100), ("jvnv", REPO / ".cache/eval/jvnv", 150))


def terms(text: str) -> list[str]:
    return list(dict.fromkeys(TERM.findall(text)))


def main() -> int:
    import sherpa_onnx as so

    from eval_choice_correction import Lm
    from eval_noise_robustness import ZIP, load_corpus
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
    from sherpa_embed_asr.textpost import convert_numerals

    vocab = {ln.split()[0] for ln in (ZIP / "tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}

    def ok(t: str) -> bool:
        return all(c in vocab for c in t)

    rec = {}
    for method in ("greedy_search", "modified_beam_search"):
        rec[method] = so.OfflineRecognizer.from_transducer(
            encoder=str(ZIP / "encoder-epoch-99-avg-1.int8.onnx"), decoder=str(ZIP / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(ZIP / "joiner-epoch-99-avg-1.int8.onnx"), tokens=str(ZIP / "tokens.txt"), num_threads=2,
            decoding_method=method, max_active_paths=4, hotwords_score=1.5)
    pad = np.zeros(4800, dtype=np.float32)

    def decode(method: str, audio: np.ndarray, hot: list[str], score: float) -> str:
        r = rec[method]
        lines = [f"{t} :{score}" for t in hot if ok(t)]
        st = r.create_stream(hotwords="\n".join(lines)) if lines else r.create_stream()
        st.accept_waveform(16000, np.concatenate([pad, audio, pad]))
        r.decode_stream(st)
        return convert_numerals(st.result.text, "digits")

    def cer(refs: list[str], hyps: list[str]) -> float:
        e = n = 0
        for r, h in zip(refs, hyps):
            o = character_error_ops(normalize_for_cer(r), normalize_for_cer(h))
            e += o.sub + o.ins + o.delete
            n += o.ref_chars
        return round(e / max(1, n), 4)

    lm = Lm(REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf", 1)
    report = {}
    for tag, corpus, count in CORPORA:
        utts, _ = load_corpus(corpus, count)
        refs = [u["text"] for u in utts]
        own = [terms(normalize_for_cer(r)) for r in refs]
        rng = random.Random(5)
        others = []
        for i in range(len(utts)):
            pool = [t for j, ts in enumerate(own) if j != i for t in ts if t not in own[i]]
            others.append(rng.sample(pool, min(50, len(pool))))
        res = {}
        t0 = time.perf_counter()
        res["greedy"] = cer(refs, [decode("greedy_search", u["audio"], [], 0) for u in utts])
        res["beam"] = cer(refs, [decode("modified_beam_search", u["audio"], [], 0) for u in utts])
        for s in (1.0, 2.0):
            res[f"gain_own_terms@{s}"] = cer(refs, [decode("modified_beam_search", u["audio"], own[i], s)
                                                   for i, u in enumerate(utts)])
            res[f"harm_50_other@{s}"] = cer(refs, [decode("modified_beam_search", u["audio"], others[i], s)
                                                  for i, u in enumerate(utts)])
            res[f"own+50_other@{s}"] = cer(refs, [decode("modified_beam_search", u["audio"], own[i] + others[i], s)
                                                 for i, u in enumerate(utts)])
        res["decode_wall_sec"] = round(time.perf_counter() - t0, 1)

        # ---- pool hygiene: terms taken from the (greedy) ASR output ----
        cache = {r["id"]: r for r in json.loads((REPO / ".cache/ctxcorr" / f"{tag}_asr.json").read_text(encoding="utf-8"))}
        cands = []
        for u, r in zip(utts, refs):
            row = cache.get(u["id"])
            if not row:
                continue
            chars, lps = [], []
            for tok, lp in zip(row["tokens"], row["logprobs"]):
                for ch in tok:
                    if normalize_for_cer(ch):
                        chars.append(normalize_for_cer(ch))
                        lps.append(lp)
            hyp = "".join(chars)
            if not hyp:
                continue
            sur = lm.surprisal(hyp)
            ref = normalize_for_cer(r)
            for m in TERM.finditer(hyp):
                a, b = m.span()
                cands.append({"term": m.group(0), "right": m.group(0) in ref,
                              "asr": float(np.mean(lps[a:b])), "lm": float(np.mean(sur[a:b]))})
        pool = {"terms": len(cands), "right_share_no_filter": round(float(np.mean([c["right"] for c in cands])), 3)}
        for name, keep in (("asr>=-0.1", lambda c: c["asr"] >= -0.1),
                           ("asr>=-0.05", lambda c: c["asr"] >= -0.05),
                           ("asr>=-0.1&lm<=6", lambda c: c["asr"] >= -0.1 and c["lm"] <= 6.0),
                           ("asr>=-0.1&lm<=4", lambda c: c["asr"] >= -0.1 and c["lm"] <= 4.0),
                           ("asr>=-0.05&lm<=4", lambda c: c["asr"] >= -0.05 and c["lm"] <= 4.0)):
            k = [c for c in cands if keep(c)]
            pool[name] = {"kept": len(k), "right_share": round(float(np.mean([c["right"] for c in k])), 3) if k else None,
                          "wrong_kept": sum(not c["right"] for c in k)}
        res["pool"] = pool
        report[tag] = res
        print(tag, json.dumps(res, ensure_ascii=False), flush=True)
    out = REPO / ".cache" / "ctxcorr" / "auto_hotwords.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
