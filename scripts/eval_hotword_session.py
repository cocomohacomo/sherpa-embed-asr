#!/usr/bin/env python3
"""Automatic hotword feedback over a session (docs/LFM_HOTWORDS.md).

Utterances are decoded in corpus order as one session. After each final,
its katakana / kanji terms that the ASR was sure of (mean token log-prob
>= --asr-min) — and, with --lm-max, that LFM2.5 does not find surprising in
the sentence (mean surprisal <= --lm-max) — join a pool; the pool (most
recent --pool terms, counted by occurrences) is the hotword list of the
next decodes. Modes:

* ``main``  — every final is decoded with beam search + the pool;
* ``flagged`` — finals stay greedy; a final with a token at or below
  --flag-logprob is decoded again with the pool (the correction worker's
  re-decode) and the re-decoded text replaces it.

    python scripts/eval_hotword_session.py --mode flagged
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
TERM = re.compile(r"[ァ-ヴー]{3,}|[一-龯々]{2,}")


def main() -> int:
    import sherpa_onnx as so

    from eval_noise_robustness import ZIP, load_corpus
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
    from sherpa_embed_asr.textpost import convert_numerals

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("main", "flagged"), default="flagged")
    ap.add_argument("--score", type=float, default=1.5)
    ap.add_argument("--asr-min", type=float, default=-0.1)
    ap.add_argument("--lm-max", type=float, default=0.0, help="0 = no LFM filter")
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--flag-logprob", type=float, default=-0.5)
    ap.add_argument("--no-hot", action="store_true", help="control: same re-decodes, empty pool")
    a = ap.parse_args()
    vocab = {ln.split()[0] for ln in (ZIP / "tokens.txt").read_text(encoding="utf-8").splitlines() if ln.strip()}
    mk = lambda m: so.OfflineRecognizer.from_transducer(  # noqa: E731
        encoder=str(ZIP / "encoder-epoch-99-avg-1.int8.onnx"), decoder=str(ZIP / "decoder-epoch-99-avg-1.onnx"),
        joiner=str(ZIP / "joiner-epoch-99-avg-1.int8.onnx"), tokens=str(ZIP / "tokens.txt"), num_threads=2,
        decoding_method=m, max_active_paths=4, hotwords_score=a.score)
    greedy, beam = mk("greedy_search"), mk("modified_beam_search")
    lm = None
    if a.lm_max > 0:
        from eval_choice_correction import Lm

        lm = Lm(REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf", 1)
    pad = np.zeros(4800, dtype=np.float32)

    def decode(r, audio, hot):
        lines = [f"{t} :{a.score}" for t in hot if all(c in vocab for c in t)]
        st = r.create_stream(hotwords="\n".join(lines)) if lines else r.create_stream()
        st.accept_waveform(16000, np.concatenate([pad, audio, pad]))
        r.decode_stream(st)
        res = st.result
        return res.text, list(res.tokens), [float(x) for x in res.ys_log_probs]

    report = {"mode": a.mode, "score": a.score, "asr_min": a.asr_min, "lm_max": a.lm_max}
    import os

    lim = int(os.environ.get("HS_LIMIT", "0"))
    for tag, corpus, count in (("reazon", REPO / ".cache/reazon_gate", lim or 200), ("jvnv", REPO / ".cache/eval/jvnv", lim or 150)):
        utts, _ = load_corpus(corpus, count)
        pool: collections.OrderedDict[str, int] = collections.OrderedDict()
        base, fb = [], []
        added = wrong = redecoded = 0
        for u in utts:
            ref = normalize_for_cer(u["text"])
            hot = [] if a.no_hot else list(pool)[-a.pool:]
            g_text, g_tok, g_lp = decode(greedy, u["audio"], [])
            base.append(g_text)
            if a.mode == "main":
                text, tok, lp = decode(beam, u["audio"], hot)
            else:
                text, tok, lp = g_text, g_tok, g_lp
                if (hot or a.no_hot) and lp and min(lp) <= a.flag_logprob:
                    text, tok, lp = decode(beam, u["audio"], hot)
                    redecoded += 1
            fb.append(text)
            # terms of this final that join the pool
            chars, cl = [], []
            for t, p in zip(tok, lp):
                for ch in t:
                    if normalize_for_cer(ch):
                        chars.append(normalize_for_cer(ch))
                        cl.append(p)
            hyp = "".join(chars)
            sur = lm.surprisal(hyp) if (lm and hyp) else None
            if os.environ.get("HS_DEBUG"):
                print(repr(hyp), None if sur is None else [round(x, 1) for x in sur][:12])
            for m in TERM.finditer(hyp):
                s, e = m.span()
                if np.mean(cl[s:e]) < a.asr_min:
                    continue
                if os.environ.get("HS_DEBUG"):
                    print(m.group(0), round(float(np.mean(cl[s:e])), 3), None if sur is None else round(float(np.mean(sur[s:e])), 2))
                if sur is not None and np.mean(sur[s:e]) > a.lm_max:
                    continue
                term = m.group(0)
                pool.pop(term, None)
                pool[term] = pool.get(term, 0) + 1
                added += 1
                wrong += term not in ref

        def cer(hyps):
            e = n = 0
            for u, h in zip(utts, hyps):
                o = character_error_ops(normalize_for_cer(u["text"]), normalize_for_cer(convert_numerals(h, "digits")))
                e += o.sub + o.ins + o.delete
                n += o.ref_chars
            return round(e / max(1, n), 4)

        report[tag] = {"utterances": len(utts), "cer_greedy": cer(base), "cer_feedback": cer(fb),
                       "redecoded": redecoded, "terms_added": added, "terms_wrong": wrong,
                       "changed": sum(x != y for x, y in zip(base, fb))}
        print(tag, json.dumps(report[tag], ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
