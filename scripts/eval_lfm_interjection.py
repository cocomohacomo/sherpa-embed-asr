#!/usr/bin/env python3
"""Interjection removal by LFM context dependence (docs/CER_TARGET.md).

No choice question: for each sentence of a final, kana heads of 1-4
characters are scored by how much the rest depends on them under LFM2.5,

    PMI(head; rest) = log P(rest | head) - log P(rest)

An interjection (え / うお / フフ / さあ ...) is independent of what follows
(PMI ~ 0 or below); the first word of the sentence is not (PMI >> 0). The
longest head with PMI < theta is dropped.

``boundary``: LFM's probability of a phrase boundary right after the head,
P(、。！？ | head) — high after an exclamation (えっ、 / おい！), low after
the first word of a sentence (私 / また). The longest kana head (1-4 chars)
with P >= theta is dropped; a final that is only such a head is dropped.

Thresholds are tuned on one corpus and tested on the other; also reported:
a fixed word list (no LFM). ``--engine-jvnv / --engine-reazon`` pick the
engine outputs (eval_engine_correction.py rows).

    python scripts/eval_lfm_interjection.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
KANA = re.compile(r"^[ぁ-ゖァ-ーー]+$")
SPLIT = re.compile(r"(?<=[。？！])")
WORDS = ("えっ", "ええ", "えー", "え", "あっ", "ああ", "あー", "あ", "うお", "うわ", "わあ", "おお", "おっ", "ほう", "ふふ",
         "フフ", "フッ", "チッ", "ハハッ", "ウフフ", "うん", "はい", "さあ", "まあ", "いや")


def sentences(text: str) -> list[str]:
    return [s for s in SPLIT.split(text) if s]


def main() -> int:
    from cer_breakdown import canon_numerals
    from eval_choice_correction import Lm
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    import argparse

    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-reazon", default=".cache/ctxcorr/engine_reazon_gate.json")
    ap.add_argument("--engine-jvnv", default=".cache/ctxcorr/engine_jvnv.json")
    args = ap.parse_args()
    lm = Lm(REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf", 1)
    marks = sorted({lm.tok(m)[0] for m in ("、", "。", "！", "？", "!", "?", "…")})

    def p_boundary(head: str) -> float:
        dist = lm._run(lm.tok(head))[-1]
        return float(np.exp(dist[marks]).sum())

    data = {}
    for tag, path in (("reazon", args.engine_reazon), ("jvnv", args.engine_jvnv)):
        rows = json.loads((REPO / path).read_text(encoding="utf-8"))["rows"]
        items = []
        for r in rows:
            sents = []
            for s in sentences(r["before"]):
                plain = normalize_for_cer(s)
                heads = []
                for L in range(1, 5):
                    h, rest = plain[:L], plain[L:]
                    if len(rest) < 2 or not KANA.match(h):
                        break
                    pmi = lm.loglik(h + rest) - lm.loglik(h) - lm.loglik(rest)
                    heads.append((L, pmi, p_boundary(h)))
                if 1 <= len(plain) <= 4 and KANA.match(plain):
                    heads.append((len(plain), 99.0, p_boundary(plain)))  # the whole final
                sents.append({"plain": plain, "heads": heads})
            items.append({"ref": r["ref"], "sents": sents})
        data[tag] = items

    def apply(items, theta: float | None, words: bool = False, boundary: float | None = None) -> list[str]:
        out = []
        for it in items:
            text = ""
            for s in it["sents"]:
                cut = 0
                if words:
                    cut = next((len(w) for w in WORDS if s["plain"].startswith(w) and len(s["plain"]) > len(w) + 1), 0)
                elif boundary is not None:
                    for L, _pmi, pb in s["heads"]:
                        if pb >= boundary:
                            cut = L
                elif theta is not None:
                    for L, pmi, _pb in s["heads"]:
                        if pmi < theta:
                            cut = L
                text += s["plain"][cut:]
            out.append(text)
        return out

    def cer(items, hyps) -> float:
        e = n = 0
        for it, h in zip(items, hyps):
            o = character_error_ops(canon_numerals(normalize_for_cer(it["ref"])), canon_numerals(h))
            e += o.sub + o.ins + o.delete
            n += o.ref_chars
        return round(e / max(1, n), 4)

    grid = [-2.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    bgrid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    report = {}
    for tag, items in data.items():
        report[tag] = {"none": cer(items, apply(items, None)), "word_list": cer(items, apply(items, None, True)),
                       "pmi": {str(t): cer(items, apply(items, t)) for t in grid},
                       "boundary": {str(b): cer(items, apply(items, None, boundary=b)) for b in bgrid}}
    for tune, test in (("jvnv", "reazon"), ("reazon", "jvnv")):
        best = min(grid, key=lambda t: report[tune]["pmi"][str(t)])
        bb = min(bgrid, key=lambda t: report[tune]["boundary"][str(t)])
        report[f"tuned_on_{tune}"] = {"pmi_theta": best, f"{test}_pmi": report[test]["pmi"][str(best)],
                                      "boundary_theta": bb, f"{test}_boundary": report[test]["boundary"][str(bb)]}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
