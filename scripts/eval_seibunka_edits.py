#!/usr/bin/env python3
"""Constrained 正文化: fixed edit types, LFM2.5 only judges (docs/SEIBUNKA.md).

Free generation by LFM2.5 <= 1.2B rewrites what was said
(eval_seibunka.py). Here the text can change only by:

1. filler / interjection deletion at a sentence head (word list), also a
   sentence that is only an interjection; with --gate, kept only when LFM
   reads the rest at least as naturally per token (mean log-prob) as the
   whole — a per-token comparison, so a deletion is not favoured just for
   being shorter;
2. kanji numerals -> digits (rule);
3. the sentence-final "です/ます" layer is left alone (no style change).

    python scripts/eval_seibunka_edits.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
FILLERS = sorted(("えー えーと えっと えっ ええ え あのー あの あー ああ あっ あ うーん うん うわっ うわ うお おお おっ "
                  "まあ まぁ そのー ほら ねえ ねぇ わあ わぁ ワオ ほう ほぉ ふふ フフ ウフフ ハハッ フッ チッ げっ "
                  "おい いや はい さあ よし").split(), key=len, reverse=True)
SENT = re.compile(r"[^。？！]+[。？！]?")


def main() -> int:
    from cer_breakdown import canon_numerals
    from eval_choice_correction import Lm
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    lm = Lm(REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf", 1)

    def per_tok(text: str) -> float:
        n = max(1, len(lm.tok(text)))
        return lm.loglik(text) / n

    def edit(text: str, gate: bool, numerals: bool) -> str:
        out = []
        for m in SENT.finditer(text):
            s = m.group(0)
            body = s.rstrip("。？！")
            tail = s[len(body):]
            plain = body.lstrip("、 ")
            head = next((w for w in FILLERS if plain.startswith(w)), None)
            if head:
                rest = plain[len(head):].lstrip("、 ")
                if not rest:  # the sentence is only an interjection
                    if not gate or len(head) <= 3:
                        continue
                elif not gate or per_tok(rest) >= per_tok(plain):
                    plain = rest
            out.append(plain + tail)
        t = "".join(out)
        return canon_numerals(t) if numerals else t

    def cer(rows, hyps) -> float:
        e = n = 0
        for r, h in zip(rows, hyps):
            o = character_error_ops(canon_numerals(normalize_for_cer(r["ref"])), normalize_for_cer(h))
            e += o.sub + o.ins + o.delete
            n += o.ref_chars
        return round(e / max(1, n), 4)

    report = {}
    for tag, path in (("jvnv", ".cache/ctxcorr/engine_jvnv.json"), ("reazon", ".cache/ctxcorr/engine_reazon_gate.json")):
        rows = json.loads((REPO / path).read_text(encoding="utf-8"))["rows"]
        base = [r["after"] for r in rows]  # the engine's corrected finals
        report[tag] = {"input": cer(rows, base),
                       "numerals_only": cer(rows, [canon_numerals(b) for b in base]),
                       "fillers": cer(rows, [edit(b, False, True) for b in base]),
                       "fillers+lfm_gate": cer(rows, [edit(b, True, True) for b in base])}
        print(tag, report[tag], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
