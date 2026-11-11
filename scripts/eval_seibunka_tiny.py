#!/usr/bin/env python3
"""正文化 with a tiny scorer instead of LFM2.5 (docs/SEIBUNKA_TINY.md).

Same constrained algorithm as the library (python/sherpa_embed_asr/seibunka.py
scored mode, Mozc-derived table, window of 3 previous 正文, margin 1.0 nat,
ambiguity 1.0, only the dominant / window spelling is applied, the rest are
suggestions); only the sentence log-likelihood changes:

* ``lfm``: LFM2.5-230M-ja (llama.cpp) — the shipped scorer;
* ``ngram:<npz|bin>``: character n-gram (scripts/train_char_ngram.py);
* ``dict``: no model — the dominant Mozc spelling always (upper bound of edits).

``--keep``: (reading, spelling) pairs not converted (configs/seibunka_keep.tsv).

Each corpus (engine finals of JVNV 150 / ReazonSpeech 100, .cache/ctxcorr) is
one session. Reports CER, 表記ゆれ, edits, seconds per sentence.

    python scripts/eval_seibunka_tiny.py --scorers lfm,ngram:configs/seibunka_ngram.bin --keep configs/seibunka_keep.tsv
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
LFM = REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf"
DICT = REPO / "models/seibunka/kana_kanji.tsv"


def _drop_keep(norm, keep_path: str) -> None:  # noqa: ANN001
    """Remove (reading, spelling) pairs customarily kept in kana (kana_keep.tsv)."""
    if not keep_path:
        return
    for line in open(keep_path, encoding="utf-8"):
        r, _, s = line.rstrip("\n").partition("\t")
        if r in norm.readmap:
            norm.readmap[r].discard(s)
            if not norm.readmap[r]:
                del norm.readmap[r]


def make(spec: str, window: int, margin: float, keep: str = ""):
    from sherpa_embed_asr.seibunka import ConstrainedNormalizer

    kind, _, path = spec.partition(":")
    if kind == "lfm":
        n = ConstrainedNormalizer(str(LFM), window=window, threads=4, mode="scored", margin=margin,
                                  max_spans=6, dict_path=str(DICT))
        _drop_keep(n, keep)
        return n

    class Tiny(ConstrainedNormalizer):
        def __init__(self) -> None:
            super().__init__(None, window=window, mode="scored", margin=margin, max_spans=6, dict_path=str(DICT))
            self.llm = True  # feed() runs the scored path
            self._build_readmap()
            if kind == "ngram":
                from train_char_ngram import CharNgram

                self.lm = CharNgram(path)
                self.score = lambda t: self.lm.logprob_text(t)
            else:  # dict: always the dominant spelling
                self.score = None
            _drop_keep(self, keep)

        def _loglik(self, text: str) -> float:
            if self.score is None:
                # count kanji: more kanji = "better" (always convert)
                return sum(10.0 for ch in text if "一" <= ch <= "龯")
            return self.score(text)

    return Tiny()


def main() -> int:
    from eval_seibunka_window import yure
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scorers", default="lfm,dict")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--word-bounds", action="store_true", help="dictionary word-boundary rules")
    ap.add_argument("--single-margin", type=float, default=None, help="margin for a one-kanji spelling")
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--keep", default="", help="kana_keep.tsv: pairs not converted (kana customary)")
    ap.add_argument("--tag", default="", help="suffix of the report key")
    ap.add_argument("--out", type=Path, default=REPO / ".cache/seibunka/eval_tiny.json")
    a = ap.parse_args()
    corpora = {}
    for tag, path in (("jvnv", ".cache/ctxcorr/engine_jvnv.json"), ("reazon", ".cache/ctxcorr/engine_reazon_gate.json")):
        rows = json.loads((REPO / path).read_text(encoding="utf-8"))["rows"]
        corpora[tag] = rows[: a.count] if a.count else rows

    def cer(rows, hyps) -> float:
        e = n = 0
        for r, h in zip(rows, hyps):
            o = character_error_ops(normalize_for_cer(r["ref"]), normalize_for_cer(h))
            e += o.sub + o.ins + o.delete
            n += len(normalize_for_cer(r["ref"]))
        return round(e / max(1, n), 4)

    report = json.loads(a.out.read_text(encoding="utf-8")) if a.out.is_file() else {}
    for spec in a.scorers.split(","):
        norm = make(spec, a.window, a.margin, a.keep)
        norm.single_margin = a.single_margin
        norm.word_bounds = a.word_bounds
        for tag, rows in corpora.items():
            norm.context.clear()
            norm.stats = type(norm.stats)()
            norm.suggestions.clear()
            t0 = time.perf_counter()
            outs, good, bad = [], 0, []
            for r in rows:
                n0 = len(norm.applied_edits)
                o = norm.feed(r["after"])
                outs.append(o)
                # an applied spelling the reference does not use is counted as wrong
                for src, dst, _g in norm.applied_edits[n0:]:
                    if dst in r["ref"]:
                        good += 1
                    else:
                        bad.append(f"{src}→{dst}")
            wall = time.perf_counter() - t0
            st = norm.stats
            res = {"cer": cer(rows, outs), "yure": yure(outs), "applied": st.applied,
                   "edits_ref": good, "edits_not_ref": len(bad), "not_ref": bad[:40],
                   "suggested": len(norm.suggestions), "rejected": dict(st.rejected),
                   "ms_per_sentence": round(1000 * wall / len(rows), 1), "outs": outs,
                   "suggestions": [list(x) for x in norm.suggestions[:20]]}
            report.setdefault(tag, {})[spec + a.tag] = res
            print(tag, spec + a.tag, json.dumps({k: v for k, v in res.items() if k not in ("outs", "suggestions", "rejected")},
                                        ensure_ascii=False), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
