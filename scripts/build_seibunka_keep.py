#!/usr/bin/env python3
"""Spellings the 正文化 stage keeps in kana (configs/seibunka_keep.tsv, docs/SEIBUNKA_TINY.md).

A character model trained mostly on Wikipedia prefers kanji (ください → 下さい,
すごい → 凄い, ただ → 唯). Conversation writes these in kana. For every
(reading, spelling) pair of the kana-kanji table whose reading occurs at least
3 times in the dialogue text (RealPersonaChat + JMultiWOZ, CC BY-SA 4.0), the
pair is listed when the reading (as a string) occurs at least as often as
the spelling. Substring counts favour the kana side, so the list errs towards
keeping kana (meaning first).

    python scripts/build_seibunka_keep.py --table models/seibunka/kana_kanji.tsv --out configs/seibunka_keep.tsv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from build_punct_corpus import _hf_dialogues, clean  # noqa: E402
from train_char_ngram import BOS, _hashes, _ids  # noqa: E402

MAX_LEN = 10


def _h(s: str) -> int:
    x = 0
    for k, ch in enumerate(s, 1):
        x = ((x * 0x9E3779B97F4A7C15 + ord(ch) + k) * 0xC2B2AE3D27D4EB4F) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 29
    return x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", type=Path, default=REPO / "models/seibunka/kana_kanji.tsv")
    ap.add_argument("--work", type=Path, default=REPO / ".cache/punct_src")
    ap.add_argument("--out", type=Path, default=REPO / "configs/seibunka_keep.tsv")
    ap.add_argument("--min-reading", type=int, default=3)
    ap.add_argument("--ratio", type=float, default=1.0,
                    help="keep when count(reading) >= ratio * count(spelling); below 1 keeps more kana "
                    "(text that writes kanji more often than chat does)")
    ap.add_argument("--text", type=Path, default=None,
                    help="dialogue sentences, one per line, instead of the CC BY-SA corpora "
                    "(scripts/build_permissive_corpus.py dialog_text.txt)")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    sents = []
    if a.text is not None:
        sents = [t for t in a.text.read_text(encoding="utf-8").split("\n") if len(t) >= 4]
    for _src, _sp, utts in ([] if a.text is not None else _hf_dialogues(a.work)):
        for u in utts:
            for s in re.findall(r"[^。！？!?\n]+[。！？!?]?", u):
                c = clean(s.strip())
                if len(c) >= 4:
                    sents.append(c)
    ids = _ids(BOS.join(sents))
    hs = _hashes(ids, MAX_LEN)
    tables = {k: np.unique(hs[k], return_counts=True) for k in range(1, MAX_LEN + 1)}

    def count(s: str) -> int:
        if not s or len(s) > MAX_LEN:
            return 0
        u, c = tables[len(s)]
        k = np.uint64(_h(s))
        i = int(np.searchsorted(u, k))
        return int(c[i]) if i < len(u) and u[i] == k else 0

    keep = []
    for line in open(a.table, encoding="utf-8"):
        reading, _, rest = line.rstrip("\n").partition("\t")
        cr = count(reading)
        if cr < a.min_reading:
            continue
        for item in rest.split(","):
            if ":" in item:
                spelling = item.rsplit(":", 1)[0]
                if cr >= a.ratio * count(spelling):
                    keep.append(f"{reading}\t{spelling}\n")
    a.out.write_text("".join(keep), encoding="utf-8")
    print(f"{len(keep):,} pairs kept in kana -> {a.out} ({len(sents):,} dialogue sentences)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
