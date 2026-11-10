#!/usr/bin/env python3
"""Build the reading -> spelling table of the 正文化 stage (docs/SEIBUNKA.md §6).

Source: the open-source Mozc dictionary (src/data/dictionary_oss:
dictionary00-09.txt, id.def, README.txt — IPAdic / ICOT terms and the public
domain Okinawa dictionary; the license text is copied next to the output as
NOTICE). Lines are ``reading \\t left_id \\t right_id \\t cost \\t surface``.

Kept: spellings with at least one kanji, up to 6 characters, of nouns
(common, suru-verb, adjectival, adverbial), verbs, adjectives and adverbs —
no proper nouns (names, places, organizations), no symbols. Per reading
(hiragana, 2-10 characters) the 4 lowest-cost (most common) spellings with
their cost. Output: ``reading \\t surface:cost,surface:cost...`` sorted.

    python scripts/build_kana_kanji_dict.py --mozc <dictionary_oss dir> --out models/seibunka/kana_kanji.tsv
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

KANJI = re.compile(r"[一-龯々〆ヶ]")
HIRA = re.compile(r"^[ぁ-ゖー]+$")
KEEP_POS = ("名詞,一般", "名詞,サ変接続", "名詞,形容動詞語幹", "名詞,副詞可能", "名詞,ナイ形容詞語幹",
            "動詞,自立", "形容詞,自立", "副詞,")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mozc", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-reading", type=int, default=4)
    a = ap.parse_args()
    pos = {}
    for line in (a.mozc / "id.def").read_text(encoding="utf-8").splitlines():
        i, _, p = line.partition(" ")
        pos[int(i)] = p
    keep_ids = {i for i, p in pos.items() if p.startswith(KEEP_POS) and "固有名詞" not in p}
    best: dict[str, dict[str, int]] = {}
    for f in sorted(a.mozc.glob("dictionary0*.txt")):
        for line in f.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) != 5:
                continue
            reading, lid, _rid, cost, surface = parts
            if int(lid) not in keep_ids or not HIRA.match(reading) or not (2 <= len(reading) <= 10):
                continue
            if not KANJI.search(surface) or len(surface) > 6 or surface == reading:
                continue
            d = best.setdefault(reading, {})
            c = int(cost)
            if surface not in d or c < d[surface]:
                d[surface] = c
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with a.out.open("w", encoding="utf-8") as fh:
        for reading in sorted(best):
            items = sorted(best[reading].items(), key=lambda kv: kv[1])[: a.per_reading]
            fh.write(reading + "\t" + ",".join(f"{s}:{c}" for s, c in items) + "\n")
            n += 1
    notice = a.out.with_name("NOTICE")
    shutil.copy(a.mozc / "README.txt", notice)
    with notice.open("a", encoding="utf-8") as fh:
        fh.write("\n\nThis table (kana_kanji.tsv) is derived from the open-source Mozc dictionary\n"
                 "(https://github.com/google/mozc, src/data/dictionary_oss) under the terms above.\n")
    print(f"{n} readings -> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
