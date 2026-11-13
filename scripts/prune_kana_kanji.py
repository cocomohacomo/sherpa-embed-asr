#!/usr/bin/env python3
"""Shrink the kana-kanji table to what the engine reads (docs/DOWNSIZING.md §6).

``KanaKanjiDict::Load`` / ``ParseLine`` (src/seibunka.cpp) keep, per reading,
only spellings that start with kanji, end in hiragana okurigana that ends the
reading, and cost at most 2500 more than the line's first (commonest)
spelling; a reading with none of them is kept only as a common word (3+ kana,
first cost <= 6000). This writes the same lines without the spellings the
engine drops (the first one always stays: its cost is the reference) and
without lines it drops entirely: 10.5 MB → 7.1 MB, identical engine tables.

The full table stays the source for the training / evaluation scripts
(they read the ranks the engine ignores); only the package gets the pruned one.
``kana_kanji_check full pruned keep`` (built with the unit tests) verifies that
the engine loads both identically — pack_distro runs it.

    python scripts/prune_kana_kanji.py models/seibunka/kana_kanji.tsv dist/.../kana_kanji.tsv
"""

from __future__ import annotations

import sys
from pathlib import Path


def _kanji(c: str) -> bool:
    o = ord(c)
    return 0x4E00 <= o <= 0x9FEF or c in "々〆ヶ"


def _hira(c: str) -> bool:
    return 0x3041 <= ord(c) <= 0x3093


def _usable(reading: str, surface: str) -> bool:
    """ParseLine's shape test (kanji, then okurigana that ends the reading)."""
    k = 0
    while k < len(surface) and _kanji(surface[k]):
        k += 1
    tail = surface[k:]
    return k > 0 and all(_hira(c) for c in tail) and len(tail) < len(reading) and reading.endswith(tail)


def prune_line(line: str) -> str | None:
    key, tab, rest = line.rstrip("\n").partition("\t")
    if not tab:
        return None
    items = []
    for item in rest.split(","):
        surface, colon, cost = item.rpartition(":")
        if colon:
            items.append((surface, cost))
    if not items:
        return None
    best = int(items[0][1])
    keep = [items[0]] + [(s, c) for s, c in items[1:] if int(c) <= best + 2500 and _usable(key, s)]
    word = len(key) >= 3 and best <= 6000
    if len(keep) == 1 and not word and not _usable(key, items[0][0]):
        return None
    return key + "\t" + ",".join(f"{s}:{c}" for s, c in keep)


def prune(src: Path, dst: Path) -> tuple[int, int]:
    lines_in = 0
    out = []
    with src.open(encoding="utf-8") as fh:
        for line in fh:
            lines_in += 1
            p = prune_line(line)
            if p is not None:
                out.append(p)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(x + "\n" for x in out), encoding="utf-8")
    return lines_in, len(out)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    n_in, n_out = prune(src, dst)
    print(f"{n_in} → {n_out} readings, {src.stat().st_size / 1e6:.1f} → {dst.stat().st_size / 1e6:.1f} MB → {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
