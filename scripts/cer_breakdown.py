#!/usr/bin/env python3
"""Where does the CER come from? (docs/CER_TARGET.md)

Takes the per-utterance rows of eval_engine_correction.py (ref / before /
after) and the offline decode cache (.cache/ctxcorr/<tag>_asr.json), and
reports the CER after removing, step by step, what is not a recognition
error of the words the reference covers:

1. raw
2. edge: insertions before the first / after the last aligned reference
   character (ReazonSpeech clips hold speech the subtitle does not cover)
3. numerals: kanji numerals -> digits on both sides (style, not content)
4. interjections: hypothesis interjections (え / あ / うお / ...) the
   reference does not have (JVNV texts omit them)

    python scripts/cer_breakdown.py --tag reazon --engine .cache/ctxcorr/engine_reazon_gate.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

DIG = {c: i for i, c in enumerate("〇一二三四五六七八九")}
UNIT = {"十": 10, "百": 100, "千": 1000}
BIG = {"万": 10_000, "億": 100_000_000}
NUM_RE = re.compile(r"[〇一二三四五六七八九十百千万億]+")
# interjections at a phrase start (JVNV / broadcast fillers); longest first
INTERJ = sorted("えっ ええ えー え あっ ああ あー あ うお うわ うぇ うん おお おぉ おっ お ほぉ ほう ほー わあ わお ワオ "
                "わぁ げっ げ ぎえ ギエ ちっ チッ ふふ フフ フフッ ふっ フッ へへ やっ ね いや さあ まあ".split(), key=len, reverse=True)


def kanji_to_int(s: str) -> int | None:
    total, section, digit = 0, 0, None
    for c in s:
        if c in DIG:
            digit = (digit or 0) * 10 + DIG[c] if digit is not None else DIG[c]
        elif c in UNIT:
            section += (digit if digit is not None else 1) * UNIT[c]
            digit = None
        elif c in BIG:
            section += digit or 0
            total += (section or 1) * BIG[c]
            section, digit = 0, None
    return total + section + (digit or 0)


def canon_numerals(t: str) -> str:
    def rep(m: re.Match) -> str:
        s = m.group(0)
        if s in ("一", "万") or len(s) == 1 and s in "十百千万億":
            return s  # 一人 / 一緒 / 万一 are words as often as numbers
        v = kanji_to_int(s)
        return str(v) if v is not None else s
    return NUM_RE.sub(rep, t)


def align(ref: str, hyp: str) -> list[tuple[str, int, int]]:
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("M" if ref[i - 1] == hyp[j - 1] else "S", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif j and d[i, j] == d[i, j - 1] + 1:
            ops.append(("I", i, j - 1))
            j -= 1
        else:
            ops.append(("D", i - 1, j))
            i -= 1
    return ops[::-1]


def errors(ref: str, hyp: str, trim_edges: bool) -> int:
    ops = align(ref, hyp)
    if trim_edges:
        while ops and ops[0][0] == "I":
            ops.pop(0)
        while ops and ops[-1][0] == "I":
            ops.pop()
    return sum(o[0] != "M" for o in ops)


def drop_interjections(hyp: str, ref: str) -> str:
    out, i = "", 0
    while i < len(hyp):
        at_start = i == 0 or not out
        hit = next((w for w in INTERJ if hyp.startswith(w, i)), None) if at_start or True else None
        if hit and hit not in ref:
            # only as a phrase head: start of text or right after a removed / kept head
            if at_start:
                i += len(hit)
                continue
        out += hyp[i]
        i += 1
    return out


def main() -> int:
    from sherpa_embed_asr.cer import normalize_for_cer as norm

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--engine", type=Path, required=True)
    a = ap.parse_args()
    rows = json.loads(a.engine.read_text(encoding="utf-8"))["rows"]
    off = {r["id"]: r for r in json.loads((REPO / ".cache/ctxcorr" / f"{a.tag}_asr.json").read_text(encoding="utf-8"))}
    report = {}
    for name, get in (("engine", lambda r: r["before"]), ("engine+corr", lambda r: r["after"]),
                      ("offline", lambda r: off[r["id"]]["hyp"] if r["id"] in off else None)):
        steps = {"raw": [0, 0], "edge": [0, 0], "edge+num": [0, 0], "edge+num+interj": [0, 0]}
        for r in rows:
            h = get(r)
            if h is None:
                continue
            ref, hyp = norm(r["ref"]), norm(h)
            n = max(1, len(ref))
            steps["raw"][0] += errors(ref, hyp, False)
            steps["edge"][0] += errors(ref, hyp, True)
            rn, hn = canon_numerals(ref), canon_numerals(hyp)
            steps["edge+num"][0] += errors(rn, hn, True)
            steps["edge+num+interj"][0] += errors(rn, drop_interjections(hn, rn), True)
            for s in steps.values():
                s[1] += n
        report[name] = {k: round(e / max(1, c), 4) for k, (e, c) in steps.items()}
    print(json.dumps({"tag": a.tag, **report}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
