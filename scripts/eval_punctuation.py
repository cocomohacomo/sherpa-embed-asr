#!/usr/bin/env python3
"""Evaluate JA punctuation restoration on ASR output (Phase 14).

Input: JSON list of {ds, ref, hyp, tokens, ts} (ASR hypotheses with sherpa
token start times; see docs/PHASE14). Hyp and reference are aligned on
punctuation-free characters (edit distance); at every aligned boundary the
predicted mark is compared with the reference mark.

Reports per dataset: 「、」 P/R/F1, inner 「。」 P/R/F1, final-mark accuracy.

    python scripts/eval_punctuation.py --asr asr_ja.json --model configs/punct_ja_cv.tsv
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def align(a: str, b: str) -> dict[int, int]:
    """Map index in a → index in b for match/substitution steps."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ai != b[j - 1]))
    out: dict[int, int] = {}
    i, j = n, m
    while i > 0 and j > 0:
        if d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return out


def score(rows, predict) -> dict[str, dict[str, float]]:  # noqa: ANN001
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from sherpa_embed_asr.punct_model import _boundaries

    stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in rows:
        pred = predict(r)
        hp, hl = _boundaries(pred)
        rp, rl = _boundaries(r["ref"])
        amap = align(hp, rp)
        s = stats[r["ds"]]
        for i in range(len(hp) - 1):
            j = amap.get(i)
            if j is None or j >= len(rp) - 1:
                continue
            for lab, name in ((1, "comma"), (2, "period")):
                p, g = hl[i] == lab, rl[j] == lab
                s[name + "_tp"] += p and g
                s[name + "_fp"] += p and not g
                s[name + "_fn"] += g and not p
        s["final_ok"] += (pred.rstrip()[-1:] == r["ref"].rstrip()[-1:])
        s["n"] += 1
    out = {}
    for ds, s in stats.items():
        res = {}
        for name in ("comma", "period"):
            tp, fp, fn = s[name + "_tp"], s[name + "_fp"], s[name + "_fn"]
            p = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            res[name + "_P"], res[name + "_R"] = p, rc
            res[name + "_F1"] = 2 * p * rc / (p + rc) if p + rc else 0.0
        res["final_acc"] = s["final_ok"] / s["n"]
        out[ds] = res
    return out


def main(argv=None) -> int:  # noqa: ANN001
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asr", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from sherpa_embed_asr.punct_model import PunctModel, char_start_times
    from sherpa_embed_asr.textpost import punctuate_rule

    rows = json.loads(args.asr.read_text(encoding="utf-8"))
    systems = {"rule(end only)": lambda r: punctuate_rule(r["hyp"])}
    if args.model:
        m = PunctModel.load(args.model)
        systems["lexical"] = lambda r: m.punctuate(r["hyp"])
        systems["lexical+pause"] = lambda r: m.punctuate(r["hyp"], char_start_times(r["tokens"], r["ts"]))
    for name, fn in systems.items():
        for ds, res in sorted(score(rows, fn).items()):
            print(f"{name:16s} {ds:7s} 、P/R/F1 {res['comma_P']:.2f}/{res['comma_R']:.2f}/{res['comma_F1']:.2f}  "
                  f"。P/R/F1 {res['period_P']:.2f}/{res['period_R']:.2f}/{res['period_F1']:.2f}  final {res['final_acc']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
