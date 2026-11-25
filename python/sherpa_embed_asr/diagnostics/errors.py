"""CER errors by kind (``eval errors``), from ``corpus run --dump`` output.

Reference and finals of each session are aligned character by character;
each run of errors is one region, counted in edit operations:

* ``deletion_only`` / ``insertion_only``: one side empty;
* ``same_reading``: the kana readings agree (homophone / conversion error);
* ``near_reading``: readings 1–2 kana apart;
* ``different_reading``: misheard.

What a text-only post-editor (LLM, dictionary) could fix is mostly the
``same_reading`` / ``near_reading`` share (docs/LLM_INTERFACE.md). Readings come
from the product's kana-kanji table (``kana_reading``, Mozc OSS dictionary): good
for common words, approximate for names, so the split is an estimate.

Usage::

  python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_test --dump out/dump
  python -m sherpa_embed_asr.eval errors --dump out/dump/run_snrnone
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from ..cer import normalize_for_cer
from ..eval_common import write_json

KINDS = ("deletion_only", "insertion_only", "same_reading", "near_reading", "different_reading")
_DIGITS = str.maketrans("0123456789", "〇一二三四五六七八九")


def reading_function(root: Optional[Path] = None) -> Callable[[str], str]:
    from ..kana_reading import default_reading_provider

    reader = default_reading_provider(root)
    if reader is None:
        raise FileNotFoundError("models/seibunka/kana_kanji.tsv (scripts/fetch_models.sh)")

    def reading(text: str) -> str:
        return reader(unicodedata.normalize("NFKC", text).translate(_DIGITS))

    return reading


def align(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """Levenshtein alignment → [(op, ref char, hyp char)], op in = S D I."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def regions(ops: list[tuple[str, str, str]]) -> list[tuple[str, str, int]]:
    """Maximal runs of errors → [(ref text, hyp text, edit operations)]."""
    out, cur = [], None
    for op, a, b in ops:
        if op == "=":
            if cur:
                out.append(tuple(cur))
                cur = None
            continue
        cur = cur or ["", "", 0]
        cur[0] += a
        cur[1] += b
        cur[2] += 1
    if cur:
        out.append(tuple(cur))
    return out


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def kind_of(ref: str, hyp: str, reading: Callable[[str], str]) -> str:
    if not hyp:
        return "deletion_only"
    if not ref:
        return "insertion_only"
    dist = _distance(reading(ref), reading(hyp))
    return "same_reading" if dist == 0 else "near_reading" if dist <= 2 else "different_reading"


def classify_dump(folder: Path, reading: Callable[[str], str], keep: int = 6) -> dict:
    counts: Counter = Counter()
    examples: dict[str, list] = {k: [] for k in KINDS}
    ref_chars = 0
    files = sorted(Path(folder).glob("*.json"))
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        ref = normalize_for_cer("".join(t for _, _, t in d["spans"]))
        hyp = normalize_for_cer("".join(x["text"] or "" for x in d["finals"]))
        ref_chars += len(ref)
        for r, h, cost in regions(align(ref, hyp)):
            k = kind_of(r, h, reading)
            counts[k] += cost
            if len(examples[k]) < keep:
                examples[k].append([r, h])
    total = sum(counts.values())
    return {
        "sessions": len(files),
        "ref_chars": ref_chars,
        "error_ops": total,
        "cer": round(total / max(1, ref_chars), 4),
        "kinds": {k: {"ops": counts[k], "share": round(counts[k] / max(1, total), 3)} for k in KINDS},
        "examples": examples,
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True, help="one folder of session JSON from corpus run --dump")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    if not any(Path(args.dump).glob("*.json")):
        ap.error(f"no session JSON under {args.dump} (corpus run --dump writes <dump>/<label>_snr<snr>/)")
    try:
        reading = reading_function()
    except FileNotFoundError as exc:
        print(f"errors needs the kana-kanji table: {exc}", file=sys.stderr)
        return 2
    out = classify_dump(args.dump, reading)
    print(json.dumps(out, ensure_ascii=False))
    write_json(args.json_out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
