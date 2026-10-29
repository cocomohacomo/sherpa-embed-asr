"""CER evaluation hooks (Phase 2). Fetches online JA corpora; no vendored audio.

P0 sources (from plan):
  - japanese-asr/ja_asr.jsut_basic5000
  - japanese-asr/ja_asr.common_voice_8_0 (or equivalent CV-JA)

This module is a stub entrypoint for Phase 1 MVP packaging.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CORPORA = {
    "jsut_basic5000": {
        "hf": "japanese-asr/ja_asr.jsut_basic5000",
        "priority": "P0",
    },
    "common_voice_ja": {
        "hf": "japanese-asr/ja_asr.common_voice_8_0",
        "priority": "P0",
    },
    "tedxjp_10k": {
        "url": "https://github.com/laboroai/TEDxJP-10K",
        "priority": "P1",
    },
}


def normalize_ja(text: str) -> str:
    """Minimal JA normalization placeholder for CER (expand in Phase 2)."""
    return "".join(text.split())


def cer(ref: str, hyp: str) -> float:
    """Levenshtein CER; empty ref → 0 if hyp empty else 1."""
    r = normalize_ja(ref)
    h = normalize_ja(hyp)
    if not r:
        return 0.0 if not h else 1.0
    # classic DP
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i]
        for j, hc in enumerate(h, 1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (rc != hc)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1] / len(r)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-corpora",
        action="store_true",
        help="Print configured online corpora and exit",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".eval_cache"),
        help="Download cache (gitignored)",
    )
    args = parser.parse_args(argv)
    if args.list_corpora:
        print(json.dumps(CORPORA, indent=2, ensure_ascii=False))
        return 0
    print(
        "Phase 2: use scripts/fetch_eval_data.sh then run CER against "
        "SimulateStreamingAsr. Gate: CER < 0.1 on P0."
    )
    print(f"Cache dir would be: {args.cache_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
