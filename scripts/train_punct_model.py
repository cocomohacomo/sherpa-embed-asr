#!/usr/bin/env python3
"""Train configs/punct_ja_cv.tsv from Common Voice ja sentences (CC0).

Fetches the CV ja text via the HF datasets-server rows API (text only),
excludes rows listed in an evaluation manifest, and writes the TSV count
table read by python (punct_model.PunctModel) and the native C ABI.

    python scripts/train_punct_model.py --exclude benchmark_out/eval_ja/cv/manifest.jsonl \\
        --out configs/punct_ja_cv.tsv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"


def fetch(dataset: str, total: int) -> list[dict]:
    q = {"dataset": dataset, "config": "default", "split": "test"}
    out: list[dict] = []
    for off in range(0, total, 100):
        for i in range(6):
            try:
                url = f"{API}?{urllib.parse.urlencode({**q, 'offset': off, 'length': 100})}"
                data = json.loads(urllib.request.urlopen(url, timeout=60).read())
                break
            except Exception:  # noqa: BLE001 — rate limits: back off
                time.sleep(10 * (i + 1))
        else:
            raise SystemExit(f"failed at offset {off}")
        out += [{"row_idx": r["row_idx"], "text": r["row"]["transcription"].rstrip(".")} for r in data["rows"]]
        time.sleep(0.5)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="japanese-asr/ja_asr.common_voice_8_0")
    ap.add_argument("--total", type=int, default=4483)
    ap.add_argument("--exclude", type=Path, default=None, help="eval manifest.jsonl (offset field)")
    ap.add_argument("--prune", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("configs/punct_ja_cv.tsv"))
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from sherpa_embed_asr.punct_model import PunctModel

    rows = fetch(args.dataset, args.total)
    skip = set()
    if args.exclude and args.exclude.is_file():
        skip = {json.loads(x)["offset"] for x in args.exclude.read_text(encoding="utf-8").splitlines() if x}
    texts = [r["text"] for r in rows if r["row_idx"] not in skip]
    PunctModel.train(texts, prune=args.prune).save(args.out)
    print(f"{len(texts)} sentences → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
