#!/usr/bin/env python3
"""Fetch punctuated JA eval utterances via the HF datasets-server rows API.

Dev-only (needs network + ffmpeg). Writes 16 kHz mono WAVs and a
``manifest.jsonl`` ({"wav", "text"}) under ``--out``. Respect each
dataset's license; nothing here is redistributed with the library.

    python scripts/fetch_eval_ds_server.py --dataset japanese-asr/ja_asr.jsut_basic5000 \\
        --n 300 --out benchmark_out/eval_ja/jsut
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"


def _get(url: str, retries: int = 8) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if i == retries - 1:
                raise
            # 429: the rows API is rate limited — back off hard.
            time.sleep(min(120, (15 if exc.code == 429 else 2) * 2**i))
        except Exception:  # noqa: BLE001
            if i == retries - 1:
                raise
            time.sleep(2**i)
    raise RuntimeError("unreachable")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--total", type=int, default=0, help="rows in split (0=probe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    q = {"dataset": args.dataset, "config": "default", "split": args.split}
    total = args.total
    if not total:
        meta = json.loads(_get(f"{API}?{urllib.parse.urlencode({**q, 'offset': 0, 'length': 1})}"))
        total = int(meta["num_rows_total"])
    rng = random.Random(args.seed)
    # Contiguous 100-row blocks at random offsets: 1 API call per block.
    block = 100
    starts = sorted(rng.sample(range(0, max(1, total - block)), max(1, -(-args.n // block))))
    man = args.out / "manifest.jsonl"
    rows = [json.loads(x) for x in man.read_text(encoding="utf-8").splitlines()] if man.exists() else []
    have = {r["offset"] for r in rows}
    for b0 in starts:
        if len(rows) >= args.n:
            break
        data = json.loads(_get(f"{API}?{urllib.parse.urlencode({**q, 'offset': b0, 'length': block})}"))
        for item in data["rows"]:
            if len(rows) >= args.n:
                break
            off = int(item["row_idx"])
            if off in have:
                continue
            row = item["row"]
            raw = args.out / f"{off:06d}.src"
            raw.write_bytes(_get(row["audio"][0]["src"]))
            wav = args.out / f"{off:06d}.wav"
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(wav)],
                check=True,
            )
            raw.unlink()
            rec = {"wav": wav.name, "text": str(row["transcription"]).rstrip("."), "offset": off}
            rows.append(rec)
            have.add(off)
            with open(man, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            time.sleep(0.3)
    print(f"{len(rows)} utterances → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
