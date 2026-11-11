#!/usr/bin/env python3
"""Sentence text for the tiny 正文化 language model (docs/SEIBUNKA_TINY.md).

One sentence per line, reduced to what the ASR emits (kana / kanji / alnum and
、。？), written as the 正文 should look. Sources (CC BY-SA 4.0, the model
inherits it): Japanese Wikipedia (one parquet shard of wikimedia/wikipedia
20231101.ja), RealPersonaChat and JMultiWOZ (parquet copies; see
scripts/build_punct_corpus.py). Sentences of the 正文化 evaluation corpora
(.cache/ctxcorr rows) are excluded.

    python scripts/build_seibunka_lm_text.py --out .cache/seibunka/lm_text.txt --wiki-chars 40000000
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from build_punct_corpus import _download, _hf_dialogues, clean  # noqa: E402

WIKI_URL = "wikimedia/wikipedia/resolve/main/20231101.ja/train-00014-of-00015.parquet"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=REPO / ".cache/punct_src")
    ap.add_argument("--wiki-chars", type=int, default=40_000_000)
    ap.add_argument("--reazon", type=int, default=0, help="ReazonSpeech subtitle lines (license: see build_punct_corpus)")
    a = ap.parse_args()
    import subprocess

    import pyarrow.parquet as pq

    a.work.mkdir(parents=True, exist_ok=True)
    held = set()
    for f in (".cache/ctxcorr/engine_jvnv.json", ".cache/ctxcorr/engine_reazon_gate.json"):
        p = REPO / f
        if p.is_file():
            for r in json.loads(p.read_text(encoding="utf-8"))["rows"]:
                held.add(re.sub(r"[、。！？\s]", "", r["ref"]))
    n_held = 0

    def sentences(t: str):
        for s in re.findall(r"[^。！？!?\n]+[。！？!?]?", t):
            c = clean(s.strip())
            if len(c) >= 4:
                yield c

    out = []
    for _src, _sp, utts in _hf_dialogues(a.work):
        for u in utts:
            for c in sentences(u):
                if re.sub(r"[、。！？]", "", c) in held:
                    n_held += 1
                    continue
                out.append(c)
    n_dialog = sum(len(x) for x in out)
    wiki = a.work / "wiki14.parquet"
    if not wiki.is_file():
        subprocess.run(["curl", "-fsSL", "-o", str(wiki), f"https://huggingface.co/datasets/{WIKI_URL}"], check=True)
    n = 0
    for batch in pq.ParquetFile(wiki).iter_batches(columns=["text"], batch_size=500):
        for text in batch.column(0).to_pylist():
            for para in text.split("\n"):
                if len(para) < 20 or para.startswith(("==", "*", "|", "{")):
                    continue
                for c in sentences(re.sub(r"（[^）]*）|\([^)]*\)|「|」", "", para)):
                    if re.sub(r"[、。！？]", "", c) in held:
                        n_held += 1
                        continue
                    out.append(c)
                    n += len(c)
        if n >= a.wiki_chars:
            break
    if a.reazon:
        k = 0
        for line in open(_download("reazon_tx0.tsv", a.work / "reazon_tx0.tsv"), encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2 or any(ch in parts[1] for ch in "［【（(「『"):
                continue
            for c in sentences(parts[1]):
                if re.sub(r"[、。！？]", "", c) not in held:
                    out.append(c)
                    k += 1
            if k >= a.reazon:
                break
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(out):,} sentences, dialogue {n_dialog:,} chars, wiki {n:,} chars, held-out skipped {n_held}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
