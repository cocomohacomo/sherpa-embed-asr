#!/usr/bin/env python3
"""Text for punctuation / 正文化 models without CC BY-SA sources (docs/PERMISSIVE_TEXT_MODELS.md).

Sources (none share-alike):

* Diet minutes (国会会議録, ``Soma8622/kokkai_speech``, collected from the NDL
  API): public political speech, free to use under Japanese Copyright Act
  Art. 40(1). Spoken Japanese, formal register, rich 、。
* Synthetic Japanese dialogue: ``Aratako/Synthetic-Japanese-Roleplay-SFW-DeepSeek-V3-0324-20k``
  (MIT; DeepSeek-V3, MIT), ``Aratako/Synthetic-JP-Conversations-Magpie-Nemotron-4-10k``
  (Apache-2.0; Nemotron-4 Open Model License, outputs not restricted),
  ``Aratako/Magpie-Tanuki-8B-97k`` (Apache-2.0; Tanuki-8B, Apache-2.0).
* Common Voice ja sentences (CC0): the ``cv`` rows of the existing punctuation corpus.

Text goes through the same reduction as scripts/build_punct_corpus.py. Sentences of the
evaluation sets (punct dev / test, 正文化 rows) are excluded. Writes into ``--out``:

* ``punct_data/train.tsv`` / ``train_join.tsv`` (``src<TAB>text``) for
  build/punct_loglinear_tool and scripts/train_punct_nn.py; ``dev*`` / ``test*``
  are copied from ``--eval-data`` so the evaluation stays the same;
* ``lm_text.txt``: one sentence per line (scripts/train_char_ngram.py,
  scripts/train_seibunka_ranker.py ``--text``);
* ``dialog_text.txt``: the dialogue sentences only (scripts/build_seibunka_keep.py ``--text``).

    python scripts/build_permissive_corpus.py --src .cache/permissive_src --out .cache/permissive
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from build_punct_corpus import clean, split_of  # noqa: E402

FILES = {
    "kokkai": "kokkai_all.parquet",  # Soma8622/kokkai_speech all_speeches.parquet
    "rp": "rp_deepseek.parquet",  # Aratako/Synthetic-Japanese-Roleplay-SFW-DeepSeek-V3-0324-20k
    "nem": "nemotron_conv.jsonl",  # Aratako/Synthetic-JP-Conversations-Magpie-Nemotron-4-10k
    "tanuki": "tanuki0.parquet",  # Aratako/Magpie-Tanuki-8B-97k, first shard
}
STRIP = re.compile(r"（[^）]*）|\([^)]*\)|「|」|『|』|【[^】]*】|\*[^*]*\*")


def sentences(t: str):
    t = re.sub(r"[!！]*[?？][!！?？]*", "？", STRIP.sub("", t))  # 〜か！？ is a question
    t = re.sub(r"[…‥]+|・{2,}", "、", t)  # trailing-off pauses
    for s in re.findall(r"[^。！？!?\n]+[。！？!?]?", t):
        c = clean(s.strip())
        if 4 <= len(c) <= 120:
            yield c


def kokkai(path: Path, max_chars: int):
    import pyarrow.parquet as pq

    n = 0
    f = pq.ParquetFile(path)
    rng = random.Random(40)
    for batch in f.iter_batches(columns=["speechID", "speechOrder", "speakerYomi", "speech"], batch_size=20000):
        d = batch.to_pydict()
        for sid, order, yomi, sp in zip(d["speechID"], d["speechOrder"], d["speakerYomi"], d["speech"]):
            if not sp or not order or not yomi or rng.random() > 0.25:
                continue
            sp = re.sub(r"^○[^　\s]*[　\s]+", "", sp)  # ○委員長（鈴木和美君）
            sp = re.sub(r"―+|─+", "\n", sp)
            utts = [u for u in re.split(r"\s*　\s*|\n", sp) if u]
            yield sid, [c for u in utts for c in sentences(u) if len(c) >= 6]
            n += len(sp)
        if n >= max_chars:
            return


def dialogues(src: Path):
    import pyarrow.parquet as pq

    for i, row in enumerate(pq.read_table(src / FILES["rp"], columns=["conversations"]).to_pylist()):
        yield "rp", f"rp{i}", [m["content"] for m in row["conversations"] if m["role"] != "system"]
    for line in open(src / FILES["nem"], encoding="utf-8"):
        d = json.loads(line)
        msgs = d["messages"] if isinstance(d["messages"], list) else ast.literal_eval(d["messages"])
        yield "nem", "nem" + str(d.get("id")), [m["content"] for m in msgs if m["role"] != "system"]
    for row in pq.read_table(src / FILES["tanuki"], columns=["id", "messages"]).to_pylist():
        msgs = [m["content"] for m in row["messages"] if m["role"] != "system"]
        # answers are long written explanations: keep the question and the first paragraph
        yield "tanuki", f"tanuki{row['id']}", [msgs[0], msgs[1].split("\n\n")[0]] if len(msgs) > 1 else msgs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, default=REPO / ".cache/permissive_src")
    ap.add_argument("--out", type=Path, default=REPO / ".cache/permissive")
    ap.add_argument("--eval-data", type=Path, default=REPO / ".cache/eval/punct_data")
    ap.add_argument("--kokkai-chars", type=int, default=60_000_000)
    a = ap.parse_args()
    pd = a.out / "punct_data"
    pd.mkdir(parents=True, exist_ok=True)

    held = set()
    for sp in ("dev", "test"):
        for line in open(a.eval_data / f"{sp}.tsv", encoding="utf-8"):
            held.add(re.sub(r"[、。！？]", "", line.rstrip("\n").split("\t", 1)[-1]))
    for f in (".cache/ctxcorr/engine_jvnv.json", ".cache/ctxcorr/engine_reazon_gate.json"):
        p = REPO / f
        if p.is_file():
            for r in json.loads(p.read_text(encoding="utf-8"))["rows"]:
                held.add(re.sub(r"[、。！？\s]", "", r["ref"]))

    train: dict[str, list[str]] = defaultdict(list)
    lm, dialog = [], []
    n_held = 0

    def take(src: str, key: str, sents: list[str], is_dialog: bool) -> None:
        nonlocal n_held
        if split_of(key) != "train":
            return
        for c in sents:
            if re.sub(r"[、。！？]", "", c) in held:
                n_held += 1
                continue
            train[src].append(c)
            lm.append(c)
            if is_dialog:
                dialog.append(c)

    for src, key, utts in dialogues(a.src):
        for u in utts:
            take(src, key, list(sentences(u)), True)
    for sid, sents in kokkai(a.src / FILES["kokkai"], a.kokkai_chars):
        take("kokkai", "kokkai" + sid, sents, False)
    for line in open(a.eval_data / "train.tsv", encoding="utf-8"):  # Common Voice (CC0) rows only
        src, _, t = line.rstrip("\n").partition("\t")
        if src == "cv" and t:
            train["cv"].append(t)
            lm.append(t)

    rep = {"cv": 10}
    jr = random.Random(5)

    def chunks(lines: list[str]) -> list[str]:  # 1-3 consecutive sentences, as build_punct_corpus.py
        res, i = [], 0
        while i < len(lines):
            grp = lines[i : i + jr.choices([1, 2, 3], [0.5, 0.3, 0.2])[0]]
            while len(grp) > 1 and not all(g[-1:] in "。！？" for g in grp[:-1]):
                grp = grp[:-1]
            res.append("".join(grp))
            i += len(grp)
        return res

    with open(pd / "train.tsv", "w", encoding="utf-8") as fh:
        for src, ts in train.items():
            fh.writelines(f"{src}\t{t}\n" for t in ts)
    joined = []
    for src, ts in train.items():
        for _ in range(rep.get(src, 1)):
            joined += [f"{src}\t{c}\n" for c in chunks(ts)]
    jr.shuffle(joined)
    (pd / "train_join.tsv").write_text("".join(joined), encoding="utf-8")
    for name in ("dev.tsv", "dev_join.tsv", "test.tsv", "test_join.tsv"):
        shutil.copyfile(a.eval_data / name, pd / name)
    (a.out / "lm_text.txt").write_text("".join(s + "\n" for s in lm), encoding="utf-8")
    (a.out / "dialog_text.txt").write_text("".join(s + "\n" for s in dialog), encoding="utf-8")
    print({k: len(v) for k, v in train.items()}, "joined", len(joined), "lm", len(lm),
          "dialog", len(dialog), "held out", n_held)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
