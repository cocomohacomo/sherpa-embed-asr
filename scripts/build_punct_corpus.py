#!/usr/bin/env python3
"""Build the Phase 18 punctuation training corpus (meetings / conversation).

Sources (all redistributable; the trained model inherits CC BY-SA 4.0):

* RealPersonaChat, JMultiWOZ, Multi-Relational Multi-Party Chat Corpus
  (nu-dialogue, CC BY-SA 4.0; cloned from GitHub) — typed Japanese dialogue
* Japanese Wikipedia (wikimedia/wikipedia 20231101.ja via datasets-server,
  CC BY-SA) — formal written style
* Common Voice ja sentences (CC0; .cache/eval/cv_text_all.json, see
  scripts/fetch_eval_ds_server.py), evaluation rows excluded

Text is reduced to what the ASR can emit (kana / kanji / alnum + 、。！？),
split by dialogue / article (≈ 90/5/5), joined into 1–3 consecutive
sentences per line (ASR segments often hold several sentences) and the
formal sources are oversampled (Wikipedia ×3, CV ×10).

    python scripts/build_punct_corpus.py          # → .cache/eval/punct_data (work files: .cache/eval/punct_work)
    build/punct_loglinear_tool train .cache/eval/punct_data/train_join.tsv configs/punct_ja_conv.bin 3 10 18
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import subprocess
import time
import urllib.parse
import urllib.request
import zlib
from collections import defaultdict
from pathlib import Path

KEEP = re.compile(r"[ぁ-ゖァ-ヺー一-龯々〆ヶA-Za-z0-9０-９Ａ-Ｚａ-ｚ、。，．,.！？!?]")
REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DATA = REPO_ROOT / ".cache" / "eval"  # not /tmp: survives reboots, gitignored
REPOS = ("real-persona-chat", "jmultiwoz", "multi-relational-multi-party-chat-corpus")
WIKI = {"dataset": "wikimedia/wikipedia", "config": "20231101.ja", "split": "train"}
ROWS = "https://datasets-server.huggingface.co/rows"


def clean(t: str) -> str:
    t = re.sub(r"（[^）]*）|\([^)]*\)", "", t)
    t = "".join(ch for ch in t if KEEP.match(ch))
    t = re.sub(r"[!！]+", "！", t)
    t = re.sub(r"[?？]+", "？", t)
    t = re.sub(r"[、，,]+", "、", t)
    t = re.sub(r"[。．.]+", "。", t)
    t = re.sub(r"^[、。！？]+", "", t)
    return t if sum(1 for c in t if c not in "、。！？") >= 2 else ""


def split_of(key: str) -> str:
    h = zlib.crc32(key.encode()) % 20
    return "test" if h == 0 else "dev" if h == 1 else "train"


def _get(url: str) -> bytes:
    for i in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=EVAL_DATA / "punct_work")
    ap.add_argument("--out", type=Path, default=EVAL_DATA / "punct_data")
    ap.add_argument("--cv", type=Path, default=EVAL_DATA / "cv_text_all.json")
    ap.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "benchmark_out" / "eval_ja")
    ap.add_argument("--wiki-pages", type=int, default=40, help="x100 articles")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for r in REPOS:
        if not (args.work / r).is_dir():
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/nu-dialogue/{r}.git"], cwd=args.work, check=True)
    jmw = args.work / "jmw"
    if not jmw.is_dir():
        subprocess.run(["unzip", "-q", "-o", str(args.work / "jmultiwoz/dataset/JMultiWOZ_1.0.zip"), "-d", str(jmw)], check=True)

    out: dict[str, dict[str, list[str]]] = {s: defaultdict(list) for s in ("train", "dev", "test")}

    def add(src: str, sp: str, t: str) -> None:
        t = clean(t)
        if t:
            out[sp][src].append(t)

    for f in sorted(glob.glob(str(args.work / "real-persona-chat/real_persona_chat/dialogues/*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        sp = split_of("rpc" + str(d["dialogue_id"]))
        for u in d["utterances"]:
            add("rpc", sp, u["text"])
    dialogues = json.load(open(jmw / "JMultiWOZ_1.0/dialogues.json", encoding="utf-8"))
    splits = json.load(open(jmw / "JMultiWOZ_1.0/split_list.json", encoding="utf-8"))
    sp_of = {n: s for s, ns in splits.items() for n in ns}
    for k, d in dialogues.items():
        for t in d["turns"]:
            add("jmw", sp_of.get(k, "train"), t["utterance"])
    for f in sorted(glob.glob(str(args.work / "multi-relational-multi-party-chat-corpus/multi_relational_multi_party_chat_corpus/dialogues/*/*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        sp = split_of("mrmp" + d["dialogue_id"])
        for u in d["utterances"]:
            add("mrmp", sp, u["text"])
    evals: set[str] = set()
    cv_eval: set[int] = set()
    for ds in ("jsut", "cv", "reazon"):
        man = args.eval_dir / ds / "manifest.jsonl"
        if man.is_file():
            for line in open(man, encoding="utf-8"):
                m = json.loads(line)
                evals.add(re.sub(r"[、。！？]", "", m["text"]))
                if ds == "cv":
                    cv_eval.add(m["offset"])
    if args.cv.is_file():
        for r in json.load(open(args.cv, encoding="utf-8")):
            if r["row_idx"] not in cv_eval:
                add("cv", split_of("cv" + str(r["row_idx"])), r["text"])
    rng = random.Random(18)
    for off in sorted(rng.sample(range(0, 1380000, 100), args.wiki_pages)):
        d = json.loads(_get(f"{ROWS}?{urllib.parse.urlencode({**WIKI, 'offset': off, 'length': 100})}"))
        for row in d["rows"]:
            n = 0
            sp = split_of(row["row"]["id"])
            for para in row["row"]["text"].split("\n"):
                if len(para) < 20 or para.startswith(("==", "*", "|", "{")):
                    continue
                for s in re.findall(r"[^。]+。", para):
                    c = clean(re.sub(r"（[^）]*）|\([^)]*\)|「|」", "", s).strip())
                    if 10 <= len(c) <= 80 and re.sub(r"[、。！？]", "", c) not in evals:
                        out[sp]["wiki"].append(c)
                        n += 1
                    if n >= 25:
                        break
                if n >= 25:
                    break

    rep = {"wiki": 3, "cv": 10}
    jr = random.Random(5)

    def chunks(lines: list[str]) -> list[str]:
        res, i = [], 0
        while i < len(lines):
            grp = lines[i : i + jr.choices([1, 2, 3], [0.5, 0.3, 0.2])[0]]
            while len(grp) > 1 and not all(g[-1:] in "。！？" for g in grp[:-1]):
                grp = grp[:-1]
            res.append("".join(grp))
            i += len(grp)
        return res

    for sp, by in out.items():
        with open(args.out / f"{sp}.tsv", "w", encoding="utf-8") as fh:
            for src, ts in by.items():
                for t in ts:
                    fh.write(f"{src}\t{t}\n")
        lines = []
        for src, ts in by.items():
            if src == "cv":
                jr.shuffle(ts)
            for _ in range(rep.get(src, 1) if sp == "train" else 1):
                lines += [f"{src}\t{c}\n" for c in chunks(ts)]
        jr.shuffle(lines)
        (args.out / f"{sp}_join.tsv").write_text("".join(lines), encoding="utf-8")
        print(sp, {k: len(v) for k, v in by.items()}, "joined lines", len(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
