#!/usr/bin/env python3
"""Punctuation of the product path, replayable (docs/POSTPROCESS.md).

``collect``: JVNV meetings and ReazonSpeech sessions go through the C++
engine once (llm_context on: raw text, char times, cut flag per final) →
``.cache/eval_gate/punct_rows/<set>.jsonl`` with the reference per session.

``eval``: the finals are punctuated again by ``build/punct_replay`` (the
engine's PunctModelNative; a build with changes is compared with the saved
rows, no recognizer run) and scored:

* 「、」 and 「。？」 precision / recall / F1 on aligned characters (as
  ``eval corpus``);
* unnatural marks per 1,000 characters, in the hypothesis and (the natural
  rate) in the reference:
  - ``in_word``: a mark inside a word — kanji|kanji, katakana|katakana,
    digit|digit, or the two sides make a word of the kana-kanji table
    (a reading or a spelling, 3+ characters across the mark);
  - ``before_particle``: 「、」 right before a particle that cannot start a
    phrase (は が を に へ で と の も や から まで より ね よ);
  - ``dense``: two 「、」 within 3 characters;
  - ``question_no_cue``: 「？」 after a phrase with no question cue
    (か の かな でしょう ですか ます か 等 in the last 3 characters).

    python scripts/eval_punct_replay.py collect
    python scripts/eval_punct_replay.py eval [--bin build/punct_replay] [--label new]
"""

from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
OUT = REPO / ".cache" / "eval_gate" / "punct_rows"
MARKS = "、。？！"
PARTICLES = ("は", "が", "を", "に", "へ", "で", "と", "の", "も", "や", "から", "まで", "より", "ね", "よ")
Q_CUES = ("か", "の", "かな", "でしょう", "だろう", "ですか", "ますか", "って", "る", "い", "た")


def collect() -> None:
    import numpy as np

    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.corpus_eval import build_sessions
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
    cfg.emit_partials = False
    OUT.mkdir(parents=True, exist_ok=True)

    def run(audio) -> list[dict]:
        ev: list[dict] = []
        eng = NativeStreamingAsr(cfg, on_event=lambda e: ev.append(e) if e.get("type") == "llm_context" else None,
                                 native_options="llm_context=1", seibunka=False, correction=False)
        eng.init()
        for i in range(0, audio.size, 1600):
            eng.push_pcm(audio[i: i + 1600])
        eng.flush()
        eng.close()
        rows = []
        for e in ev:
            if "raw_text" not in e:
                continue
            t0 = float(e.get("t0") or 0.0)
            rows.append({"raw": e["raw_text"], "text": e["text"], "cut": bool(e.get("cut_end")),
                         "times": [round(float(t) - t0, 3) for t in (e.get("char_times") or [])]})
        return rows

    sessions = []
    for d in (REPO / ".cache/eval/ja_meet_gate", REPO / ".cache/eval/ja_meet"):
        for w in sorted(d.glob("meet*.wav")):
            ref = "".join(t["text"] for t in json.loads(w.with_suffix(".json").read_text(encoding="utf-8")))
            pcm, _ = read_wav(w)
            sessions.append(("jvnv", f"{d.name}/{w.stem}", pcm.astype(np.float32), ref))
    for s in build_sessions(REPO / ".cache/reazon_test", per_session=40, snr_db=None, seed=0):
        sessions.append(("reazon", s.name, s.audio, s.text))
    files = {}
    for kind, name, audio, ref in sessions:
        rows = run(audio)
        files.setdefault(kind, []).append({"session": name, "ref": ref, "finals": rows})
        print(kind, name, len(rows), flush=True)
    for kind, v in files.items():
        (OUT / f"{kind}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")


def _plain_marks(text: str) -> tuple[str, list[str]]:
    plain, marks = "", []
    for c in text:
        if c in MARKS or c == "?":
            if marks:
                marks[-1] = "？" if c in "？?" else c
            continue
        if c.isspace():
            continue
        plain += c
        marks.append("")
    return plain, marks


def score(ref: str, hyp: str, st: dict) -> None:
    rp, rm = _plain_marks(ref)
    hp, hm = _plain_marks(hyp)
    sm = difflib.SequenceMatcher(None, rp, hp, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            r, h = rm[a + k], hm[b + k]
            for name, pred in (("comma", lambda x: x == "、"), ("period", lambda x: x in "。？！" and x != "")):
                rr, hh = pred(r), pred(h)
                st[name][0] += rr and hh
                st[name][1] += hh and not rr
                st[name][2] += rr and not hh


def _kind(c: str) -> str:
    o = ord(c)
    if 0x4E00 <= o <= 0x9FFF or c == "々":
        return "k"
    if 0x30A1 <= o <= 0x30FA or c == "ー":
        return "K"
    if c.isdigit():
        return "d"
    if 0x3041 <= o <= 0x3096:
        return "h"
    return "o"


class Words:
    """Readings and spellings of the kana-kanji table (in_word check)."""

    def __init__(self) -> None:
        self.w: set[str] = set()
        path = REPO / "models/seibunka/kana_kanji.tsv"
        if path.exists():
            for line in path.open(encoding="utf-8"):
                k, _, rest = line.rstrip("\n").partition("\t")
                if len(k) >= 3:
                    self.w.add(k)
                for it in rest.split(","):
                    s = it.rpartition(":")[0]
                    if len(s) >= 3:
                        self.w.add(s)

    def spans(self, plain: str, i: int) -> bool:
        """A word of the table covers the boundary after plain[i]."""
        for a in range(max(0, i - 5), i + 1):
            for b in range(i + 2, min(len(plain), a + 8) + 1):
                if plain[a:b] in self.w:
                    return True
        return False


def unnatural(text: str, words: Words) -> dict[str, int]:
    out = {"in_word": 0, "before_particle": 0, "dense": 0, "question_no_cue": 0}
    plain, marks = _plain_marks(text)
    last_comma = -10
    for i, m in enumerate(marks):
        if not m or i + 1 >= len(plain):
            continue
        a, b = plain[i], plain[i + 1]
        ka, kb = _kind(a), _kind(b)
        if (ka == kb and ka in "kKd") or words.spans(plain, i):
            out["in_word"] += 1
        if m == "、":
            if any(plain.startswith(p, i + 1) for p in PARTICLES) and ka != "h":
                out["before_particle"] += 1
            if i - last_comma <= 3:
                out["dense"] += 1
            last_comma = i
    for i, m in enumerate(marks):
        if m == "？" and not any(plain[: i + 1].endswith(q) for q in Q_CUES):
            out["question_no_cue"] += 1
    return out


def evaluate(bin_path: Path, label: str, sets: list[str], extra: list[str]) -> dict:
    words = Words()
    res = {}
    for kind in sets:
        data = json.loads((OUT / f"{kind}.json").read_text(encoding="utf-8"))
        lines = []
        for s in data:
            for f in s["finals"]:
                lines.append(("1" if f["cut"] else "0") + "\t" + f["raw"] + "\t" + ",".join(str(t) for t in f["times"]))
        cmd = [str(bin_path), str(REPO / "configs/punct_ja_conv.bin"), str(REPO / "configs/punct_ja_gru.bin"), *extra]
        outp = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.split("\n")
        k = 0
        st = {"comma": [0, 0, 0], "period": [0, 0, 0]}
        un = {"in_word": 0, "before_particle": 0, "dense": 0, "question_no_cue": 0}
        un_ref = dict(un)
        chars = ref_chars = 0
        examples: dict[str, list[str]] = {x: [] for x in un}
        for s in data:
            hyp_parts = []
            for _ in s["finals"]:
                hyp_parts.append(outp[k])
                k += 1
            hyp = "".join(hyp_parts)
            score(s["ref"], hyp, st)
            for part in hyp_parts:
                u = unnatural(part, words)
                for x, v in u.items():
                    un[x] += v
                    if v and len(examples[x]) < 6:
                        examples[x].append(part)
            for x, v in unnatural(s["ref"], words).items():
                un_ref[x] += v
            chars += len(_plain_marks(hyp)[0])
            ref_chars += len(_plain_marks(s["ref"])[0])
        marks = {}
        for name, (tp, fp, fn) in st.items():
            p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
            marks[name] = {"p": round(p, 4), "r": round(r, 4), "f1": round(2 * p * r / max(1e-9, p + r), 4)}
        res[kind] = {"marks": marks,
                     "unnatural_per_1k": {x: round(1000 * v / max(1, chars), 2) for x, v in un.items()},
                     "reference_per_1k": {x: round(1000 * v / max(1, ref_chars), 2) for x, v in un_ref.items()},
                     "examples": examples}
        print(label, kind, json.dumps({"marks": marks, "unnatural": res[kind]["unnatural_per_1k"],
                                       "ref": res[kind]["reference_per_1k"]}, ensure_ascii=False), flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect")
    e = sub.add_parser("eval")
    e.add_argument("--bin", type=Path, default=REPO / "build" / "punct_replay")
    e.add_argument("--label", default="current")
    e.add_argument("--sets", default="jvnv,reazon")
    e.add_argument("--extra", default="", help="extra punct_replay arguments (space separated)")
    e.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect()
        return 0
    res = evaluate(a.bin, a.label, a.sets.split(","), a.extra.split())
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
