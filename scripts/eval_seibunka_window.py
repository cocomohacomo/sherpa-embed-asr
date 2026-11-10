#!/usr/bin/env python3
"""Constrained 正文化 with a sliding window (python/sherpa_embed_asr/seibunka.py).

Each corpus is one session: the engine's corrected finals per utterance
(eval_engine_correction.py rows) are fed in order. Reported per model and
window size:

* CER against the corpus text (punctuation removed);
* 表記ゆれ: occurrences, in the session output, of a word written in kana
  whose reading equals that of a kanji word written elsewhere in the same
  session (ほんとうに ... 本当に);
* edits proposed by the model, applied, rejected by reason (a rejected
  edit is a hallucination the verifier stopped);
* seconds per sentence (generation, --threads).

    python scripts/eval_seibunka_window.py --models 1.2b,350m,230m-ja --windows 0,3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
MODELS = {
    "230m-ja": REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf",
    "350m": REPO / "models/lfm/LFM2.5-350M-Q4_K_M.gguf",
    "1.2b": REPO / "models/lfm/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
}
KANJI = re.compile(r"[一-龯々]{2,}[ぁ-ん]{0,2}")
HIRA = re.compile(r"[ぁ-ん]{2,}")


def yure(texts: list[str]) -> int:
    """Kana spellings of words the session also writes in kanji."""
    import pykakasi

    kks = pykakasi.kakasi()
    whole = "".join(texts)
    reads = set()
    for m in KANJI.finditer(whole):
        r = "".join(x["hira"] for x in kks.convert(m.group(0)))
        if len(r) >= 3:
            reads.add(r)
    n = 0
    for m in HIRA.finditer(whole):
        run = m.group(0)
        n += sum(run.count(r) for r in reads)
    return n


def main() -> int:
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
    from sherpa_embed_asr.seibunka import ConstrainedNormalizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="1.2b,350m,230m-ja")
    ap.add_argument("--windows", default="0,3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--count", type=int, default=0)
    ap.add_argument("--mode", default="prompt", choices=("prompt", "scored"))
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--max-spans", type=int, default=20)
    ap.add_argument("--dict", default="", help="kana_kanji.tsv (Mozc-derived); default: pykakasi (prototype)")
    a = ap.parse_args()
    corpora = {}
    for tag, path in (("jvnv", ".cache/ctxcorr/engine_jvnv.json"), ("reazon", ".cache/ctxcorr/engine_reazon_gate.json")):
        rows = json.loads((REPO / path).read_text(encoding="utf-8"))["rows"]
        corpora[tag] = rows[: a.count] if a.count else rows

    def cer(rows, hyps) -> float:
        e = n = 0
        for r, h in zip(rows, hyps):
            o = character_error_ops(normalize_for_cer(r["ref"]), normalize_for_cer(h))
            e += o.sub + o.ins + o.delete
            n += o.ref_chars
        return round(e / max(1, n), 4)

    report = {}
    for tag, rows in corpora.items():
        inp = [r["after"] for r in rows]
        rules = ConstrainedNormalizer(None, window=0)
        ruled = [rules.feed(x) for x in inp]
        report[tag] = {"input": {"cer": cer(rows, inp), "yure": yure(inp)},
                       "rules": {"cer": cer(rows, ruled), "yure": yure(ruled)}}
        print(tag, "input", report[tag]["input"], "rules", report[tag]["rules"], flush=True)
    for mname in a.models.split(","):
        for w in (int(x) for x in a.windows.split(",")):
            norm = None
            for tag, rows in corpora.items():
                norm = ConstrainedNormalizer(str(MODELS[mname]), window=w, threads=a.threads,
                                                                         mode=a.mode, margin=a.margin, max_spans=a.max_spans,
                                                                         dict_path=a.dict or None) if norm is None else norm
                norm.context.clear()
                norm.stats = type(norm.stats)()
                t0 = time.perf_counter()
                outs, changes = [], []
                for r in rows:
                    before = norm.stats.applied
                    o = norm.feed(r["after"])
                    outs.append(o)
                    if norm.stats.applied > before and len(changes) < 8:
                        changes.append([r["after"], o])
                wall = time.perf_counter() - t0
                st = norm.stats
                key = f"{mname}/{a.mode}/w{w}"
                report[tag][key] = {"cer": cer(rows, outs), "yure": yure(outs), "proposed": st.proposed,
                                    "applied": st.applied, "rejected": dict(st.rejected),
                                    "sec_per_sentence": round(wall / len(rows), 3), "examples": changes,
                                    "suggestions": [list(x) for x in getattr(norm, "suggestions", [])[:12]]}
                if hasattr(norm, "suggestions"):
                    norm.suggestions.clear()
                print(tag, key, json.dumps({k: v for k, v in report[tag][key].items() if k != "examples"},
                                           ensure_ascii=False), flush=True)
            del norm
    out = REPO / ".cache" / "ctxcorr" / f"seibunka_window_{a.mode}{'_dict' if a.dict else ''}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
