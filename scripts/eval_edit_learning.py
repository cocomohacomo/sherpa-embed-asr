#!/usr/bin/env python3
"""Does a user's edit carry to the next time the words are spoken? (docs/SPEAKER_HOTWORD_PLAN.md)

JVNV has sentences read by several speakers. For each such pair (A, B) of
clips of one sentence: A goes through the C++ engine, the "user" replaces its
final with the reference text (``edit_final``, learn_hotwords on → the words
the edit introduced become session hotwords), then B is decoded. B's errors
are compared with A then B in one session without the edit (the same
session state: input conditioning, recognizer).

Also counted: errors of B that repeat A's error exactly (the same wrong
string for the same reference span) — what a learned replacement rule
(misrecognition → the user's text) could fix without the decoder.

    python scripts/eval_edit_learning.py [--manifest .cache/eval/jvnv/manifest.json]
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


def wrong_spans(ref: str, hyp: str) -> list[tuple[str, str]]:
    """(reference span, hypothesis span) of each difference, punctuation removed."""
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    return [(ref[i1:i2], hyp[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO / ".cache/eval/jvnv/manifest.json")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import numpy as np

    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    rows = [r for r in json.loads(a.manifest.read_text(encoding="utf-8")) if r.get("ok", True)]
    by_key = collections.defaultdict(list)
    for r in rows:
        by_key[r["key"]].append(r)
    pairs = [(v[i], v[j]) for v in by_key.values() if len(v) >= 2 for i in range(len(v)) for j in range(len(v)) if i != j]
    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
    cfg.emit_partials = False
    cfg.parallel_workers = 1
    sil = np.zeros(8000, np.float32)

    def session():
        finals: list[dict] = []
        eng = NativeStreamingAsr(cfg, on_event=lambda e: finals.append(e) if e.get("type") == "final" else None,
                                 seibunka=False, correction=False)
        eng.init()
        return eng, finals

    def decode(eng, finals, clip) -> tuple[str, list[dict]]:
        x, _ = read_wav(a.manifest.parent / clip["wav"])
        n0 = len(finals)
        eng.push_pcm(np.concatenate([sil, x.astype(np.float32), sil]))
        eng.flush()
        new = finals[n0:]
        return "".join(f.get("text") or "" for f in new), new

    plain_cache: dict[str, str] = {}
    out = []
    t_start = time.time()
    for ra, rb in pairs:
        ref = normalize_for_cer(ra["text"])
        # control: A then B in one session without the edit (same session state)
        key = (ra["wav"], rb["wav"])
        if key not in plain_cache:
            eng, fin = session()
            decode(eng, fin, ra)
            plain_cache[key] = decode(eng, fin, rb)[0]
            eng.close()
        hb0 = normalize_for_cer(plain_cache[key])
        e0 = character_error_ops(ref, hb0).distance if hb0 != ref else 0
        # A, edit, then B in the same session
        eng, fin = session()
        ha_text, a_finals = decode(eng, fin, ra)
        ha = normalize_for_cer(ha_text)
        learned: list[str] = []
        if ha != ref and a_finals:
            f0, f1 = a_finals[0], a_finals[-1]
            # one edit over A's finals: the first final takes the reference, the others are cleared
            learned = eng.edit_final(f0["speech_t0"], f0["speech_t1"], ra["text"], True) or []
            for f in a_finals[1:]:
                eng.edit_final(f["speech_t0"], f["speech_t1"], "　", False)
            deadline = time.time() + 30
            while learned and not eng.hotwords().get("active") and time.time() < deadline:
                time.sleep(0.2)  # the beam-search recognizer is made in the background
        hb1 = normalize_for_cer(decode(eng, fin, rb)[0])
        eng.close()
        e1 = character_error_ops(ref, hb1).distance if hb1 != ref else 0
        # exact repeats of A's errors in plain B (a replacement rule's ceiling)
        wa = {w for w in wrong_spans(ref, ha) if w[1]}
        wb = wrong_spans(ref, hb0)
        rep = sum(len(r) for r, h in wb if (r, h) in wa)
        out.append({"a": ra["wav"], "b": rb["wav"], "ref": ref, "hyp_a": ha, "hyp_b_plain": hb0, "hyp_b_after": hb1,
                    "ref_chars": len(ref), "a_wrong": ha != ref,
                    "learned": learned, "err_b_plain": e0, "err_b_after_edit": e1,
                    "b_err_chars_repeating_a": rep})
    n_ref = sum(r["ref_chars"] for r in out)
    edited = [r for r in out if r["a_wrong"]]
    with_terms = [r for r in edited if r["learned"]]
    summ = {
        "pairs": len(out), "pairs_a_wrong": len(edited), "pairs_terms_learned": len(with_terms),
        "cer_b_plain": sum(r["err_b_plain"] for r in out) / n_ref,
        "cer_b_after_edit": sum(r["err_b_after_edit"] for r in out) / n_ref,
        "terms_pairs_err_plain": sum(r["err_b_plain"] for r in with_terms),
        "terms_pairs_err_after": sum(r["err_b_after_edit"] for r in with_terms),
        "b_err_chars": sum(r["err_b_plain"] for r in out),
        "b_err_chars_repeating_a": sum(r["b_err_chars_repeating_a"] for r in out),
        "fixed_pairs": sum(1 for r in out if r["err_b_after_edit"] < r["err_b_plain"]),
        "broken_pairs": sum(1 for r in out if r["err_b_after_edit"] > r["err_b_plain"]),
        "minutes": round((time.time() - t_start) / 60, 1),
    }
    print(json.dumps(summ, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps({"summary": summ, "rows": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
