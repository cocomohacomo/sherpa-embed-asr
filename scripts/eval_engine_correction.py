#!/usr/bin/env python3
"""Context correction through the C++ engine (docs/LFM_CORRECTION.md).

Each utterance is pushed as its own stream (0.5 s silence around it), the
finals are collected, and the ASR_EVENT_CORRECTION events with
``applied = 1`` replace their final (matched by t0_unix / t1_unix).
Reports the CER (punctuation removed) before / after, the comma F1 of the
finals before / after (inner 、 against the reference), the numbers of
applied / suggested corrections, and the correction worker wall per audio
second (it runs after the finals, off the ASR path).

Needs a library built with LLAMA_CPP_ROOT and the vocabulary-pruned model
(scripts/prune_lfm_vocab.py).

    python scripts/eval_engine_correction.py --corpus .cache/eval/jvnv --count 150
    python scripts/eval_engine_correction.py --corpus .cache/reazon_gate --count 100
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "python" / "tests"))
sys.path.insert(0, str(REPO / "scripts"))


def comma_positions(text: str) -> tuple[str, set[int]]:
    plain, out = "", set()
    for ch in text:
        if ch in "、。？！":
            if ch == "、" and plain:
                out.add(len(plain) - 1)
            continue
        plain += ch
    return plain, {c for c in out if c < len(plain) - 1}


def main() -> int:
    import test_refactor_r1 as t
    from eval_noise_robustness import load_corpus
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer
    from sherpa_embed_asr.native_engine import _CALLBACK

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--options", default="", help="extra engine options (k=v;...)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--meetings", action="store_true",
                    help="the corpus is a directory of meet*.wav (+ .json turns): one utterance per meeting (long finals)")
    a = ap.parse_args()
    if a.meetings:
        from sherpa_embed_asr.audio_io import read_wav

        utts = []
        for w in sorted(a.corpus.glob("meet*.wav"))[: a.count]:
            pcm, _ = read_wav(w)
            ref = "".join(t["text"] for t in json.loads(w.with_suffix(".json").read_text(encoding="utf-8")))
            utts.append({"id": w.stem, "text": ref, "audio": pcm.astype(np.float32)})
    else:
        utts, _ = load_corpus(a.corpus, a.count)

    events: list[dict] = []

    def cb(ev, _ud):
        e = ev.contents
        if e.type == 2:
            events.append({"kind": "final", "text": (e.text or b"").decode(), "t0": e.t0_unix, "t1": e.t1_unix})
        elif e.type == 12:
            events.append({"kind": "norm", "text": (e.text or b"").decode(), "t0": e.t0_unix, "t1": e.t1_unix,
                           "edits": (e.correction_options or b"").decode()})
        elif e.type == 11:
            events.append({"kind": "corr", "text": (e.text or b"").decode(), "orig": (e.raw_text or b"").decode(),
                           "applied": bool(e.correction_applied), "prob": e.correction_prob,
                           "t0": e.t0_unix, "t1": e.t1_unix})

    keep = _CALLBACK(cb)
    lib = t._lib()
    lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
    lib.asr_engine_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    h = t._engine(lib, "parallel_workers=1;emit_partials=0;correction_suggest=1;" + a.options, False)
    if not lib.asr_engine_is_ready(h):
        print(lib.asr_engine_last_error(h))
        return 1
    warn = lib.asr_engine_last_error(h)
    if warn:
        print("warnings:", warn.decode())
    lib.asr_engine_set_callback(h, keep, None)

    def stats() -> dict:
        buf = ctypes.create_string_buffer(2048)
        lib.asr_engine_stats_json(h, buf, len(buf))
        return json.loads(buf.value)

    sil = np.zeros(8000, dtype=np.float32)
    rows = []
    for u in utts:
        events.clear()
        t._push(lib, h, np.concatenate([sil, u["audio"], sil]))
        deadline = time.time() + 120
        while stats()["correction_pending"] and time.time() < deadline:
            time.sleep(0.02)
        finals = [e for e in events if e["kind"] == "final"]
        after = []
        for f in finals:
            txt = f["text"]
            for c in events:
                if c["kind"] == "corr" and c["applied"] and c["t0"] == f["t0"] and c["t1"] == f["t1"]:
                    txt = c["text"]
            after.append(txt)
        norm = []
        for f, a_txt in zip(finals, after):
            n_txt = a_txt
            for c in events:
                if c["kind"] == "norm" and c["t0"] == f["t0"] and c["t1"] == f["t1"]:
                    n_txt = c["text"]
            norm.append(n_txt)
        rows.append({"id": u["id"], "ref": u["text"], "before": "".join(f["text"] for f in finals),
                     "after": "".join(after), "normalized": "".join(norm),
                     "seibunka": [c for c in events if c["kind"] == "norm" and c["edits"] and '"from"' in c["edits"]],
                     "corrections": [c for c in events if c["kind"] == "corr"]})
    st = stats()
    lib.asr_engine_destroy(h)

    def cer(key: str) -> float:
        e = n = 0
        for r in rows:
            o = character_error_ops(normalize_for_cer(r["ref"]), normalize_for_cer(r[key]))
            e += o.sub + o.ins + o.delete
            n += o.ref_chars
        return round(e / max(1, n), 4)

    def comma_f1(key: str) -> list[float]:
        tp = fp = fn = 0
        for r in rows:
            gp, g = comma_positions(r["ref"])
            hp, h_ = comma_positions(r[key])
            if gp != hp:
                continue  # only where the characters agree (punctuation decision alone)
            tp += len(g & h_)
            fp += len(h_ - g)
            fn += len(g - h_)
        P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return [round(2 * P * R / max(1e-9, P + R), 3), round(P, 3), round(R, 3), tp + fn]

    audio = sum(u["audio"].size for u in utts) / 16000
    fixed = broken = 0
    for r in rows:
        o0 = character_error_ops(normalize_for_cer(r["ref"]), normalize_for_cer(r["before"]))
        o1 = character_error_ops(normalize_for_cer(r["ref"]), normalize_for_cer(r["after"]))
        e0, e1 = o0.sub + o0.ins + o0.delete, o1.sub + o1.ins + o1.delete
        fixed += e1 < e0
        broken += e1 > e0
    report = {"corpus": str(a.corpus), "utterances": len(rows), "cer_before": cer("before"), "cer_after": cer("after"),
              "cer_normalized": cer("normalized"), "seibunka_normalized": st.get("seibunka_normalized", 0),
              "utt_fixed": fixed, "utt_broken": broken,
              "comma_f1_before": comma_f1("before"), "comma_f1_after": comma_f1("after"),
              "applied": st["correction_applied"], "suggested": st["correction_suggested"],
              "correction_rtf": round(st["correction_wall_sec"] / audio, 4),
              "correction_cpu_rtf": round(st.get("correction_cpu_sec", 0.0) / audio, 4),
              "asr_rtf": round(st["asr_wall_sec"] / max(1e-9, st["audio_sec"]), 4)}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    out = a.out or (REPO / ".cache" / "ctxcorr" / f"engine_{a.corpus.name}.json")
    out.write_text(json.dumps({"report": report, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
