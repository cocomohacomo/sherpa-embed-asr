#!/usr/bin/env python3
"""CER and speed of sherpa-onnx ASR models on the same single utterances (docs/MODELS.md).

    python scripts/compare_asr_models.py --in .cache/eval/asr --model cur=transducer:DIR \
        --model parakeet=ctc:DIR --model haas=nemo:DIR

The utterances are the turns of the sessions made by scripts/eval_asr_sets.py, cut at their
reference bounds with 0.3 s of silence added, so the segmentation is the same for every model.
Greedy search, one utterance at a time. The recognizers alone are compared: none of the engine's
VAD, retries or text stages. A CER is given for the written form and, with jacer, one that does
not count spelling variants.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "python"), str(REPO / "scripts")]


def recognizer(kind: str, d: Path, threads: int):
    import sherpa_onnx

    R = sherpa_onnx.OfflineRecognizer

    def part(name: str) -> str:
        found = sorted(d.glob(f"{name}*.onnx"), key=lambda p: (not any(q in p.name for q in (".int8.", ".q8.")), p.name))
        return str(found[0])

    tokens = str(d / "tokens.txt")
    if kind == "ctc":
        return R.from_nemo_ctc(model=part("model"), tokens=tokens, num_threads=threads)
    if kind == "sense":
        return R.from_sense_voice(model=part("model"), tokens=tokens, num_threads=threads, language="ja", use_itn=False)
    return R.from_transducer(encoder=part("encoder"), decoder=part("decoder"), joiner=part("joiner"), tokens=tokens,
                             num_threads=threads, model_type={"nemo": "nemo_transducer", "transducer": "transducer"}[kind])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--model", action="append", required=True, metavar="NAME=KIND:DIR")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    from eval_asr_sets import SR, read
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    clips = []
    for wav in sorted(a.inp.glob("*/*.wav")):
        x = read(wav)
        for t in json.loads(wav.with_suffix(".json").read_text(encoding="utf-8")):
            clips.append((wav.parent.name, x[int(t["start"] * SR): int(t["end"] * SR)], t["text"]))
    sec = sum(x.size for _, x, _ in clips) / SR
    pad = np.zeros(int(0.3 * SR), np.float32)
    out = {}
    print(f"{len(clips)} utterances, {sec:.0f} s, {a.threads} threads")
    print(f"{'model':10s} {'set':14s} {'CER':>6s} {'sub':>6s} {'ins':>6s} {'del':>6s}")
    for spec in a.model:
        name, rest = spec.split("=", 1)
        kind, d = rest.split(":", 1)
        rec = recognizer(kind, Path(d), a.threads)
        acc: dict[str, np.ndarray] = {}
        rows, spent = [], 0.0
        for s, x, ref in clips:
            y = np.concatenate([pad, x, pad])
            t0 = time.perf_counter()
            st = rec.create_stream()
            st.accept_waveform(SR, y)
            rec.decode_stream(st)
            spent += time.perf_counter() - t0
            hyp = st.result.text
            o = character_error_ops(ref, hyp)
            rows.append([s, ref, hyp])
            for key in (s, "ALL"):
                acc[key] = acc.get(key, np.zeros(4)) + [len(normalize_for_cer(ref)), o.sub, o.ins, o.delete]
        for s, (n, su, i, de) in sorted(acc.items(), key=lambda kv: (kv[0] == "ALL", kv[0])):
            print(f"{name:10s} {s:14s} {100 * (su + i + de) / n:6.2f} {100 * su / n:6.2f} {100 * i / n:6.2f} {100 * de / n:6.2f}"
                  + (f"   RTF {spent / sec:.4f}" if s == "ALL" else ""), flush=True)
        try:
            import jacer
        except ImportError:
            jacer = None
        for s in sorted(acc, key=lambda k: (k == "ALL", k)) if jacer else ():
            some = [r for r in rows if s in (r[0], "ALL")]
            c = jacer.cer([r[1] for r in some], [r[2] for r in some], ["cer_strict", "cer_flex"])
            print(f"{name:10s} {s:14s} jacer strict {100 * c['cer_strict']:.2f} flex {100 * c['cer_flex']:.2f}", flush=True)
        out[name] = {"rtf": spent / sec, "rows": rows}
        del rec
    if a.report:
        a.report.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
