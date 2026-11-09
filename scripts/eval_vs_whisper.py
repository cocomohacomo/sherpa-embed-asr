#!/usr/bin/env python3
"""Zipformer (this library) vs Whisper (faster-whisper / CTranslate2) on the same utterances.

docs/SPEC_REPORT.md. Whisper is what most transcription apps build on
(directly or via whisper.cpp / faster-whisper). Same utterances, same CER
normalization and the same synthetic noise as eval_noise_robustness.py;
per-utterance offline decode, so it measures the recognizers (no VAD /
streaming, which only this library adds).

    python scripts/eval_vs_whisper.py --corpus .cache/eval/jvnv --tag jvnv --count 150 \\
        --models zipformer,small,kotoba-v2.0,large-v3-turbo --conds clean,white@5,babble@5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
WHISPER = REPO / "models" / "whisper"


def main() -> int:
    import eval_noise_robustness as nr
    from sherpa_embed_asr.cer import character_error_ops

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--models", default="zipformer,small,kotoba-v2.0,large-v3-turbo")
    ap.add_argument("--conds", default="clean,white@5,babble@5")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for every recognizer")
    ap.add_argument("--beam", type=int, default=1, help="Whisper beam size (1 = greedy, apps often use 5)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    utts, pool = nr.load_corpus(a.corpus, a.count)
    audio_sec = sum(u["audio"].size for u in utts) / nr.SR
    mixes = {c: [nr.mix(u, c, pool) for u in utts] for c in a.conds.split(",")}
    rows = []
    for name in a.models.split(","):
        if name == "zipformer":
            asr = nr.make_asr("zipformer", a.threads)
            run = lambda x: nr.recognize(asr, "zipformer", x)  # noqa: E731
            size = sum(f.stat().st_size for f in nr.ZIP.glob("*-epoch-99-avg-1*onnx")
                       if "int8" in f.name or f.name.startswith("decoder-epoch-99-avg-1.onnx"))
        else:
            from faster_whisper import WhisperModel

            model = WhisperModel(str(WHISPER / name), device="cpu", compute_type="int8", cpu_threads=a.threads)

            def run(x, model=model):
                segs, _ = model.transcribe(x, language="ja", beam_size=a.beam, vad_filter=False,
                                           condition_on_previous_text=False, without_timestamps=True)
                return "".join(s.text for s in segs)

            size = (WHISPER / name / "model.bin").stat().st_size
        run(utts[0]["audio"])  # warm-up
        for cond, xs in mixes.items():
            errs = chars = 0
            t0 = time.perf_counter()
            hyps = [run(x) for x in xs]
            wall = time.perf_counter() - t0
            for u, h in zip(utts, hyps):
                o = character_error_ops(u["text"], h)
                errs += o.sub + o.ins + o.delete
                chars += o.ref_chars
            row = {"model": name, "cond": cond, "cer": round(errs / max(1, chars), 4),
                   "rtf": round(wall / audio_sec, 4), "model_mb": round(size / 1e6)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    out = a.out or (REPO / ".cache" / "eval_gate" / f"vs_whisper_{a.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": a.tag, "utterances": len(utts), "threads": a.threads, "beam": a.beam,
                               "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
