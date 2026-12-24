#!/usr/bin/env python3
"""ASR hypotheses with token times for the punctuation evaluation.

Decodes each clip with the product Zipformer (sherpa-onnx offline recognizer,
greedy, no punctuation) and writes rows {ds, ref, hyp, tokens, ts, dur} —
the format of scripts/eval_punctuation.py / eval_punct_conv.py.

Sources (``name=manifest``): fetch_eval_ds_server.py manifests (``wav``,
``text``; jsonl) and the JVNV clip manifest (.cache/eval/jvnv, json list).

    python scripts/make_punct_asr_rows.py --out .cache/eval/asr_ja.json \\
        jsut=benchmark_out/eval_ja/jsut/manifest.jsonl reazon=benchmark_out/eval_ja/reazon/manifest.jsonl \\
        jvnv=.cache/eval/jvnv/manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.install_root import ASR_MODEL_FILES, asr_model_dir  # noqa: E402

ASR = asr_model_dir(REPO)


def _manifest(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8").strip()
    rows = json.loads(text) if text.startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    return [r for r in rows if r.get("ok", True)]


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets", nargs="+", help="name=manifest")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import sherpa_onnx

    rec = sherpa_onnx.OfflineRecognizer.from_transducer(
        tokens=str(ASR / "tokens.txt"), encoder=str(ASR / ASR_MODEL_FILES[0]),
        decoder=str(ASR / ASR_MODEL_FILES[1]), joiner=str(ASR / ASR_MODEL_FILES[2]),
        num_threads=4, sample_rate=16000, feature_dim=80, decoding_method="greedy_search")
    rows = []
    for spec in a.sets:
        name, _, man = spec.partition("=")
        man = Path(man)
        for m in _manifest(man):
            pcm = _read(man.parent / m["wav"])
            s = rec.create_stream()
            s.accept_waveform(16000, pcm)
            rec.decode_stream(s)
            r = s.result
            rows.append({"ds": name, "ref": m["text"], "hyp": r.text, "tokens": list(r.tokens),
                         "ts": [float(t) for t in r.timestamps], "dur": len(pcm) / 16000.0})
        print(name, sum(1 for r in rows if r["ds"] == name), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
