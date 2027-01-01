#!/usr/bin/env python3
"""Are enrolled voices named correctly in a meeting?

Each meeting runs through the C++ engine after voices were enrolled from clips
that are not in it. Open meetings: one participant is not enrolled (when there
are two or more) and ``--outsiders`` voices are enrolled that do not take part.
Variants with ``voiceprint_closed_set=1``: every participant enrolled, nobody
else. Shares of the reference speech time of enrolled participants: right name,
wrong name, no name; of the participant who is not enrolled: given a name.

    python scripts/distill/eval_enrolled.py --dir .cache/eval/s5051/dev --enroll .cache/eval/s5051/enroll \\
        --variants "base=;new=embedding_model=...,voiceprint_calibration=..." --jobs 4 --out enrolled.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def run_one(args) -> dict:
    wav, name, opts, config, enroll_dir, seconds, outsiders = args
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.der import parse_rttm
    from sherpa_embed_asr.meeting_eval import apply_relabel
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    wav, enroll_dir = Path(wav), Path(enroll_dir)
    ref = parse_rttm(wav.with_suffix(".rttm"))
    here = sorted({s for _, _, s in ref})
    closed = "voiceprint_closed_set=1" in opts
    rng = np.random.default_rng(sum(map(ord, wav.parent.name + wav.stem)))
    if closed:
        known = here
    else:
        others = [d.name for d in sorted(enroll_dir.iterdir()) if d.name not in here]
        known = (here[:-1] if len(here) > 1 else here) + [str(s) for s in rng.choice(others, outsiders, replace=False)]
    turns: list[tuple[float, float, str]] = []
    relabel: list[dict] = []

    def on(ev: dict) -> None:
        if ev.get("type") in ("speaker", "overlap") and ev.get("spk_id"):
            turns.append((ev["t0"], ev["t1"], ev["spk_id"]))
        elif ev.get("type") == "speaker_relabel":
            relabel[:] = ev["segments"]

    cfg = AsrHarnessConfig.from_json(REPO / config).resolve(REPO)
    cfg.emit_partials = False
    with tempfile.TemporaryDirectory() as tmp:
        store = f"diarization_backend=native;voiceprint_store={tmp}/vp.oedstor;{opts}"
        eng = NativeStreamingAsr(cfg, on_event=on, native_options=store, seibunka=False, correction=False)
        eng.init()
        try:
            for s in known:
                x = np.concatenate([read_wav(w)[0] for w in sorted((enroll_dir / s).glob("*.wav"))])
                eng.enroll_speaker(x[: int(seconds * 16000)], s, s)
            pcm, _ = read_wav(wav)
            for i in range(0, pcm.size, 1600):
                eng.push_pcm(pcm[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
    out = {"variant": name, "set": wav.parent.name, "file": wav.stem}
    for tag, hyp in (("live", turns), ("rel", [(a, b, apply_relabel(a, b, k, relabel)) for a, b, k in turns])):
        r = dict.fromkeys(("known", "right", "wrong", "stranger", "named"), 0.0)
        for a, b, s in ref:
            hit = {"right": 0.0, "wrong": 0.0}
            for c, d, h in hyp:
                if h in known:
                    hit["right" if h == s else "wrong"] += overlap(a, b, c, d)
            if s in known:
                r["known"] += b - a
                r["right"] += hit["right"]
                r["wrong"] += hit["wrong"]
            else:
                r["stranger"] += b - a
                r["named"] += hit["wrong"]
        out[tag] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", type=Path, required=True)
    ap.add_argument("--enroll", type=Path, required=True, help="<voice>/*.wav, not in the meetings")
    ap.add_argument("--variants", required=True, help="name=k=v,k=v;name=...")
    ap.add_argument("--config", default="configs/asr_diarization.json")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--outsiders", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    variants = [(v.split("=", 1)[0], v.split("=", 1)[1].replace(",", ";")) for v in a.variants.split(";")]
    wavs = [w for d in a.dir for w in sorted(d.glob("*.wav"))[: a.limit or None]]
    jobs = [(str(w), n, o, a.config, str(a.enroll), a.seconds, a.outsiders) for n, o in variants for w in wavs]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(run_one, jobs))
    a.out.write_text(json.dumps(rows))
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(wavs), (5000, len(wavs)))
    for st in ("all", *sorted({r["set"] for r in rows})):
        for tag in ("live", "rel"):
            first = None
            for n, _ in variants:
                rs = [r[tag] for r in rows if r["variant"] == n and st in ("all", r["set"])]
                t = {k: np.array([r[k] for r in rs]) for k in rs[0]}
                k, s = t["known"].sum(), max(1e-9, t["stranger"].sum())
                line = (f"{st:11s} {tag:4s} {n:8s} right {t['right'].sum() / k:.3f}  wrong {t['wrong'].sum() / k:.3f}"
                        f"  none {1 - (t['right'].sum() + t['wrong'].sum()) / k:.3f}  stranger named {t['named'].sum() / s:.3f}")
                first = first or t
                if st == "all":
                    i = pick
                    for m, den in (("right", "known"), ("wrong", "known"), ("named", "stranger")):
                        d = (t[m] - first[m])[i].sum(1) / np.maximum(1e-9, t[den][i].sum(1))
                        line += f"  {m} diff [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
                print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
