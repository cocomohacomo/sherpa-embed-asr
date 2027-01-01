#!/usr/bin/env python3
"""The clustering thresholds for another speaker model, chosen on recorded embeddings.

Cosines of a new model are on another scale, and the engine's thresholds were
chosen for the shipped one. Random search, then steps around the best, over
recordings of scripts/diar_replay.py (development meetings only, never JVNV).

A setting's score is the mean over the sets of the live plus the relabelled
confusion and a small price for a wrong number of speakers; the worse of two
halves of the meetings counts, so that one lucky meeting does not decide.
With --reference (the shipped model's recordings of the same meetings) a set that
gets worse than with the shipped model and thresholds costs three times as much.

    python scripts/distill/tune_clustering.py --in .cache/eval/rep_k2 --reference .cache/eval/rep_base --out runs/tuned_k2.json
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diar_replay import replay  # noqa: E402

CONFIG = "configs/asr_diarization.json"
DEFAULT = {"similarity_threshold": 0.45, "warmup_similarity": 0.5, "live_raw_join": 0.7, "live_center_threshold": 0.2,
           "unsettled_similarity": 0.35, "relabel_center_threshold": 0.2, "relabel_raw_merge": 0.8,
           "relabel_alike_similarity": 0.6, "relabel_new_similarity": 0.5}
RANGE = {"similarity_threshold": (0.2, 0.55), "warmup_similarity": (0.2, 0.6), "live_raw_join": (0.35, 0.85),
         "live_center_threshold": (0.05, 0.4), "unsettled_similarity": (0.15, 0.45), "relabel_center_threshold": (0.05, 0.4),
         "relabel_raw_merge": (0.4, 0.9), "relabel_alike_similarity": (0.25, 0.75), "relabel_new_similarity": (0.2, 0.6)}


def score(rows: list[dict], half: int, ref: list[dict] | None = None) -> float:
    out = []
    for s in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == s][half::2]
        sec = sum(r["sec"] for r in rs)
        off = sum(abs(r["nl"] - r["ref"]) + abs(r["nr"] - r["ref"]) for r in rs) / sum(r["ref"] for r in rs)
        out.append(sum(r["cl"] + r["cr"] for r in rs) / sec + 0.05 * off)
        if ref:
            was = [r for r in ref if r["set"] == s][half::2]
            out[-1] += sum(3 * max(0.0, sum(r[k] for r in rs) - sum(r[k] for r in was)) / sec for k in ("cl", "cr"))
    return float(np.mean(out))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", type=Path, action="append", required=True)
    ap.add_argument("--reference", type=Path, action="append", default=[], help="one per --in, in the same order")
    ap.add_argument("--start", action="append", default=[], help="try this setting first (k=v,k=v)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--random", type=int, default=250)
    ap.add_argument("--local", type=int, default=250)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files, rng = [f for d in a.src for f in sorted(d.glob("*.pkl"))], np.random.default_rng(a.seed)
    first = [{**DEFAULT, **{k: float(v) for k, v in (q.split("=") for q in t.split(","))}} for t in a.start]
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        def label(fs: list[Path], o: dict) -> list[dict]:
            return list(ex.map(replay, fs, [o] * len(fs), [CONFIG] * len(fs), chunksize=4))

        ref = label([d / f.name for s, d in zip(a.src, a.reference, strict=True) for f in files if f.parent == s], DEFAULT) \
            if a.reference else None

        def run(o: dict) -> tuple[float, list[dict]]:
            rows = label(files, o)
            return max(score(rows, 0, ref), score(rows, 1, ref)), rows

        def table(name: str, rows: list[dict]) -> None:
            for s in sorted({r["set"] for r in rows}):
                rs = [r for r in rows if r["set"] == s]
                sec = sum(r["sec"] for r in rs)
                print(f"{name:8} {s:11} conf {sum(r['cl'] for r in rs) / sec:.4f} / {sum(r['cr'] for r in rs) / sec:.4f}"
                      f"  speakers {sum(r['ref'] for r in rs)} / {sum(r['nl'] for r in rs)} / {sum(r['nr'] for r in rs)}", flush=True)

        if ref:
            table("shipped", ref)
        best, rows = run(DEFAULT)
        opt = DEFAULT
        print(f"default {best:.4f}")
        table("default", rows)
        for i in range(-len(first), a.random + a.local):
            if i < 0:
                o = first[i]
            elif i < a.random:
                o = {k: round(float(rng.uniform(*r)), 2) for k, r in RANGE.items()}
            else:  # two or three thresholds at a time, in steps that shrink
                o, w = dict(opt), 0.25 * (1 - (i - a.random) / a.local) + 0.04
                for k in rng.choice(list(RANGE), int(rng.integers(1, 4)), replace=False):
                    lo, hi = RANGE[k]
                    o[str(k)] = round(float(np.clip(o[k] + rng.normal(0, w * (hi - lo)), lo, hi)), 2)
            v, got = run(o)
            if v < best:
                best, opt, rows = v, o, got
                print(f"{i}: {best:.4f} {opt}", flush=True)
        table("chosen", rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"score": best, "options": opt, "native": ",".join(f"{k}={v}" for k, v in opt.items())}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
