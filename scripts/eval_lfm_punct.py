#!/usr/bin/env python3
"""Inner comma 「、」 decided by LFM2.5 as a choice (docs/LFM_CORRECTION.md §4).

The punctuation model (configs/punct_ja_conv.bin) proposes comma positions
with a low threshold (high recall); for each, LFM2.5 is asked "with or
without 、" over the whole sentence (two sentence log-likelihoods, no
generation) and the comma is kept when P(with) >= theta. Gold: reference
texts of JVNV and ReazonSpeech (punctuation stripped, inner commas scored;
sentence ends untouched). Thresholds are tuned on one set and tested on
the other.

    python scripts/eval_lfm_punct.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
MARKS = "、。？！"


def sets() -> dict[str, list[str]]:
    jv = [r["text"] for r in json.loads((REPO / ".cache/eval/jvnv/manifest.json").read_text(encoding="utf-8"))]
    rz = [json.loads(x)["text"] for x in (REPO / ".cache/reazon_gate/manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"jvnv": jv, "reazon": rz}


def gold(text: str) -> tuple[str, set[int], list[tuple[int, str]]]:
    """(plain text, inner comma positions = index of the char before 、, other marks)."""
    plain, commas, other = "", set(), []
    for ch in text:
        if ch in MARKS:
            if plain:
                (commas.add(len(plain) - 1) if ch == "、" else other.append((len(plain) - 1, ch)))
            continue
        plain += ch
    return plain, {c for c in commas if c < len(plain) - 1}, other


def main() -> int:
    from eval_choice_correction import Lm
    from sherpa_embed_asr.punct_model import load_punct_model

    pm = load_punct_model(REPO / "configs/punct_ja_conv.bin")
    lm = Lm(REPO / "models/lfm/LFM2.5-230M-ja-Q8_0.gguf", 1)
    import pickle

    cache = REPO / ".cache" / "ctxcorr" / "lfm_punct.pkl"
    data = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    for name, texts in sets().items():
        if name in data:
            continue
        rows = []
        for t in texts:
            plain, commas, other = gold(t)
            if len(plain) < 4:
                continue
            # positions of commas in the model output -> plain positions
            out, k, bpos = pm.punctuate(plain, None), -1, set()
            for ch in out:
                if ch in MARKS:
                    if ch == "、" and k >= 0:
                        bpos.add(k)
                else:
                    k += 1
            cands = {}
            for i in range(1, len(plain) - 2):
                lp = pm.inner_logprobs(plain, i)
                lo = lp[1] - lp[0]
                if lo > -4.0:
                    cands[i] = lo
            ll0 = lm.loglik(plain)
            scored = {i: (lo, lm.loglik(plain[: i + 1] + "、" + plain[i + 1:]) - ll0) for i, lo in cands.items()}
            rows.append({"gold": commas, "base": bpos, "scored": scored})
        data[name] = rows
    cache.write_bytes(pickle.dumps(data))

    def f1(rows, pred) -> tuple[float, float, float]:
        tp = fp = fn = 0
        for r in rows:
            p = pred(r)
            tp += len(p & r["gold"])
            fp += len(p - r["gold"])
            fn += len(r["gold"] - p)
        P = tp / max(1, tp + fp)
        R = tp / max(1, tp + fn)
        return round(2 * P * R / max(1e-9, P + R), 3), round(P, 3), round(R, 3)

    def lfm_pred(th_lo: float, th_ll: float):
        return lambda r: {i for i, (lo, d) in r["scored"].items() if lo > th_lo and d > th_ll}

    def filt(th_ll: float):
        """precision only: drop the punctuation model's commas LFM does not want."""
        return lambda r: {i for i in r["base"] if r["scored"].get(i, (0.0, 99.0))[1] > th_ll}

    grid = [(lo, ll) for lo in (-4.0, -3.0, -2.0, -1.0, 0.0) for ll in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)]
    report = {}
    for tune, test in (("jvnv", "reazon"), ("reazon", "jvnv")):
        best = max(grid, key=lambda g: f1(data[tune], lfm_pred(*g))[0])
        report[f"tuned_on_{tune}"] = {"params": {"punct_logodds": best[0], "lfm_delta": best[1]},
                                      "test": test,
                                      "baseline": f1(data[test], lambda r: r["base"]),
                                      "lfm": f1(data[test], lfm_pred(*best))}
    for th in (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0):
        report[f"filter_{th}"] = {n: f1(data[n], filt(th)) for n in data}
    report["baseline"] = {n: f1(data[n], lambda r: r["base"]) for n in data}
    report["lfm_-2_-2"] = {n: f1(data[n], lfm_pred(-2.0, -2.0)) for n in data}
    for name in data:
        report[f"{name}_gold_commas"] = sum(len(r["gold"]) for r in data[name])
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
