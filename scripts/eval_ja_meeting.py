#!/usr/bin/env python3
"""Evaluate the streaming engine on a JA meeting set (Phase 17).

Per file (meetNN.wav + .rttm + .json from make_ja_meeting_jvnv.py):

* DER (speaker / overlap events vs RTTM)
* algorithmic finalization latency (stream position at emit − speech end)
* CER of all finals concatenated vs all turns concatenated
* cpCER: per-speaker concatenation, best hyp→ref speaker mapping
  (unmatched speakers count fully as insertions / deletions)

    python scripts/eval_ja_meeting.py --dir /tmp/ja_meet '{"turn_commit": true}'
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from asr_sherpa_lfm.cer import character_error_ops, normalize_for_cer  # noqa: E402
from asr_sherpa_lfm.der import parse_rttm, score_diarization  # noqa: E402
from asr_sherpa_lfm.der_eval import _read_wav_f32  # noqa: E402
from asr_sherpa_lfm.pipeline import AsrHarnessConfig, SimulateStreamingAsr  # noqa: E402


def _errors(ref: str, hyp: str) -> int:
    o = character_error_ops(ref, hyp)
    return o.sub + o.ins + o.delete


def cp_errors(ref: dict[str, str], hyp: dict[str, str]) -> int:
    """Min total errors over one-to-one speaker mappings."""
    rk, hk = list(ref), list(hyp)
    n = max(len(rk), len(hk))
    rk += [None] * (n - len(rk))
    hk += [None] * (n - len(hk))
    cost = {}
    for r in rk:
        for h in hk:
            rt = ref.get(r, "") if r else ""
            ht = hyp.get(h, "") if h else ""
            cost[r, h] = _errors(rt, ht) if rt else len(normalize_for_cer(ht))
    return min(sum(cost[r, h] for r, h in zip(rk, perm)) for perm in itertools.permutations(hk))


def run_file(wav: Path, kw: dict, cfg_path: Path) -> dict:
    cfg = AsrHarnessConfig.from_json(cfg_path)
    cfg.emit_partials = False
    cfg.parallel_workers = 1
    for k, v in kw.items():
        setattr(cfg, k, v)
    eng = SimulateStreamingAsr(cfg.resolve(REPO))
    finals, hyp_turns, lat = [], [], []

    def on(ev: dict) -> None:
        if ev["type"] == "final":
            finals.append(ev)
            lat.append(eng._ring.end / 16000 - ev["speech_t1"])  # noqa: SLF001
        elif ev["type"] in ("speaker", "overlap") and ev.get("spk_id"):
            hyp_turns.append((ev["t0"], ev["t1"], ev["spk_id"]))

    eng.on_event = on
    eng.init()
    pcm, _ = _read_wav_f32(wav)
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i : i + 1600])
    n_live = len(lat)
    eng.flush()
    eng.close()
    turns = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
    ref_all = "".join(t["text"] for t in turns)
    hyp_all = "".join(f["text"] for f in finals)
    ref_spk: dict[str, str] = {}
    for t in turns:
        ref_spk[t["spk"]] = ref_spk.get(t["spk"], "") + t["text"]
    hyp_spk: dict[str, str] = {}
    for f in finals:
        s = f.get("spk_id") or "?"
        hyp_spk[s] = hyp_spk.get(s, "") + f["text"]
    ref_chars = len(normalize_for_cer(ref_all))
    der = score_diarization(parse_rttm(wav.with_suffix(".rttm")), hyp_turns).der if hyp_turns else 1.0
    return dict(
        ref_chars=ref_chars,
        err=_errors(ref_all, hyp_all),
        cp_err=cp_errors(ref_spk, hyp_spk) if cfg.enable_diarization else None,
        der=der if cfg.enable_diarization else None,
        lat=lat[:n_live],
        turn_commits=getattr(eng, "_turn_commits", 0),
        finals=len(finals),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("overrides", nargs="?", default="{}")
    ap.add_argument("--dir", default="/tmp/ja_meet")
    ap.add_argument("--config", default=str(REPO / "configs/asr_diarization.json"))
    args = ap.parse_args()
    kw = json.loads(args.overrides)
    rows = {Path(w).stem: run_file(Path(w), kw, Path(args.config)) for w in sorted(glob.glob(f"{args.dir}/*.wav"))}
    chars = sum(r["ref_chars"] for r in rows.values())
    lat = np.array([x for r in rows.values() for x in r["lat"]] or [0.0])
    out = {
        "cer": round(sum(r["err"] for r in rows.values()) / chars, 4),
        "lat_med": round(float(np.median(lat)), 2),
        "lat_p90": round(float(np.percentile(lat, 90)), 2),
        "finals": sum(r["finals"] for r in rows.values()),
        "turn_commits": sum(r["turn_commits"] for r in rows.values()),
    }
    if all(r["cp_err"] is not None for r in rows.values()):
        out["cpcer"] = round(sum(r["cp_err"] for r in rows.values()) / chars, 4)
        out["der"] = round(float(np.mean([r["der"] for r in rows.values()])), 4)
        out["der_per_file"] = {k: round(r["der"], 3) for k, r in rows.items()}
    print(json.dumps(kw), json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
