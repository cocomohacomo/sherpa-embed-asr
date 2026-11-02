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
from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer  # noqa: E402
from sherpa_embed_asr.der import parse_rttm, score_diarization  # noqa: E402
from sherpa_embed_asr.der_eval import _read_wav_f32  # noqa: E402
from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr  # noqa: E402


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


def apply_relabel(t0: float, t1: float, spk: str, segs: list[dict]) -> str:
    """Corrected id of [t0, t1]: the relabel segment overlapping it most."""
    best, best_ov = spk, 0.0
    for x in segs:
        ov = min(t1, x["t1"]) - max(t0, x["t0"])
        if ov > best_ov and x["from"] == spk:
            best, best_ov = x["to"], ov
    return best


def _tail_der(ref, hyp):  # noqa: ANN001, ANN202
    end = max((t[1] for t in ref), default=0.0)
    cut = end / 3.0

    def clip(turns):  # noqa: ANN001, ANN202
        return [(max(a, cut), b, k) for a, b, k in turns if b > cut]

    return score_diarization(clip(ref), clip(hyp)).der if hyp else 1.0


def run_file(wav: Path, kw: dict, cfg_path: Path, cp: bool = True) -> dict:
    cfg = AsrHarnessConfig.from_json(cfg_path)
    cfg.emit_partials = False
    cfg.parallel_workers = 1
    for k, v in kw.items():
        if not k.startswith("dia."):
            setattr(cfg, k, v)
    eng = SimulateStreamingAsr(cfg.resolve(REPO))
    finals, hyp_turns, lat, relabel = [], [], [], []

    def on(ev: dict) -> None:
        if ev["type"] == "final":
            finals.append(ev)
            lat.append(eng._ring.end / 16000 - ev["speech_t1"])  # noqa: SLF001
        elif ev["type"] in ("speaker", "overlap") and ev.get("spk_id"):
            hyp_turns.append((ev["t0"], ev["t1"], ev["spk_id"]))
        elif ev["type"] == "speaker_relabel":
            relabel[:] = ev["segments"]  # the last (final) event is authoritative

    eng.on_event = on
    eng.init()
    for k, v in kw.items():  # "dia.<field>": DiarizationConfig override
        if k.startswith("dia.") and eng.diarizer is not None:
            setattr(eng.diarizer.config, k[4:], v)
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
    def per_spk(fn) -> dict[str, str]:  # noqa: ANN001
        out: dict[str, str] = {}
        for f in finals:
            s = fn(f)
            out[s] = out.get(s, "") + f["text"]
        return out

    hyp_spk = per_spk(lambda f: f.get("spk_id") or "?")
    rel_spk = per_spk(
        lambda f: apply_relabel(f["speech_t0"], f["speech_t1"], f.get("spk_id") or "?", relabel)
    )
    ref_chars = len(normalize_for_cer(ref_all))
    ref = parse_rttm(wav.with_suffix(".rttm"))
    der = score_diarization(ref, hyp_turns).der if hyp_turns else 1.0
    rel_turns = [(a, b, apply_relabel(a, b, k, relabel)) for a, b, k in hyp_turns]
    der_rel = score_diarization(ref, rel_turns).der if rel_turns else 1.0
    return dict(
        ref_chars=ref_chars,
        err=_errors(ref_all, hyp_all),
        cp_err=cp_errors(ref_spk, hyp_spk) if cfg.enable_diarization and cp else None,
        der=der if cfg.enable_diarization else None,
        der_rel=der_rel if cfg.enable_diarization else None,
        cp_err_rel=cp_errors(ref_spk, rel_spk) if cfg.enable_diarization and cp else None,
        # steady state: DER over the last 2/3 of the file (after warm-up)
        der_tail=_tail_der(ref, hyp_turns) if cfg.enable_diarization else None,
        lat=lat[:n_live],
        turn_commits=getattr(eng, "_turn_commits", 0),
        finals=len(finals),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("overrides", nargs="?", default="{}")
    ap.add_argument("--dir", default="/tmp/ja_meet")
    ap.add_argument("--config", default=str(REPO / "configs/asr_diarization.json"))
    ap.add_argument("--no-cp", action="store_true", help="skip cpCER (long files)")
    args = ap.parse_args()
    kw = json.loads(args.overrides)
    rows = {
        Path(w).stem: run_file(Path(w), kw, Path(args.config), cp=not args.no_cp)
        for w in sorted(glob.glob(f"{args.dir}/*.wav"))
    }
    chars = sum(r["ref_chars"] for r in rows.values())
    lat = np.array([x for r in rows.values() for x in r["lat"]] or [0.0])
    out = {
        "cer": round(sum(r["err"] for r in rows.values()) / chars, 4),
        "lat_med": round(float(np.median(lat)), 2),
        "lat_p90": round(float(np.percentile(lat, 90)), 2),
        "finals": sum(r["finals"] for r in rows.values()),
        "turn_commits": sum(r["turn_commits"] for r in rows.values()),
    }
    if all(r["der"] is not None for r in rows.values()):
        out["der"] = round(float(np.mean([r["der"] for r in rows.values()])), 4)
        out["der_relabel"] = round(float(np.mean([r["der_rel"] for r in rows.values()])), 4)
        out["der_tail"] = round(float(np.mean([r["der_tail"] for r in rows.values()])), 4)
    if all(r["cp_err"] is not None for r in rows.values()):
        out["cpcer"] = round(sum(r["cp_err"] for r in rows.values()) / chars, 4)
        out["der"] = round(float(np.mean([r["der"] for r in rows.values()])), 4)
        out["cpcer_relabel"] = round(sum(r["cp_err_rel"] for r in rows.values()) / chars, 4)
        out["der_relabel"] = round(float(np.mean([r["der_rel"] for r in rows.values()])), 4)
        out["der_per_file"] = {k: round(r["der"], 3) for k, r in rows.items()}
    print(json.dumps(kw), json.dumps(out, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
