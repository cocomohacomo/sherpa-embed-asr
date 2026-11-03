"""Evaluate the streaming engine on a JA meeting set (Phase 17).

Per file (``meetNN.wav`` + ``.rttm`` + ``.json`` from
``scripts/make_ja_meeting_jvnv.py``):

* DER (speaker / overlap events vs RTTM), also after the session relabel
  and over the last 2/3 of the file (steady state)
* algorithmic finalization latency (stream position at emit − speech end)
* CER of all finals concatenated vs all turns concatenated
* cpCER: per-speaker concatenation, best hyp→ref speaker mapping
  (unmatched speakers count fully as insertions / deletions)

Usage::

  python -m sherpa_embed_asr.eval meeting --dir .cache/eval/ja_meet
  python -m sherpa_embed_asr.eval meeting --dir .cache/eval/ja_meet --set asr_unit=piece \\
      --dia relabel_threshold=0.5
  # legacy JSON form ("dia.<field>" = DiarizationConfig field):
  python -m sherpa_embed_asr.eval meeting --dir .cache/eval/ja_meet '{"dia.relabel_threshold": 0.5}'
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio_io import read_wav_mono
from .cer import character_error_ops, normalize_for_cer
from .der import parse_rttm, score_diarization
from .eval_common import add_config_args, apply_overrides, data_dir, load_harness_config, parse_value

DEFAULT_CONFIG = Path("configs/asr_diarization.json")


def _errors(ref: str, hyp: str) -> int:
    o = character_error_ops(ref, hyp)
    return o.sub + o.ins + o.delete


def cp_errors(ref: dict[str, str], hyp: dict[str, str]) -> int:
    """Min total errors over one-to-one speaker mappings.

    Optimal assignment (scipy) when installed; otherwise brute force, which
    is only feasible for a handful of speakers (a hypothesis with many
    over-split speakers would take n! steps).
    """
    rk: list[Optional[str]] = list(ref)
    hk: list[Optional[str]] = list(hyp)
    n = max(len(rk), len(hk))
    if n == 0:
        return 0
    rk += [None] * (n - len(rk))
    hk += [None] * (n - len(hk))
    cost = np.zeros((n, n), dtype=np.int64)
    for i, r in enumerate(rk):
        for j, h in enumerate(hk):
            rt = ref.get(r, "") if r else ""
            ht = hyp.get(h, "") if h else ""
            cost[i, j] = _errors(rt, ht) if rt else len(normalize_for_cer(ht))
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore

        rows, cols = linear_sum_assignment(cost)
        return int(cost[rows, cols].sum())
    except ImportError:
        pass
    if n > 8:
        raise RuntimeError(f"cpCER over {n} speakers needs scipy (pip install scipy) or --no-cp")
    return int(min(sum(cost[i, j] for i, j in enumerate(perm)) for perm in itertools.permutations(range(n))))


def apply_relabel(t0: float, t1: float, spk: str, segs: list[dict]) -> str:
    """Corrected id of [t0, t1]: the relabel segment overlapping it most."""
    best, best_ov = spk, 0.0
    for x in segs:
        ov = min(t1, x["t1"]) - max(t0, x["t0"])
        if ov > best_ov and x["from"] == spk:
            best, best_ov = x["to"], ov
    return best


def _tail_der(ref, hyp) -> float:  # noqa: ANN001
    end = max((t[1] for t in ref), default=0.0)
    cut = end / 3.0

    def clip(turns):  # noqa: ANN001, ANN202
        return [(max(a, cut), b, k) for a, b, k in turns if b > cut]

    return score_diarization(clip(ref), clip(hyp)).der if hyp else 1.0


def run_file(wav: Path, cfg, dia_overrides: dict[str, Any], cp: bool = True) -> dict:  # noqa: ANN001
    """Stream one meeting WAV; ``cfg`` is a resolved harness config."""
    from .pipeline import SimulateStreamingAsr

    eng = SimulateStreamingAsr(cfg)
    sr = float(cfg.sample_rate)
    finals: list[dict] = []
    hyp_turns: list[tuple[float, float, str]] = []
    lat: list[float] = []
    relabel: list[dict] = []

    def on(ev: dict) -> None:
        if ev["type"] == "final":
            finals.append(ev)
            lat.append(eng._ring.end / sr - ev["speech_t1"])  # noqa: SLF001
        elif ev["type"] in ("speaker", "overlap") and ev.get("spk_id"):
            hyp_turns.append((ev["t0"], ev["t1"], ev["spk_id"]))
        elif ev["type"] == "speaker_relabel":
            relabel[:] = ev["segments"]  # the last (final) event is authoritative

    eng.on_event = on
    pcm = read_wav_mono(wav, cfg.sample_rate)
    eng.init()
    try:
        for key, value in dia_overrides.items():  # DiarizationConfig fields
            if eng.diarizer is not None:
                if not hasattr(eng.diarizer.config, key):
                    raise ValueError(f"unknown diarization field {key!r}")
                setattr(eng.diarizer.config, key, value)
        for i in range(0, pcm.size, 1600):
            eng.push_pcm(pcm[i : i + 1600])
        n_live = len(lat)
        eng.flush()
    finally:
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
    dia = bool(cfg.enable_diarization)
    ref = parse_rttm(wav.with_suffix(".rttm"))
    der = score_diarization(ref, hyp_turns).der if hyp_turns else 1.0
    rel_turns = [(a, b, apply_relabel(a, b, k, relabel)) for a, b, k in hyp_turns]
    der_rel = score_diarization(ref, rel_turns).der if rel_turns else 1.0
    return dict(
        ref_chars=len(normalize_for_cer(ref_all)),
        err=_errors(ref_all, hyp_all),
        cp_err=cp_errors(ref_spk, hyp_spk) if dia and cp else None,
        der=der if dia else None,
        der_rel=der_rel if dia else None,
        cp_err_rel=cp_errors(ref_spk, rel_spk) if dia and cp else None,
        # steady state: DER over the last 2/3 of the file (after warm-up)
        der_tail=_tail_der(ref, hyp_turns) if dia else None,
        lat=lat[:n_live],
        turn_commits=getattr(eng, "_turn_commits", 0),
        finals=len(finals),
    )


def summarize(rows: dict[str, dict]) -> dict:
    """Corpus-level numbers of :func:`run_file` rows."""
    chars = sum(r["ref_chars"] for r in rows.values())
    lat = np.array([x for r in rows.values() for x in r["lat"]] or [0.0])
    out: dict[str, Any] = {
        "files": len(rows),
        "cer": round(sum(r["err"] for r in rows.values()) / chars, 4) if chars else None,
        "lat_med": round(float(np.median(lat)), 2),
        "lat_p90": round(float(np.percentile(lat, 90)), 2),
        "finals": sum(r["finals"] for r in rows.values()),
        "turn_commits": sum(r["turn_commits"] for r in rows.values()),
    }
    if rows and all(r["der"] is not None for r in rows.values()):
        out["der"] = round(float(np.mean([r["der"] for r in rows.values()])), 4)
        out["der_relabel"] = round(float(np.mean([r["der_rel"] for r in rows.values()])), 4)
        out["der_tail"] = round(float(np.mean([r["der_tail"] for r in rows.values()])), 4)
        out["der_per_file"] = {k: round(r["der"], 3) for k, r in rows.items()}
    if rows and chars and all(r["cp_err"] is not None for r in rows.values()):
        out["cpcer"] = round(sum(r["cp_err"] for r in rows.values()) / chars, 4)
        out["cpcer_relabel"] = round(sum(r["cp_err_rel"] for r in rows.values()) / chars, 4)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "overrides_json",
        nargs="?",
        default="{}",
        help='legacy JSON overrides, e.g. \'{"turn_commit": true, "dia.relabel_threshold": 0.5}\'',
    )
    ap.add_argument("--dir", type=Path, default=None, help="folder of meetNN.wav/.rttm/.json (default <root>/.cache/eval/ja_meet)")
    add_config_args(ap)
    ap.set_defaults(config=DEFAULT_CONFIG)
    ap.add_argument(
        "--dia",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a DiarizationConfig field (repeatable)",
    )
    ap.add_argument("--no-cp", action="store_true", help="skip cpCER (long files)")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        legacy = json.loads(args.overrides_json)
    except json.JSONDecodeError as exc:
        ap.error(f"overrides JSON: {exc}")
    if not isinstance(legacy, dict):
        ap.error("overrides JSON must be an object")
    dia = {k[4:]: v for k, v in legacy.items() if k.startswith("dia.")}
    for kv in args.dia:
        key, sep, raw = kv.partition("=")
        if not sep:
            ap.error(f"--dia expects KEY=VALUE, got {kv!r}")
        dia[key.strip()] = parse_value(raw)
    sets = [f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in legacy.items() if not k.startswith("dia.")]
    try:
        cfg = load_harness_config(
            args.config,
            args.root,
            provider=args.provider,
            resolve=False,
            emit_partials=False,
            parallel_workers=1,
        )
        apply_overrides(cfg, sets + list(args.overrides))
    except (FileNotFoundError, ValueError) as exc:
        ap.error(str(exc))
    cfg = cfg.resolve(args.root)

    if args.dir is None:
        args.dir = data_dir(args.root, "ja_meet")
    wavs = sorted(args.dir.glob("*.wav"))
    if not wavs:
        print(f"no *.wav under {args.dir} (make them with scripts/make_ja_meeting_jvnv.py)", file=sys.stderr)
        return 2
    rows = {w.stem: run_file(w, cfg, dia, cp=not args.no_cp) for w in wavs}
    out = summarize(rows)
    print(json.dumps(legacy), json.dumps(out, ensure_ascii=False), flush=True)
    if args.json_out:
        from .eval_common import write_json

        write_json(args.json_out, {"overrides": legacy, "set": args.overrides, "dia": dia, **out})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
