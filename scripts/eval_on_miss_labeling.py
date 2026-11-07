#!/usr/bin/env python3
"""Phase 20: fair DER / RTF with mid-session user voiceprint labels (oed).

Cold-start each meeting (empty ProfileStore). On each ASR ``final`` that is
not yet ``identified`` and lasts ≥ ``--min-sec``, oracle-label it from the
RTTM (first time we see that reference speaker, up to ``--budget``).

This is the product path ``diarization.backend=oed`` + interactive
``label_segment`` (not pre-enrolled profiles).

    python scripts/eval_on_miss_labeling.py \\
        --dir .cache/eval/ja_meet_gate \\
        --config configs/asr_diarization_der.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[1]
OED_ROOT = REPO.parent / "onnx-embed-diarization"
if OED_ROOT.is_dir() and str(OED_ROOT) not in sys.path:
    sys.path.insert(0, str(OED_ROOT))
sys.path.insert(0, str(REPO / "python"))

from sherpa_embed_asr.audio_io import read_wav, resample  # noqa: E402
from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer  # noqa: E402
from sherpa_embed_asr.der import parse_rttm  # noqa: E402
from sherpa_embed_asr.der_fair import score_fair  # noqa: E402
from sherpa_embed_asr.eval_common import apply_overrides, load_harness_config  # noqa: E402
from sherpa_embed_asr.meeting_eval import apply_relabel, cp_errors  # noqa: E402
from sherpa_embed_asr.pipeline import SimulateStreamingAsr  # noqa: E402

HOST_VOX = (
    REPO / "configs" / "calibration" / "sherpa-campp-zh-host-default.json"
)
VOX_CALIB = (
    OED_ROOT / "configs" / "calibration" / "sherpa-campp-zh-host-default.json"
)
CALIB_DEFAULT = HOST_VOX if HOST_VOX.is_file() else VOX_CALIB


def _rttm_at(
    ref: list[tuple[float, float, str]], t0: float, t1: float
) -> Optional[str]:
    """Reference speaker with the largest overlap of [t0, t1]."""
    best, ov = None, 0.0
    for a, b, spk in ref:
        o = min(b, t1) - max(a, t0)
        if o > ov:
            best, ov = spk, o
    return best


def _label_speaker(engine: SimulateStreamingAsr, t0: float, t1: float,
                   speaker_id: str) -> dict:
    """User label via oed ``label_segment`` (host PCM ``label_segment`` is
    a different method on the anonymous clusterer)."""
    dia = engine.diarizer
    if dia is None or not hasattr(dia, "reject_segment"):
        return {"relabel": [], "warning": "oed_unavailable"}
    result = dia.label_segment(t0, t1, speaker_id, speaker_id, "eval-on-miss")
    rows = list(result.get("relabel") or [])
    if rows:
        engine._emit_relabel(rows, final=False)  # noqa: SLF001
    return result


def _one(wav: Path, cfg, args: argparse.Namespace) -> dict[str, Any]:
    rttm = wav.with_suffix(".rttm")
    turns_path = wav.with_suffix(".json")
    ref = parse_rttm(rttm)
    ref_text = json.loads(turns_path.read_text(encoding="utf-8"))
    ref_all = "".join(t["text"] for t in ref_text)
    ref_spk: dict[str, str] = defaultdict(str)
    for t in ref_text:
        ref_spk[t["spk"]] += t["text"]

    store = Path(args.store_dir) / f"{wav.stem}.oed"
    store.parent.mkdir(parents=True, exist_ok=True)
    if store.exists():
        store.unlink()
    os.environ["OED_PROFILES"] = str(store)
    os.environ["OED_CALIBRATION"] = str(args.calibration)
    os.environ["OED_POLICY"] = args.policy

    engine = SimulateStreamingAsr(config=cfg)
    t_init = time.perf_counter()
    engine.init()
    init_wall = time.perf_counter() - t_init
    dia = engine.diarizer
    kind = type(dia).__name__ if dia is not None else None
    warnings = list(getattr(dia, "warnings", []) or [])
    if kind != "IdentifyingSpeakerClusterer":
        warnings.append(f"oed_not_attached:{kind}")

    audio, sr = read_wav(wav)
    if sr != cfg.sample_rate:
        audio = resample(audio, sr, cfg.sample_rate)
        sr = cfg.sample_rate
    dur = float(len(audio)) / float(sr)

    speaker_turns: list[tuple[float, float, str]] = []
    finals: list[dict] = []
    relabel: list = []
    labels: list[dict] = []
    named: set[str] = set()
    status_counts: dict[str, int] = defaultdict(int)

    def on_event(ev: dict) -> None:
        et = ev.get("type")
        if et == "speaker_relabel":
            if ev.get("final"):
                relabel[:] = list(ev.get("segments") or [])
            return
        if et == "final":
            finals.append(ev)
            st = str(ev.get("speaker_status") or "none")
            status_counts[st] += 1
            t0 = float(ev.get("speech_t0") or ev.get("t0") or 0.0)
            t1 = float(ev.get("speech_t1") or ev.get("t1") or 0.0)
            if (
                st != "identified"
                and (t1 - t0) >= args.min_sec
                and len(named) < args.budget
            ):
                who = _rttm_at(ref, t0, t1)
                if who and who not in named:
                    try:
                        result = _label_speaker(engine, t0, t1, who)
                    except Exception as exc:  # noqa: BLE001
                        result = {"relabel": [], "warning": str(exc)}
                    named.add(who)
                    labels.append(
                        {
                            "t0": t0,
                            "t1": t1,
                            "speaker": who,
                            "status_before": st,
                            "warning": result.get("warning"),
                            "n_relabel": len(result.get("relabel") or []),
                        }
                    )
        elif et in ("speaker", "overlap") and ev.get("spk_id"):
            speaker_turns.append(
                (
                    float(ev.get("t0") or 0.0),
                    float(ev.get("t1") or 0.0),
                    str(ev["spk_id"]),
                )
            )

    engine.on_event = on_event
    engine.reset()
    if dia is not None:
        engine.reset_diarization()
    t0 = time.perf_counter()
    chunk = 1600
    for i in range(0, len(audio), chunk):
        engine.push_pcm(audio[i : i + chunk])
    engine.flush()
    pipe_wall = time.perf_counter() - t0
    engine.close()

    hyp = speaker_turns or [
        (
            float(f.get("speech_t0") or f.get("t0") or 0.0),
            float(f.get("speech_t1") or f.get("t1") or 0.0),
            str(f.get("spk_id") or f.get("speaker") or "spk_0"),
        )
        for f in finals
    ]
    hyp_final = (
        [(a, b, apply_relabel(a, b, s, relabel)) for a, b, s in hyp]
        if relabel
        else list(hyp)
    )
    fair = score_fair(ref, hyp, audio, sr=int(sr)).to_dict()
    fair_final = score_fair(ref, hyp_final, audio, sr=int(sr)).to_dict()

    hyp_all = "".join(str(f.get("text") or "") for f in finals)
    cer = character_error_ops(ref_all, hyp_all)
    hyp_spk: dict[str, str] = defaultdict(str)
    rel_spk: dict[str, str] = defaultdict(str)
    for f in finals:
        text = str(f.get("text") or "")
        live = str(f.get("spk_id") or "?")
        hyp_spk[live] += text
        rel_spk[apply_relabel(
            float(f.get("speech_t0") or 0.0),
            float(f.get("speech_t1") or 0.0),
            live,
            relabel,
        )] += text
    ref_chars = len(normalize_for_cer(ref_all))
    cp_live = cp_errors(dict(ref_spk), dict(hyp_spk)) if ref_chars else 0
    cp_rel = cp_errors(dict(ref_spk), dict(rel_spk)) if ref_chars else 0

    rtf = pipe_wall / dur if dur > 0 else float("nan")
    return {
        "wav": str(wav),
        "diarizer": kind,
        "warnings": warnings,
        "n_labels": len(labels),
        "labeled_speakers": sorted(named),
        "labels": labels,
        "status_counts": dict(status_counts),
        "fair_der": float(fair.get("der", float("nan"))),
        "fair_der_final": float(fair_final.get("der", float("nan"))),
        "fair_final": fair_final,
        "rtf": rtf,
        "init_wall_sec": init_wall,
        "pipeline_wall_sec": pipe_wall,
        "audio_sec": dur,
        "cer": None if not ref_chars else cer.cer,
        "cpcer": None if not ref_chars else cp_live / ref_chars,
        "cpcer_relabel": None if not ref_chars else cp_rel / ref_chars,
        "hyp_speakers": fair_final.get("hypothesis_speakers"),
        "ref_speakers": fair_final.get("reference_speakers"),
        "der_pass": float(fair_final.get("der", 1.0)) < args.der_gate,
        "rtf_pass": rtf < args.rtf_gate,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default=str(REPO / ".cache" / "eval" / "ja_meet_gate"))
    ap.add_argument("--config", default="configs/asr_diarization_der.json")
    ap.add_argument("--provider", default="cpu")
    ap.add_argument("--budget", type=int, default=4,
                    help="max unique speakers to oracle-label (on_miss)")
    ap.add_argument("--min-sec", type=float, default=1.0)
    ap.add_argument("--policy", default="strict")
    ap.add_argument("--calibration", default=str(CALIB_DEFAULT))
    ap.add_argument("--der-gate", type=float, default=0.2)
    ap.add_argument("--rtf-gate", type=float, default=0.2)
    ap.add_argument(
        "--store-dir",
        default=str(REPO / ".cache" / "eval_gate" / "on_miss_stores"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(REPO / ".cache" / "eval_gate" / "phase20_on_miss"),
    )
    args = ap.parse_args()
    meet = Path(args.dir)
    wavs = sorted(meet.glob("meet*.wav"))
    if not wavs:
        print(f"no meet*.wav under {meet}", file=sys.stderr)
        return 2
    cfg = load_harness_config(args.config, REPO, resolve=False,
                              enable_diarization=True)
    cfg.provider = args.provider
    cfg.diarization_backend = "oed"
    cfg.emit_partials = False
    apply_overrides(cfg, [])
    cfg = cfg.resolve(REPO)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for wav in wavs:
        row = _one(wav, cfg, args)
        rows.append(row)
        (out_dir / f"{wav.stem}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"{wav.name}: fairDER={row['fair_der_final']:.4f} "
            f"({'pass' if row['der_pass'] else 'FAIL'}) "
            f"RTF={row['rtf']:.4f} "
            f"({'pass' if row['rtf_pass'] else 'FAIL'}) "
            f"labels={row['n_labels']} {row['labeled_speakers']} "
            f"cer={row['cer']:.3f} cpcer_rel={row['cpcer_relabel']:.3f} "
            f"dia={row['diarizer']}",
            flush=True,
        )
        if row["warnings"]:
            print("  warnings:", "; ".join(row["warnings"][:4]), flush=True)

    ders = [r["fair_der_final"] for r in rows]
    rtfs = [r["rtf"] for r in rows]
    summary = {
        "protocol": "on_miss_oracle",
        "backend": "oed",
        "config": args.config,
        "budget": args.budget,
        "min_sec": args.min_sec,
        "policy": args.policy,
        "calibration": args.calibration,
        "der_gate": args.der_gate,
        "rtf_gate": args.rtf_gate,
        "pass": all(r["der_pass"] and r["rtf_pass"] for r in rows),
        "mean_der": sum(ders) / len(ders),
        "max_der": max(ders),
        "mean_rtf": sum(rtfs) / len(rtfs),
        "max_rtf": max(rtfs),
        "mean_cer": sum(r["cer"] or 0 for r in rows) / len(rows),
        "mean_cpcer_relabel": sum(r["cpcer_relabel"] or 0 for r in rows)
        / len(rows),
        "mean_labels": sum(r["n_labels"] for r in rows) / len(rows),
        "rows": rows,
    }
    (out_dir / "gate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in (
        "pass", "mean_der", "max_der", "mean_rtf", "max_rtf",
        "mean_cer", "mean_cpcer_relabel", "mean_labels",
    )}, indent=2))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
