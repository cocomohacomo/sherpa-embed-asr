#!/usr/bin/env python3
"""Phase 24: recover fair DER under trunk+segment+pw3 (RTF already <0.2)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MEET = REPO / ".cache" / "eval" / "ja_meet_gate"
OUT = REPO / ".cache" / "eval_gate" / "phase24_trunk_der_sweep.json"
BEST = REPO / ".cache" / "eval_gate" / "phase24_best.json"

# Host Phase 23 best as reference for DER gate (+0.005).
HOST_DER = 0.0678
RTF_CAP = 0.20


def _speakers(rttm: Path) -> int:
    spks = {
        line.split()[7]
        for line in rttm.read_text(encoding="utf-8").splitlines()
        if len(line.split()) >= 8 and line.split()[0] == "SPEAKER"
    }
    return len(spks)


def _run_file(eng, pcm: np.ndarray) -> dict:
    speaker_turns: list = []
    final_turns: list = []
    relabel: list = []

    def on_event(ev: dict) -> None:
        et = ev.get("type")
        if et == "speaker_relabel" and ev.get("final"):
            relabel[:] = list(ev.get("segments") or [])
            return
        t0 = float(ev.get("t0") or 0.0)
        t1 = float(ev.get("t1") or 0.0)
        if et == "overlap" and not ev.get("spk_id"):
            return
        if et in ("speaker", "overlap"):
            speaker_turns.append((t0, t1, str(ev.get("spk_id") or "spk_0")))
        elif et == "final":
            final_turns.append(
                (t0, t1, str(ev.get("spk_id") or ev.get("speaker") or "spk_0"))
            )

    eng.on_event = on_event
    eng.reset()
    if eng.diarizer is not None:
        eng.reset_diarization()
    t0 = time.perf_counter()
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i : i + 1600])
    eng.flush()
    wall = time.perf_counter() - t0
    return {
        "wall_sec": wall,
        "speaker_turns": speaker_turns,
        "final_turns": final_turns,
        "relabel": relabel,
    }


def _eval(label: str, over: dict, loaded: dict, by_n: dict) -> dict:
    from sherpa_embed_asr.der_fair import score_fair
    from sherpa_embed_asr.meeting_eval import apply_relabel
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    print(f"=== {label} ===", flush=True)
    file_rows = []
    base = {
        "parallel_workers": 3,
        "asr_unit": "segment",
        "diarization_asr_parallel": True,
        "diarization_embed_backend": "trunk",
        "diarization_embed_trunk_share": True,
        "diarization_embed_cache": True,
        "emit_partials": False,
        "provider": "cpu",
    }
    for nspk, group in sorted(by_n.items()):
        cfg = AsrHarnessConfig.from_json(
            REPO / "configs" / "asr_diarization_der.json"
        )
        for k, v in {**base, **over}.items():
            setattr(cfg, k, v)
        cfg.diarization_expected_speakers = nspk
        cfg = cfg.resolve(REPO)
        eng = NativeStreamingAsr(cfg, on_event=lambda _e: None, root=REPO)
        eng.init()
        for wav in group:
            pcm, ref, _n, dur = loaded[wav.name]
            got = _run_file(eng, pcm)
            hyp = got["speaker_turns"] or got["final_turns"]
            rel = got["relabel"]
            hyp_f = (
                [(a, b, apply_relabel(a, b, s, rel)) for a, b, s in hyp]
                if rel
                else list(hyp)
            )
            fair = score_fair(ref, hyp_f, pcm, sr=16000)
            row = {
                "wav": wav.name,
                "audio_sec": dur,
                "wall_sec": got["wall_sec"],
                "rtf_e2e_file": got["wall_sec"] / dur,
                "fair_der": fair.der,
            }
            file_rows.append(row)
            print(
                f"  {wav.name} rtf={row['rtf_e2e_file']:.4f} der={fair.der:.4f}",
                flush=True,
            )
        eng.close()
    audio = sum(r["audio_sec"] for r in file_rows)
    out = {
        "label": label,
        **over,
        "fair_der_w": sum(r["fair_der"] * r["audio_sec"] for r in file_rows)
        / audio,
        "rtf_w": sum(r["wall_sec"] for r in file_rows) / audio,
        "rtf_max": max(r["rtf_e2e_file"] for r in file_rows),
        "der_max": max(r["fair_der"] for r in file_rows),
        "files": file_rows,
    }
    print(
        f"  >> der_w={out['fair_der_w']:.4f} rtf_w={out['rtf_w']:.4f} "
        f"max={out['rtf_max']:.4f}",
        flush=True,
    )
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.der import parse_rttm

    wavs = sorted(MEET.glob("meet*.wav"))
    loaded = {}
    for wav in wavs:
        pcm, sr = read_wav(wav)
        loaded[wav.name] = (
            pcm,
            parse_rttm(wav.with_suffix(".rttm")),
            _speakers(wav.with_suffix(".rttm")),
            len(pcm) / sr,
        )
    by_n: dict[int, list[Path]] = {}
    for wav in wavs:
        by_n.setdefault(loaded[wav.name][2], []).append(wav)

    rows: list[dict] = []
    # change first (meet00 was the trunk DER killer at 0.45)
    for chg in (0.35, 0.38, 0.40, 0.42, 0.45, 0.48):
        r = _eval(
            f"chg_{chg:.2f}",
            {
                "diarization_change_threshold": chg,
                "diarization_relabel_absorb_share": 0.12,
            },
            loaded,
            by_n,
        )
        rows.append(r)
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # pick best change under RTF cap, prefer DER then RTF
    cand = [r for r in rows if r["rtf_w"] < RTF_CAP and r["rtf_max"] < RTF_CAP + 0.02]
    if not cand:
        cand = list(rows)
    best_chg_row = min(cand, key=lambda r: (r["fair_der_w"], r["rtf_w"]))
    best_chg = best_chg_row["diarization_change_threshold"]
    print(f"stageB → change={best_chg}", flush=True)

    for absorb in (0.05, 0.08, 0.12, 0.15, 0.20):
        if absorb == 0.12:
            continue  # already measured with best_chg
        r = _eval(
            f"abs_{absorb:.2f}",
            {
                "diarization_change_threshold": best_chg,
                "diarization_relabel_absorb_share": absorb,
            },
            loaded,
            by_n,
        )
        rows.append(r)
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = [
        r
        for r in rows
        if r["rtf_w"] < RTF_CAP
        and r["rtf_max"] < RTF_CAP + 0.02
        and r["fair_der_w"] <= HOST_DER + 0.005
    ]
    pool = ok if ok else [
        r for r in rows if r["rtf_w"] < RTF_CAP and r["rtf_max"] < RTF_CAP + 0.02
    ]
    if not pool:
        pool = rows
    best = min(pool, key=lambda r: (r["fair_der_w"], r["rtf_w"]))
    payload = {
        "parallel_workers": 3,
        "asr_unit": "segment",
        "diarization_asr_parallel": True,
        "diarization_embed_backend": "trunk",
        "diarization_embed_trunk_share": True,
        "diarization_embed_cache": True,
        "diarization_change_threshold": best["diarization_change_threshold"],
        "diarization_relabel_absorb_share": best[
            "diarization_relabel_absorb_share"
        ],
        "fair_der_w": best["fair_der_w"],
        "rtf_w": best["rtf_w"],
        "rtf_max": best["rtf_max"],
        "label": best["label"],
        "der_gate_ok": best["fair_der_w"] <= HOST_DER + 0.005,
        "host_der_ref": HOST_DER,
    }
    print("BEST", json.dumps(payload, ensure_ascii=False), flush=True)
    BEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raise SystemExit(main())
