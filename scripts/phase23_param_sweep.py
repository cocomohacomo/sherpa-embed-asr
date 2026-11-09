#!/usr/bin/env python3
"""Phase 23 staged sweep on JVNV gate (native). Low fair DER, then RTF."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MEET = REPO / ".cache" / "eval" / "ja_meet_gate"
OUT = REPO / ".cache" / "eval_gate" / "phase23_sweep.json"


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
    text = eng._read_text(eng._lib.asr_engine_stats_json)  # noqa: SLF001
    return {
        "wall_sec": wall,
        "speaker_turns": speaker_turns,
        "final_turns": final_turns,
        "relabel": relabel,
        "stats": json.loads(text) if text else {},
    }


def _eval_cfg(label: str, over: dict, loaded: dict, by_n: dict) -> dict:
    from sherpa_embed_asr.der_fair import score_fair
    from sherpa_embed_asr.meeting_eval import apply_relabel
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    print(f"=== {label} ===", flush=True)
    file_rows = []
    for nspk, group in sorted(by_n.items()):
        cfg = AsrHarnessConfig.from_json(
            REPO / "configs" / "asr_diarization_der.json"
        )
        cfg.parallel_workers = 1
        cfg.emit_partials = False
        cfg.provider = "cpu"
        cfg.diarization_expected_speakers = nspk
        for k, v in over.items():
            setattr(cfg, k, v)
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
            st = got["stats"]
            row = {
                "wav": wav.name,
                "audio_sec": dur,
                "wall_sec": got["wall_sec"],
                "rtf_e2e_file": got["wall_sec"] / dur,
                "fair_der": fair.der,
                "embed_calls": st.get("embed_calls"),
                "embed_cache_hits": st.get("embed_cache_hits"),
            }
            file_rows.append(row)
            print(
                f"  {wav.name} rtf={row['rtf_e2e_file']:.4f} "
                f"der={fair.der:.4f} "
                f"emb={st.get('embed_calls')}/{st.get('embed_cache_hits')}",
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
        "embed_calls": sum(r["embed_calls"] or 0 for r in file_rows),
        "embed_cache_hits": sum(r["embed_cache_hits"] or 0 for r in file_rows),
        "files": file_rows,
    }
    print(
        f"  >> der_w={out['fair_der_w']:.4f} rtf_w={out['rtf_w']:.4f} "
        f"hits={out['embed_cache_hits']}",
        flush=True,
    )
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.der import parse_rttm

    wavs = sorted(MEET.glob("meet*.wav"))
    if not wavs:
        print("no meetings", file=sys.stderr)
        return 2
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

    def add(label: str, over: dict) -> dict:
        r = _eval_cfg(label, over, loaded, by_n)
        rows.append(r)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return r

    # Stage A: cache on/off (host, der profile knobs)
    base_knobs = {
        "diarization_change_threshold": 0.40,
        "diarization_relabel_absorb_share": 0.08,
        "diarization_embed_backend": "host",
    }
    a_on = add("A_cache_on", {**base_knobs, "diarization_embed_cache": True})
    a_off = add("A_cache_off", {**base_knobs, "diarization_embed_cache": False})
    use_cache = a_on["rtf_w"] <= a_off["rtf_w"] + 0.005 and (
        a_on["embed_cache_hits"] > 0 or a_on["rtf_w"] <= a_off["rtf_w"]
    )
    # Prefer ON when RTF within +0.005 and hits>0; else faster of the two
    if a_on["embed_cache_hits"] > 0 and a_on["rtf_w"] <= a_off["rtf_w"] + 0.005:
        best_cache = True
        best_rtf = a_on["rtf_w"]
        best_der = a_on["fair_der_w"]
    elif a_off["rtf_w"] < a_on["rtf_w"]:
        best_cache = False
        best_rtf = a_off["rtf_w"]
        best_der = a_off["fair_der_w"]
    else:
        best_cache = True
        best_rtf = a_on["rtf_w"]
        best_der = a_on["fair_der_w"]
    print(f"stageA → cache={best_cache}", flush=True)

    # Stage B: change_threshold
    best_chg = 0.40
    for chg in (0.35, 0.38, 0.42, 0.45):
        r = add(
            f"B_chg_{chg:.2f}",
            {
                "diarization_change_threshold": chg,
                "diarization_relabel_absorb_share": 0.08,
                "diarization_embed_backend": "host",
                "diarization_embed_cache": best_cache,
            },
        )
        if r["fair_der_w"] <= best_der + 0.005 and (
            r["fair_der_w"] < best_der - 1e-6
            or (
                abs(r["fair_der_w"] - best_der) <= 1e-6
                and r["rtf_w"] < best_rtf
            )
            or (
                r["fair_der_w"] <= best_der + 0.005
                and r["rtf_w"] + 0.01 < best_rtf
                and r["fair_der_w"] <= best_der + 0.002
            )
        ):
            # Accept if DER better, or equal DER with better RTF, or small DER
            # trade for clear RTF win
            if r["fair_der_w"] < best_der - 1e-6 or r["rtf_w"] < best_rtf:
                best_chg = chg
                best_der = r["fair_der_w"]
                best_rtf = r["rtf_w"]
    # Also consider baseline chg=0.40 already measured as A_*
    print(f"stageB → change_threshold={best_chg}", flush=True)

    # Stage C: absorb
    best_abs = 0.08
    for absorb in (0.05, 0.12, 0.15):
        r = add(
            f"C_abs_{absorb:.2f}",
            {
                "diarization_change_threshold": best_chg,
                "diarization_relabel_absorb_share": absorb,
                "diarization_embed_backend": "host",
                "diarization_embed_cache": best_cache,
            },
        )
        if r["fair_der_w"] <= best_der + 0.005 and r["fair_der_w"] <= best_der + 1e-9:
            if r["fair_der_w"] < best_der - 1e-6 or r["rtf_w"] < best_rtf:
                best_abs = absorb
                best_der = r["fair_der_w"]
                best_rtf = r["rtf_w"]
        elif r["fair_der_w"] < best_der - 0.002:
            best_abs = absorb
            best_der = r["fair_der_w"]
            best_rtf = r["rtf_w"]
    print(f"stageC → absorb={best_abs}", flush=True)

    # Stage D: trunk
    r_trunk = add(
        "D_trunk",
        {
            "diarization_change_threshold": best_chg,
            "diarization_relabel_absorb_share": best_abs,
            "diarization_embed_backend": "trunk",
            "diarization_embed_cache": best_cache,
        },
    )
    use_trunk = (
        r_trunk["fair_der_w"] <= best_der + 0.005
        and r_trunk["rtf_w"] < best_rtf - 0.01
    )
    if use_trunk:
        best_der = r_trunk["fair_der_w"]
        best_rtf = r_trunk["rtf_w"]
    backend = "trunk" if use_trunk else "host"
    print(f"stageD → backend={backend}", flush=True)

    best = {
        "diarization_change_threshold": best_chg,
        "diarization_relabel_absorb_share": best_abs,
        "diarization_embed_backend": backend,
        "diarization_embed_cache": best_cache,
        "fair_der_w": best_der,
        "rtf_w": best_rtf,
    }
    print("BEST", json.dumps(best, ensure_ascii=False), flush=True)
    (OUT.parent / "phase23_best.json").write_text(
        json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
