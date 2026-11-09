#!/usr/bin/env python3
"""Phase 24 RTF probe: trunk + asr_unit + parallel_workers on JVNV gate."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MEET = REPO / ".cache" / "eval" / "ja_meet_gate"
OUT = REPO / ".cache" / "eval_gate" / "phase24_rtf_probe.json"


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


def _eval(label: str, over: dict, loaded: dict, by_n: dict) -> dict:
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
            asr_rtf = (st.get("asr_wall_sec") or 0) / dur
            dia_rtf = (st.get("diarization_wall_sec") or 0) / dur
            row = {
                "wav": wav.name,
                "audio_sec": dur,
                "wall_sec": got["wall_sec"],
                "rtf_e2e_file": got["wall_sec"] / dur,
                "fair_der": fair.der,
                "asr_rtf": asr_rtf,
                "dia_rtf": dia_rtf,
                "embed_calls": st.get("embed_calls"),
                "embed_cache_hits": st.get("embed_cache_hits"),
            }
            file_rows.append(row)
            print(
                f"  {wav.name} e2e={row['rtf_e2e_file']:.4f} "
                f"asr={asr_rtf:.4f} dia={dia_rtf:.4f} "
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
        "asr_rtf_w": sum(r["asr_rtf"] * r["audio_sec"] for r in file_rows)
        / audio,
        "dia_rtf_w": sum(r["dia_rtf"] * r["audio_sec"] for r in file_rows)
        / audio,
        "embed_calls": sum(r["embed_calls"] or 0 for r in file_rows),
        "embed_cache_hits": sum(r["embed_cache_hits"] or 0 for r in file_rows),
        "files": file_rows,
    }
    print(
        f"  >> der_w={out['fair_der_w']:.4f} rtf_w={out['rtf_w']:.4f} "
        f"max={out['rtf_max']:.4f} asr={out['asr_rtf_w']:.4f} "
        f"dia={out['dia_rtf_w']:.4f} hits={out['embed_cache_hits']}",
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
    variants = [
        ("pw1_host_piece", {
            "parallel_workers": 1,
            "asr_unit": "piece",
            "diarization_embed_backend": "host",
        }),
        ("pw3_host_piece", {
            "parallel_workers": 3,
            "asr_unit": "piece",
            "diarization_embed_backend": "host",
        }),
        ("pw3_trunk_piece", {
            "parallel_workers": 3,
            "asr_unit": "piece",
            "diarization_embed_backend": "trunk",
            "diarization_embed_trunk_share": True,
        }),
        ("pw3_trunk_segment", {
            "parallel_workers": 3,
            "asr_unit": "segment",
            "diarization_asr_parallel": True,
            "diarization_embed_backend": "trunk",
            "diarization_embed_trunk_share": True,
        }),
        ("pw1_trunk_segment", {
            "parallel_workers": 1,
            "asr_unit": "segment",
            "diarization_asr_parallel": True,
            "diarization_embed_backend": "trunk",
            "diarization_embed_trunk_share": True,
        }),
        ("pw3_trunk_seg_hop10", {
            "parallel_workers": 3,
            "asr_unit": "segment",
            "diarization_asr_parallel": True,
            "diarization_embed_backend": "trunk",
            "diarization_embed_trunk_share": True,
            "diarization_change_hop_sec": 1.0,
        }),
    ]
    for label, over in variants:
        rows.append(_eval(label, over, loaded, by_n))
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    best = min(rows, key=lambda r: (r["rtf_w"], r["fair_der_w"]))
    print("BEST_RTF", json.dumps({
        "label": best["label"],
        "rtf_w": best["rtf_w"],
        "rtf_max": best["rtf_max"],
        "fair_der_w": best["fair_der_w"],
        "asr_rtf_w": best["asr_rtf_w"],
        "dia_rtf_w": best["dia_rtf_w"],
    }, ensure_ascii=False), flush=True)
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
