#!/usr/bin/env python3
"""Verify Phase 24 defaults hit RTF_w < 0.2 (and preferably rtf_max < 0.2)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MEET = REPO / ".cache" / "eval" / "ja_meet_gate"
OUT = REPO / ".cache" / "eval_gate" / "phase24_verify.json"
BEST = REPO / ".cache" / "eval_gate" / "phase24_best.json"


def _speakers(rttm: Path) -> int:
    return len(
        {
            line.split()[7]
            for line in rttm.read_text(encoding="utf-8").splitlines()
            if len(line.split()) >= 8 and line.split()[0] == "SPEAKER"
        }
    )


def _run_file(eng, pcm) -> dict:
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
    return {
        "wall_sec": time.perf_counter() - t0,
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
        "files": file_rows,
    }
    print(
        f"  >> der_w={out['fair_der_w']:.4f} rtf_w={out['rtf_w']:.4f} "
        f"max={out['rtf_max']:.4f} all_lt_02={out['rtf_max'] < 0.2}",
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

    rows = []
    for label, over in [
        ("der_json_defaults", {}),
        ("trunk_share_fallback", {
            "diarization_embed_backend": "trunk",
            "diarization_embed_trunk_share": True,
        }),
        ("trunk_noshare", {
            "diarization_embed_backend": "trunk",
            "diarization_embed_trunk_share": False,
        }),
    ]:
        rows.append(_eval(label, over, loaded, by_n))
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # Prefer all files < 0.2, then DER, then RTF.
    def key(r: dict) -> tuple:
        return (
            0 if r["rtf_max"] < 0.2 else 1,
            0 if r["rtf_w"] < 0.2 else 1,
            r["fair_der_w"],
            r["rtf_w"],
        )

    best = min(rows, key=key)
    payload = {
        "label": best["label"],
        "fair_der_w": best["fair_der_w"],
        "rtf_w": best["rtf_w"],
        "rtf_max": best["rtf_max"],
        "overrides": {k: best[k] for k in best if k.startswith("diarization_") or k in ("asr_unit", "parallel_workers", "turn_commit_interval_sec")},
        "rtf_w_ok": best["rtf_w"] < 0.2,
        "rtf_max_ok": best["rtf_max"] < 0.2,
    }
    # Fill from der.json path when label is defaults
    if best["label"] == "der_json_defaults":
        payload["config"] = "configs/asr_diarization_der.json"
    print("BEST", json.dumps(payload, ensure_ascii=False), flush=True)
    BEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
