#!/usr/bin/env python3
"""Phase 20: oed recommended enrollment (2–6 s chunks, ≥20 s / 5 samples)
on a long 4-speaker tight-gap JVNV meeting (held-out enroll clips).

    python scripts/eval_enroll_reco_long.py
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OED_ROOT = REPO.parent / "onnx-embed-diarization"
if OED_ROOT.is_dir() and str(OED_ROOT) not in sys.path:
    sys.path.insert(0, str(OED_ROOT))
sys.path.insert(0, str(REPO / "python"))

from sherpa_embed_asr.audio_io import read_wav, resample  # noqa: E402
from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer  # noqa: E402
from sherpa_embed_asr.der import parse_rttm  # noqa: E402
from sherpa_embed_asr.der_eval import collect_hyp_turns  # noqa: E402
from sherpa_embed_asr.der_fair import score_fair  # noqa: E402
from sherpa_embed_asr.eval_common import load_harness_config  # noqa: E402
from sherpa_embed_asr.meeting_eval import apply_relabel, cp_errors  # noqa: E402
from sherpa_embed_asr.pipeline import SimulateStreamingAsr  # noqa: E402

SR = 16000
HOST_VOX = (
    REPO / "configs" / "calibration" / "sherpa-campp-zh-host-default.json"
)
VOX_CALIB = (
    OED_ROOT / "configs" / "calibration" / "sherpa-campp-zh-host-default.json"
)
CALIB = HOST_VOX if HOST_VOX.is_file() else VOX_CALIB
MANIFEST = REPO / ".cache" / "eval" / "jvnv" / "manifest.json"
OUT_MEET = REPO / ".cache" / "eval" / "ja_meet_long_hard"
OUT_DIR = REPO / ".cache" / "eval_gate" / "phase20_enroll_reco"
STORE = OUT_DIR / "enroll_reco.oed"
ENROLL_SEC = 30.0  # recommended 20 s + margin so 2–6 s cuts yield ≥5 samples


def _trim(a: np.ndarray) -> np.ndarray:
    e = np.convolve(a.astype(np.float64) ** 2, np.ones(160) / 160, "same")
    idx = np.where(e > 1e-5)[0]
    return a[max(0, idx[0] - 400) : idx[-1] + 400] if idx.size else a


def _load_clip(entry: dict, man_dir: Path) -> np.ndarray:
    wav = Path(entry["wav"])
    if not wav.is_absolute():
        for cand in (man_dir / wav, man_dir / "clips" / wav.name, wav):
            if cand.is_file():
                wav = cand
                break
    pcm, sr = read_wav(wav)
    if sr != SR:
        pcm = resample(pcm, sr, SR)
    return _trim(np.asarray(pcm, np.float32).reshape(-1))


def build_split(seed: int = 17) -> dict[str, Any]:
    """Hold out ≥30 s/speaker for enroll; rest → one 4-speaker tight-gap meeting."""
    man_dir = MANIFEST.parent
    clips = [
        m for m in json.loads(MANIFEST.read_text(encoding="utf-8"))
        if m.get("ok", True)
    ]
    rng = random.Random(seed)
    by: dict[str, list] = defaultdict(list)
    for m in clips:
        by[m["spk"]].append(m)
    enroll_meta: dict[str, list] = {}
    meet_clips: list[dict] = []
    enroll_pcm: dict[str, np.ndarray] = {}
    for spk, items in sorted(by.items()):
        rng.shuffle(items)
        acc: list[np.ndarray] = []
        used = []
        tot = 0.0
        rest = []
        for m in items:
            pcm = _load_clip(m, man_dir)
            dur = pcm.size / SR
            if tot < ENROLL_SEC:
                acc.append(pcm)
                used.append({"spk": spk, "dur": round(dur, 2), "text": m.get("text")})
                tot += dur
            else:
                rest.append((m, pcm))
        enroll_pcm[spk] = np.concatenate(acc) if acc else np.zeros(0, np.float32)
        enroll_meta[spk] = {
            "speech_sec": round(tot, 2),
            "n_clips": len(used),
            "clips": used,
        }
        meet_clips.extend(rest)
    rng.shuffle(meet_clips)
    # Prefer speaker changes (DER-hard overlapping turn-taking).
    ordered: list[tuple] = []
    pool = list(meet_clips)
    prev = None
    while pool:
        choices = [i for i, (m, _a) in enumerate(pool) if m["spk"] != prev] or list(
            range(len(pool))
        )
        i = choices[0]
        ordered.append(pool.pop(i))
        prev = ordered[-1][0]["spk"]
    pcm_parts = [np.zeros(int(0.5 * SR), np.float32)]
    t = 0.5
    turns = []
    for m, a in ordered:
        turns.append(
            {
                "start": round(t, 3),
                "end": round(t + a.size / SR, 3),
                "spk": m["spk"],
                "text": m.get("text", ""),
            }
        )
        pcm_parts.append(a)
        t += a.size / SR
        gap = rng.uniform(0.02, 0.1)
        pcm_parts.append(np.zeros(int(gap * SR), np.float32))
        t += int(gap * SR) / SR
    pcm_parts.append(np.zeros(SR, np.float32))
    x = np.concatenate(pcm_parts)
    OUT_MEET.mkdir(parents=True, exist_ok=True)
    wav = OUT_MEET / "meet_long.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    with open(OUT_MEET / "meet_long.rttm", "w", encoding="utf-8") as fh:
        for tr in turns:
            fh.write(
                f"SPEAKER meet_long 1 {tr['start']:.3f} "
                f"{tr['end'] - tr['start']:.3f} <NA> <NA> {tr['spk']} <NA> <NA>\n"
            )
    (OUT_MEET / "meet_long.json").write_text(
        json.dumps(turns, ensure_ascii=False, indent=0), encoding="utf-8"
    )
    meta = {
        "seed": seed,
        "gap": [0.02, 0.1],
        "enroll_target_sec": ENROLL_SEC,
        "enroll": enroll_meta,
        "meeting": {
            "wav": str(wav),
            "duration_sec": round(x.size / SR, 2),
            "n_turns": len(turns),
            "speakers": sorted({tr["spk"] for tr in turns}),
        },
    }
    (OUT_MEET / "split.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez(OUT_MEET / "enroll_pcm.npz", **enroll_pcm)
    return meta


def _misname_stats(
    hyp: list[tuple[float, float, str]],
    ref: list[tuple[float, float, str]],
    dia: Any,
) -> dict[str, float]:
    """Identified coverage and misname vs RTTM (speech-time fractions)."""
    speech = sum(max(0.0, b - a) for a, b, _ in ref)
    id_sec = 0.0
    mis_sec = 0.0
    info_fn = getattr(dia, "speaker_info", None)
    for t0, t1, spk in hyp:
        info = info_fn(t0, t1, spk) if info_fn else {}
        if (info or {}).get("speaker_status") != "identified":
            continue
        dur = max(0.0, t1 - t0)
        id_sec += dur
        ov: dict[str, float] = defaultdict(float)
        for a, b, rspk in ref:
            o = min(b, t1) - max(a, t0)
            if o > 0:
                ov[rspk] += o
        if ov and max(ov, key=ov.get) != spk:
            mis_sec += dur
    return {
        "speech_sec": round(speech, 3),
        "identified_sec": round(id_sec, 3),
        "misname_sec": round(mis_sec, 3),
        "identified_of_speech": round(id_sec / speech, 4) if speech else 0.0,
        "misname_of_speech": round(mis_sec / speech, 4) if speech else 0.0,
        "misname_when_identified": (
            round(mis_sec / id_sec, 4) if id_sec else 0.0
        ),
    }


def _engine(
    backend: str,
    profiles: str,
    config_path: str = "configs/asr_diarization_der.json",
    calibration: str | Path | None = None,
) -> SimulateStreamingAsr:
    os.environ["OED_CALIBRATION"] = str(calibration or CALIB)
    os.environ["OED_POLICY"] = "strict"
    if profiles:
        os.environ["OED_PROFILES"] = profiles
    else:
        os.environ.pop("OED_PROFILES", None)
    cfg = load_harness_config(
        config_path, REPO, resolve=False, enable_diarization=True,
    )
    cfg.provider = "cpu"
    cfg.diarization_backend = backend
    cfg.emit_partials = False
    cfg.diarization_expected_speakers = 4
    cfg = cfg.resolve(REPO)
    eng = SimulateStreamingAsr(config=cfg)
    eng.init()
    return eng


def enroll_recommended(enroll_pcm: dict[str, np.ndarray]) -> dict[str, Any]:
    """oed enroll(): energy-trim + 2–6 s cuts + quality gate."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if STORE.exists():
        STORE.unlink()
    os.environ["OED_PROFILES"] = str(STORE)
    eng = _engine("oed", str(STORE))
    dia = eng.diarizer
    if type(dia).__name__ != "IdentifyingSpeakerClusterer":
        raise RuntimeError(f"oed not attached: {type(dia).__name__}")
    st = dia.new_store()
    reports = {}
    for spk, pcm in sorted(enroll_pcm.items()):
        r = dia.enroll(st, spk, pcm, display_name=spk, consent_ref="eval-reco")
        prof = st.profiles[spk]
        active = [s for s in prof.samples if s.state == "active"]
        reports[spk] = {
            "speech_in_sec": round(pcm.size / SR, 2),
            "n_samples": len(prof.samples),
            "n_active": len(active),
            "active_sec": round(sum(s.duration for s in active), 2),
            "sample_durs": [round(s.duration, 2) for s in prof.samples],
            "profile_quality": r.get("profile_quality"),
            "collisions": r.get("collisions"),
            "warnings": r.get("warnings"),
        }
    dia.attach_store(st)
    dia.save_store(str(STORE))
    eng.close()
    return {"store": str(STORE), "speakers": reports, "warnings": list(dia.warnings)}


def run_file(
    backend: str,
    profiles: str,
    wav: Path,
    config_path: str = "configs/asr_diarization_der.json",
    calibration: str | Path | None = None,
) -> dict[str, Any]:
    ref = parse_rttm(wav.with_suffix(".rttm"))
    turns = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
    ref_all = "".join(t["text"] for t in turns)
    ref_spk: dict[str, str] = defaultdict(str)
    for t in turns:
        ref_spk[t["spk"]] += t["text"]
    eng = _engine(
        backend, profiles, config_path=config_path, calibration=calibration,
    )
    dia = eng.diarizer
    kind = type(dia).__name__ if dia is not None else None
    audio, sr = read_wav(wav)
    if sr != eng.config.sample_rate:
        audio = resample(audio, sr, eng.config.sample_rate)
        sr = eng.config.sample_rate
    dur = float(len(audio)) / float(sr)
    relabel: list = []
    status: dict[str, int] = defaultdict(int)
    t0 = time.perf_counter()
    hyp = collect_hyp_turns(eng, audio, sr, relabel)
    pipe = time.perf_counter() - t0
    hyp_final = (
        [(a, b, apply_relabel(a, b, s, relabel)) for a, b, s in hyp]
        if relabel else list(hyp)
    )
    fair = score_fair(ref, hyp, audio, sr=int(sr)).to_dict()
    fair_f = score_fair(ref, hyp_final, audio, sr=int(sr)).to_dict()
    # identified via speaker_info
    n_id = 0
    info_fn = getattr(dia, "speaker_info", None)
    if info_fn is not None:
        for a, b, s in hyp_final:
            inf = info_fn(a, b, s) or {}
            stt = inf.get("speaker_status") or "none"
            status[stt] += 1
            if stt == "identified":
                n_id += 1
    hyp_all = ""
    try:
        segs = getattr(eng.transcript, "segments", None)
        if segs is not None:
            hyp_all = "".join(str(getattr(s, "text", "") or "") for s in segs)
    except Exception:
        hyp_all = ""
    cer = character_error_ops(ref_all, hyp_all) if hyp_all else None
    ref_chars = len(normalize_for_cer(ref_all))
    id_stats = _misname_stats(hyp_final, ref, dia)
    eng.close()
    return {
        "backend": backend,
        "profiles": profiles or None,
        "calibration": str(calibration or CALIB),
        "diarizer": kind,
        "audio_sec": dur,
        "pipeline_wall_sec": pipe,
        "rtf": pipe / dur if dur else float("nan"),
        "fair_der": float(fair.get("der", float("nan"))),
        "fair_der_final": float(fair_f.get("der", float("nan"))),
        "fair_final": fair_f,
        "status_counts": dict(status),
        "n_identified": n_id,
        "n_hyp": len(hyp_final),
        "id_stats": id_stats,
        "cer": None if cer is None else cer.cer,
        "ref_chars": ref_chars,
        "hyp_speakers": fair_f.get("hypothesis_speakers"),
        "ref_speakers": fair_f.get("reference_speakers"),
        "warnings": list(getattr(dia, "warnings", []) or []),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    split_path = OUT_MEET / "split.json"
    if split_path.is_file() and (OUT_MEET / "meet_long.wav").is_file() and (
        OUT_MEET / "enroll_pcm.npz"
    ).is_file():
        print("reusing existing long meeting + enroll split…", flush=True)
        split = json.loads(split_path.read_text(encoding="utf-8"))
    else:
        print("building long tight-gap meeting + enroll split…", flush=True)
        split = build_split(seed=17)
    print(
        f"  meeting {split['meeting']['duration_sec']}s "
        f"{split['meeting']['n_turns']} turns "
        f"{split['meeting']['speakers']}",
        flush=True,
    )
    for spk, inf in split["enroll"].items():
        print(f"  enroll {spk}: {inf['speech_sec']}s / {inf['n_clips']} clips", flush=True)
    enroll_pcm = {k: v for k, v in np.load(OUT_MEET / "enroll_pcm.npz").items()}
    enroll_rep_path = OUT_DIR / "enroll_report.json"
    if STORE.is_file() and enroll_rep_path.is_file():
        print("reusing recommended enroll store…", flush=True)
        enroll_rep = json.loads(enroll_rep_path.read_text(encoding="utf-8"))
    else:
        print("recommended enroll (2–6 s, ≥20 s)…", flush=True)
        enroll_rep = enroll_recommended(enroll_pcm)
        enroll_rep_path.write_text(
            json.dumps(enroll_rep, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    print(json.dumps(enroll_rep["speakers"], ensure_ascii=False, indent=2), flush=True)
    wav = Path(split["meeting"]["wav"])
    print("cold host (no voiceprints)…", flush=True)
    cold = run_file("host", "", wav)
    print(
        f"  cold fairDER={cold['fair_der_final']:.4f} RTF={cold['rtf']:.4f} "
        f"spk={cold['hyp_speakers']}/{cold['ref_speakers']}",
        flush=True,
    )
    print("oed + recommended enroll…", flush=True)
    enrolled = run_file("oed", str(STORE), wav)
    print(
        f"  enroll fairDER={enrolled['fair_der_final']:.4f} RTF={enrolled['rtf']:.4f} "
        f"spk={enrolled['hyp_speakers']}/{enrolled['ref_speakers']} "
        f"identified={enrolled['n_identified']}/{enrolled['n_hyp']}",
        flush=True,
    )
    summary = {
        "protocol": "oed_recommended_enroll_2to6s_20s",
        "meeting": split["meeting"],
        "enroll_split": split["enroll"],
        "enroll_report": enroll_rep,
        "cold": cold,
        "enrolled": enrolled,
        "delta_der": enrolled["fair_der_final"] - cold["fair_der_final"],
        "delta_rtf": enrolled["rtf"] - cold["rtf"],
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps({
        "meeting_sec": split["meeting"]["duration_sec"],
        "n_turns": split["meeting"]["n_turns"],
        "cold_der": cold["fair_der_final"],
        "enrolled_der": enrolled["fair_der_final"],
        "delta_der": summary["delta_der"],
        "cold_rtf": cold["rtf"],
        "enrolled_rtf": enrolled["rtf"],
        "delta_rtf": summary["delta_rtf"],
        "identified_frac": (
            enrolled["n_identified"] / enrolled["n_hyp"] if enrolled["n_hyp"] else None
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
