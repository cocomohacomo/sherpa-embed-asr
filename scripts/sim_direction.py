#!/usr/bin/env python3
"""Does the direction of a voice help? Two-microphone arrays (docs/MULTICHANNEL_PLAN.md §3).

Same meetings as scripts/sim_multichannel.py (3 speakers, 40% overlapping
turns), but ONE device with two microphones --spacing m apart in a room;
the speakers sit 1-1.5 m away at well separated angles. Each microphone
hears every speaker with its own propagation delay, an independent diffuse
reverberation tail (RT60 0.3 s) and noise.

  cam      microphone 1, the engine's speaker diarization (CAM++)      [today]
  tdoa     microphone 1 transcribed without diarization; each final is
           labelled by its time difference of arrival (GCC-PHAT over the
           final's span), clustered into the true number of speakers
           (oracle count: the most favourable case for direction)
  bf       delay-and-sum toward each speaker's direction (oracle), then the
           channel gate of sim_multichannel (gate_sig) on the beams

Speaker-attributed CER, DER (no collar), and how far the speakers' delays
are apart compared with their spread.

    python scripts/sim_direction.py --meetings 6 --spacings 0.1,0.3,1.0
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "python"))
import sim_multichannel as mc  # noqa: E402

SR = 16000
C = 343.0


def frac_delay(x: np.ndarray, d: float) -> np.ndarray:
    """x delayed by d samples (fractional, FFT)."""
    n = len(x)
    f = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * f * d), n)


def array_signals(spks, tracks, spacing: float, seed: int):
    rng = np.random.default_rng(seed + 3)
    T = len(next(iter(tracks.values())))
    mics = np.array([[-spacing / 2, 0.0], [spacing / 2, 0.0]])
    angles = np.deg2rad(np.linspace(30, 150, len(spks)) + rng.uniform(-10, 10, len(spks)))
    pos = {s: np.array([np.cos(a), np.sin(a)]) * rng.uniform(1.0, 1.5) for s, a in zip(spks, angles)}
    out = [np.zeros(T) for _ in mics]
    true_lag = {}
    for s in spks:
        d = [np.linalg.norm(pos[s] - m) / C * SR for m in mics]
        true_lag[s] = d[1] - d[0]
        for i in range(2):
            direct = frac_delay(tracks[s], d[i]) / max(1.0, np.linalg.norm(pos[s] - mics[i]))
            tail = np.convolve(tracks[s], mc.rir(rng, 0.3, 0.3), "full")[:T]
            tail -= tracks[s]  # independent diffuse part only (direct removed)
            out[i] += direct + 0.6 * tail / max(1.0, np.linalg.norm(pos[s] - mics[i]))
    for i in range(2):
        out[i] += mc.room_noise(rng, T, mc.NOISE_DB)
    return [o.astype(np.float32) for o in out], true_lag, pos, mics


def gcc_phat(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[float, float]:
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    R = A * np.conj(B)
    cc = np.fft.irfft(R / (np.abs(R) + 1e-12), n * 4)  # 4x interpolation
    cc = np.concatenate((cc[-max_lag * 4:], cc[: max_lag * 4 + 1]))
    k = int(np.argmax(cc))
    return (k - max_lag * 4) / 4.0, float(cc[k] / (np.mean(np.abs(cc)) + 1e-12))


def kmeans1d(x: np.ndarray, k: int, iters: int = 50) -> np.ndarray:
    c = np.quantile(x, np.linspace(0.1, 0.9, k))
    for _ in range(iters):
        lab = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
        c = np.array([x[lab == j].mean() if np.any(lab == j) else c[j] for j in range(k)])
    return lab


def job(args) -> list[dict]:
    seed, spacing, noise = args
    mc.NOISE_DB = noise
    from sherpa_embed_asr.meeting_eval import apply_relabel

    clips = mc.load_clips()
    spks, turns, tracks = mc.make_meeting(seed, clips, 3, 0.4, 1.5)
    ref = [{k: v for k, v in t.items() if k != "x"} for t in turns]
    x, true_lag, pos, mics = array_signals(spks, tracks, spacing, seed)
    T = len(x[0])
    rows = []
    # today: one microphone, CAM++ diarization
    f, ht, rel = mc.run_engine(x[0], True)
    fs = [(e, apply_relabel(e["speech_t0"], e["speech_t1"], e.get("spk_id") or "?", rel)) for e in f]
    hyp = [(a, b, apply_relabel(a, b, k, rel)) for a, b, k in ht]
    rows.append({"method": "cam", "spacing": spacing, **mc.score(ref, fs, hyp, T / SR)})
    # input_mode=mix today: the two microphones' mean
    f, ht, rel = mc.run_engine(((x[0] + x[1]) * 0.5).astype(np.float32), True)
    fs = [(e, apply_relabel(e["speech_t0"], e["speech_t1"], e.get("spk_id") or "?", rel)) for e in f]
    hyp = [(a, b, apply_relabel(a, b, k, rel)) for a, b, k in ht]
    rows.append({"method": "mean", "spacing": spacing, **mc.score(ref, fs, hyp, T / SR)})
    if os.environ.get("SIM_ONLY_MIX"):
        return rows
    # direction only (oracle speaker count)
    f, _, _ = mc.run_engine(x[0], False)
    max_lag = int(np.ceil(spacing / C * SR)) + 2
    lags = []
    for e in f:
        a, b = int(e["speech_t0"] * SR), int(e["speech_t1"] * SR)
        lags.append(gcc_phat(x[1][a:b].astype(np.float64), x[0][a:b].astype(np.float64), max_lag)[0])
    lags = np.array(lags) if lags else np.zeros(0)
    lab = kmeans1d(lags, len(spks)) if len(lags) >= len(spks) else np.zeros(len(lags), dtype=int)
    fs = [(e, f"dir{int(lab[i])}") for i, e in enumerate(f)]
    rows.append({"method": "tdoa", "spacing": spacing,
                 **mc.score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
    # delay-and-sum toward each speaker (oracle directions) + channel gate
    beams = []
    for s in spks:
        lag = true_lag[s]
        beams.append(((x[0].astype(np.float64) + frac_delay(x[1].astype(np.float64), -lag)) / 2).astype(np.float32))
    bdb = np.stack([mc.frame_db(bm) for bm in beams])
    fs = []
    for k, s in enumerate(spks):
        g = mc.gate_signal(beams[k], mc.dominance(bdb, k, 3.0))
        ff, _, _ = mc.run_engine(g, False)
        fs += [(e, s) for e in ff]
    r = mc.score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)
    # beam selectivity: how much louder a speaker is in their own beam than in the others
    own = np.stack([mc.frame_db(t.astype(np.float32)) for t in tracks.values()])
    sel = []
    for k in range(len(spks)):
        alone = (own[k] > -45) & (np.delete(own, k, axis=0).max(axis=0) < -60)
        if alone.any():
            sel.append(float(np.median(bdb[k, alone] - np.delete(bdb, k, axis=0)[:, alone].max(axis=0))))
    r["beam_db"] = float(np.mean(sel)) if sel else float("nan")
    rows.append({"method": "bf", "spacing": spacing, **r})
    lag_vals = np.array(list(true_lag.values()))
    rows[-1]["lag_gap"] = float(np.min(np.diff(np.sort(lag_vals))))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meetings", type=int, default=6)
    ap.add_argument("--spacings", default="0.1,0.3,1.0")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--noise-db", type=float, default=-65.0)
    ap.add_argument("--out", type=Path, default=REPO / ".cache/eval_gate/direction.json")
    a = ap.parse_args()
    sp = [float(v) for v in a.spacings.split(",")]
    jobs = [(1000 + i, s, a.noise_db) for i in range(a.meetings) for s in sp]
    rows: list[dict] = []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(job, jobs):
            rows += r
    a.out.write_text(json.dumps(rows, indent=0), encoding="utf-8")
    print(f"{'spacing':>7} {'method':6} {'cpCER':>7} {'overlap CER':>11} {'DER':>6} {'beam dB':>8} {'min lag gap (samples)':>22}")
    for s in sp:
        for m in ("cam", "mean", "tdoa", "bf"):
            R = [r for r in rows if r["method"] == m and r["spacing"] == s]
            ch = sum(r["chars"] for r in R)
            oc = sum(r["ov_chars"] for r in R) or 1
            sec = sum(r["ref_sec"] for r in R)
            extra = ""
            if m == "bf":
                extra = f"{np.nanmean([r['beam_db'] for r in R]):8.1f} {np.mean([r['lag_gap'] for r in R]):22.2f}"
            print(f"{s:7g} {m:6} {100 * sum(r['cp_err'] for r in R) / ch:6.2f}% {100 * sum(r['ov_err'] for r in R) / oc:10.2f}% "
                  f"{sum(r['der'] * r['ref_sec'] for r in R) / sec:6.3f} {extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
