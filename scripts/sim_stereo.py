#!/usr/bin/env python3
"""Two microphones a few centimetres apart (laptop, phone, IC recorder):
can blind source separation raise the per-speaker CER over today's mix?

Room: image-source shoebox (5 x 4 x 2.8 m, RT60 0.3 s), fractional delays
(at 16 kHz one sample is 2.1 cm, so a 2 cm pair is under a sample apart);
background noise with the diffuse-field coherence of the pair
(sinc(2 pi f d / c)): close microphones hear nearly the same low-frequency
noise. Three speakers seated 0.8-1.5 m away, 40 % of the turns overlapping
(sim_multichannel.make_meeting).

Methods
  mix      today: the two microphones' mean, speaker diarization (CAM++)
  iva_sep  online AuxIVA (2 x 2, forgetting factor, natural-gradient free IP
           updates) -> two outputs -> the library's input_mode=separate with
           channel_diarization=1 (the gate keeps each output to what stands
           out in it; speakers by voice, so output swaps do not matter)
  iva_mix  the AuxIVA outputs, then mix (control: does separation alone help?)
  iva_sep_noxtc  iva_sep without the cross-talk canceller (built for a microphone per speaker)
  native_array / native_auto  the library: input_mode=array (C++ AuxIVA) / auto
  oracle   each speaker alone at microphone 1 (ceiling)

Also prints the separation (SIR gain, dB) on overlapped frames: the demixing
filters applied to each speaker's own image.

  python scripts/sim_stereo.py --spacings 0.02,0.05,0.1 --meetings 6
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
ROOM = np.array([5.0, 4.0, 2.8])


# ------------------------------------------------------------------ room ----
def rir_ism(src: np.ndarray, mic: np.ndarray, rt60: float = 0.3, length: float = 0.35) -> np.ndarray:
    """Image-source RIR with fractional delays (windowed sinc, 33 taps)."""
    V = np.prod(ROOM)
    S = 2 * (ROOM[0] * ROOM[1] + ROOM[0] * ROOM[2] + ROOM[1] * ROOM[2])
    alpha = min(0.99, 0.161 * V / (S * rt60))
    beta = np.sqrt(1 - alpha)
    n_len = int(length * SR)
    order = int(np.ceil(C * length / (2 * ROOM.min()))) + 1
    r = np.arange(-order, order + 1)
    h = np.zeros(n_len + 40)
    for qx in (0, 1):
        for qy in (0, 1):
            for qz in (0, 1):
                ix, iy, iz = np.meshgrid(r, r, r, indexing="ij")
                px = (1 - 2 * qx) * src[0] + 2 * ix * ROOM[0]
                py = (1 - 2 * qy) * src[1] + 2 * iy * ROOM[1]
                pz = (1 - 2 * qz) * src[2] + 2 * iz * ROOM[2]
                d = np.sqrt((px - mic[0]) ** 2 + (py - mic[1]) ** 2 + (pz - mic[2]) ** 2).ravel()
                refl = (np.abs(2 * ix - qx) + np.abs(2 * iy - qy) + np.abs(2 * iz - qz)).ravel()
                t = d / C * SR
                keep = t < n_len
                t, d, refl = t[keep], d[keep], refl[keep]
                amp = beta ** refl / (4 * np.pi * np.maximum(d, 0.1))
                base = np.floor(t).astype(int)
                frac = t - base
                for k in range(-16, 17):
                    w = np.sinc(k - frac) * (0.5 + 0.5 * np.cos(np.pi * (k - frac) / 17))
                    idx = base + k + 20
                    ok = (idx >= 0) & (idx < h.size)
                    np.add.at(h, idx[ok], amp[ok] * w[ok])
    return h


def diffuse_noise(rng: np.random.Generator, T: int, d: float, level_db: float) -> np.ndarray:
    """Two channels of pink-ish noise with the diffuse coherence of spacing d."""
    a = mc.room_noise(rng, T, 0.0)
    b = mc.room_noise(rng, T, 0.0)
    A, B = np.fft.rfft(a), np.fft.rfft(b)
    f = np.fft.rfftfreq(T, 1 / SR)
    g = np.sinc(2 * f * d / C)
    n1 = np.fft.irfft(A, T)
    n2 = np.fft.irfft(g * A + np.sqrt(np.maximum(0.0, 1 - g ** 2)) * B, T)
    s = 10 ** (level_db / 20)
    return np.stack([n1 / np.sqrt(np.mean(n1 ** 2)) * s, n2 / np.sqrt(np.mean(n2 ** 2)) * s])


def scene(spks, tracks, spacing: float, seed: int, noise_db: float):
    rng = np.random.default_rng(seed + 5)
    T = len(next(iter(tracks.values())))
    center = np.array([2.4, 2.1, 0.8])
    mics = [center - [spacing / 2, 0, 0], center + [spacing / 2, 0, 0]]
    # seats around the table, at least 40 degrees apart
    while True:
        ang = rng.uniform(0, 2 * np.pi, len(spks))
        diffs = np.abs((ang[:, None] - ang[None, :] + np.pi) % (2 * np.pi) - np.pi)[np.triu_indices(len(spks), 1)]
        if diffs.min() > np.deg2rad(40):
            break
    images = {}
    for s, a in zip(spks, ang):
        pos = center + np.array([np.cos(a), np.sin(a), 0.0]) * rng.uniform(0.8, 1.5) + [0, 0, rng.uniform(0.35, 0.5)]
        img = np.stack([np.convolve(tracks[s], rir_ism(pos, m), "full")[:T] for m in mics])
        # the voice's level at microphone 1 as spoken (the meeting's levels), both microphones alike
        images[s] = img * np.sqrt(np.sum(tracks[s] ** 2) / (np.sum(img[0] ** 2) + 1e-12))
    x = sum(images.values()) + diffuse_noise(rng, T, spacing, noise_db)
    return x.astype(np.float32), images


# ------------------------------------------------------------ separation ----
def stft(x: np.ndarray, n: int = 1024, hop: int = 256) -> np.ndarray:
    w = np.hanning(n + 1)[:-1]
    frames = 1 + (x.shape[-1] - n) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(frames)[:, None]
    return np.fft.rfft(x[..., idx] * w, axis=-1)  # (..., T, F)


def istft(X: np.ndarray, T: int, n: int = 1024, hop: int = 256) -> np.ndarray:
    w = np.hanning(n + 1)[:-1]
    frames = X.shape[-2]
    y = np.zeros(X.shape[:-2] + (T,))
    norm = np.zeros(T)
    fr = np.fft.irfft(X, n, axis=-1) * w
    for t in range(frames):
        a = t * hop
        if a + n > T:
            break
        y[..., a: a + n] += fr[..., t, :]
        norm[a: a + n] += w ** 2
    return y / np.maximum(norm, 1e-8)


def online_auxiva(X: np.ndarray, forget: float = 0.99, iters: int = 2) -> np.ndarray:
    """X: (M=2, T, F). Returns demixing W(t): (T, F, 2, 2) with projection back
    to microphone 1 applied (scale ambiguity removed). Causal (live-capable)."""
    M, T, F = X.shape
    W = np.tile(np.eye(2, dtype=complex), (F, 1, 1))
    V = np.tile(np.eye(2, dtype=complex)[None] * 1e-6, (2, F, 1, 1))  # (k, F, 2, 2)
    out = np.zeros((T, F, 2, 2), complex)
    eye = np.eye(2)
    for t in range(T):
        x = X[:, t, :].T  # (F, 2)
        xx = x[:, :, None] * x[:, None, :].conj()  # (F, 2, 2)
        for _ in range(iters):
            y = np.einsum("fkm,fm->fk", W, x)
            r = np.sqrt(np.sum(np.abs(y) ** 2, axis=0)) + 1e-6  # (2,)
            for k in range(2):
                Vk = forget * V[k] + (1 - forget) * xx / r[k]
                WV = W @ Vk
                wk = np.linalg.solve(WV + 1e-9 * eye, np.broadcast_to(eye[k], (F, 2))[..., None])[..., 0]
                den = np.sqrt(np.real(np.einsum("fi,fij,fj->f", wk.conj(), Vk, wk))) + 1e-12
                W[:, k, :] = (wk / den[:, None]).conj()
                if _ == iters - 1:
                    V[k] = Vk
        A = np.linalg.inv(W + 1e-9 * eye)  # projection back: scale each output to its image at mic 1
        out[t] = A[:, 0, :][:, :, None] * W
    return out


def apply(Wt: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.einsum("tfkm,mtf->ktf", Wt, X)


# ---------------------------------------------------------------- engine ----
AUTO_MODE = [""]


def run_channels(chs: np.ndarray, options: str, diar: bool) -> list[dict]:
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / ("configs/asr_diarization.json" if diar else "configs/asr_default.json")).resolve(REPO)
    cfg.emit_partials = False
    finals: list[dict] = []
    relabel: list = []

    def on(ev):
        if ev.get("type") == "final" and ev.get("text"):
            finals.append(ev)
        elif ev.get("type") == "speaker_relabel" and ev.get("final"):
            relabel[:] = ev["segments"]

    eng = NativeStreamingAsr(cfg, on_event=on, seibunka=False, correction=False, native_options=options)
    eng.init()
    x = np.ascontiguousarray(chs.T.astype(np.float32))
    try:
        for i in range(0, x.shape[0], 1600):
            eng.push_pcm_channels(x[i: i + 1600])
        eng.flush()
        AUTO_MODE[0] = str(eng.input_status().get("mode", ""))
    finally:
        eng.close()
    from sherpa_embed_asr.meeting_eval import apply_relabel

    return [dict(e, spk=apply_relabel(e["speech_t0"], e["speech_t1"], e.get("spk_id") or e.get("speaker") or "?", relabel))
            for e in finals]


def job(args) -> list[dict]:
    seed, spacing, noise_db, methods, nfft, forget = args
    clips = mc.load_clips()
    spks, turns, tracks = mc.make_meeting(seed, clips, 3, 0.4, 1.5)
    ref = [{k: v for k, v in t.items() if k != "x"} for t in turns]
    x, images = scene(spks, tracks, spacing, seed, noise_db)
    T = x.shape[1]
    rows = []

    def add(name: str, finals: list[dict]) -> None:
        fs = [(e, e["spk"]) for e in finals]
        r = mc.score(ref, fs, [(e["speech_t0"], e["speech_t1"], e["spk"]) for e in finals], T / SR)
        # the words alone, speakers ignored (separates transcription from speaker attribution)
        one = mc.score([dict(t, spk="A") for t in ref], [(e, "A") for e in finals], [], T / SR)
        rows.append({"method": name, "spacing": spacing, "seed": seed, **r, "text_err": one["cp_err"],
                     "n_spk": len({e["spk"] for e in finals})})

    if "mix" in methods:
        add("mix", run_channels(x, "input_mode=mix", True))
    if "oracle" in methods:
        fs = []
        for s in spks:
            alone = images[s][0] + mc.room_noise(np.random.default_rng(seed), T, noise_db)
            fs += [dict(e, spk=s) for e in run_channels(alone[None, :].repeat(2, 0), "input_mode=mix", False)]
        add("oracle", fs)
    if "native_array" in methods:  # the library: input_mode=array (C++ AuxIVA + gate + speakers by voice)
        add("native_array", run_channels(x, "input_mode=array" + os.environ.get("ARRAY_EXTRA", ""), True))
    if "native_auto" in methods:  # the library's auto decision (array for a close pair)
        add("native_auto", run_channels(x, "input_mode=auto", True))
        rows[-1]["auto_mode"] = AUTO_MODE[0]
    if any(m.startswith("iva") for m in methods):
        hop = nfft // 4
        X = stft(x, nfft, hop)
        Wt = online_auxiva(X, forget)
        y = istft(apply(Wt, X), T, nfft, hop).astype(np.float32)
        # separation on overlapped frames: each speaker's image through the same filters
        own = {s: istft(apply(Wt, stft(images[s], nfft, hop)), T, nfft, hop) for s in spks}
        act = {s: np.convolve(tracks[s] ** 2, np.ones(400) / 400, "same") > 1e-5 for s in spks}
        gains = []
        for a in spks:
            for b in spks:
                if a == b:
                    continue
                m = act[a] & act[b] & ~np.any([act[c] for c in spks if c not in (a, b)], axis=0) if len(spks) > 2 else act[a] & act[b]
                if m.sum() < SR:
                    continue
                # SIR at mic 1, and the best output for a (most of a, least of b)
                sir_in = 10 * np.log10(np.sum(images[a][0][m] ** 2) / np.sum(images[b][0][m] ** 2))
                sir_out = max(10 * np.log10(np.sum(own[a][k][m] ** 2) / (np.sum(own[b][k][m] ** 2) + 1e-12)) for k in range(2))
                gains.append(sir_out - sir_in)
        sep = float(np.median(gains)) if gains else float("nan")
        if "iva_sep" in methods:
            add("iva_sep", run_channels(y, "input_mode=separate;channel_diarization=1", True))
            rows[-1]["sir_gain"] = sep
        if "iva_sep_noxtc" in methods:
            add("iva_sep_noxtc", run_channels(y, "input_mode=separate;channel_diarization=1;channel_xtc=0" + os.environ.get("SEP_EXTRA", ""), True))
            rows[-1]["sir_gain"] = sep
        if "iva_mix" in methods:
            add("iva_mix", run_channels(y, "input_mode=mix", True))
            rows[-1]["sir_gain"] = sep
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meetings", type=int, default=6)
    ap.add_argument("--spacings", default="0.02,0.05,0.1")
    ap.add_argument("--noise-db", type=float, default=-45.0)
    ap.add_argument("--methods", default="mix,iva_sep,iva_mix,oracle")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--nfft", type=int, default=2048)
    ap.add_argument("--forget", type=float, default=0.99)
    ap.add_argument("--out", type=Path, default=REPO / ".cache/eval_gate/stereo.json")
    a = ap.parse_args()
    sp = [float(v) for v in a.spacings.split(",")]
    methods = set(a.methods.split(","))
    jobs = [(1000 + i, s, a.noise_db, methods, a.nfft, a.forget) for i in range(a.meetings) for s in sp]
    rows: list[dict] = []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(job, jobs):
            rows += r
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=0), encoding="utf-8")
    print(f"{'spacing':>7} {'method':13} {'cpCER':>7} {'text CER':>8} {'overlap CER':>11} {'indiv CER mean/worst':>20} {'speakers':>8} {'SIR gain dB':>11}")
    for s in sp:
        for m in ("oracle", "mix", "iva_mix", "iva_sep", "iva_sep_noxtc", "native_array", "native_auto"):
            R = [r for r in rows if r["method"] == m and r["spacing"] == s]
            if not R:
                continue
            ch = sum(r["chars"] for r in R)
            oc = sum(r["ov_chars"] for r in R) or 1
            sir = np.nanmedian([r.get("sir_gain", np.nan) for r in R]) if "sir_gain" in R[0] else float("nan")
            print(f"{s:7g} {m:13} {100 * sum(r['cp_err'] for r in R) / ch:6.2f}% {100 * sum(r['text_err'] for r in R) / ch:7.2f}% "
                  f"{100 * sum(r['ov_err'] for r in R) / oc:10.2f}% "
                  f"{100 * np.mean([r['spk_cer'] for r in R]):9.2f}% / {100 * np.mean([r['spk_cer_max'] for r in R]):6.2f}% "
                  f"{np.mean([r['n_spk'] for r in R]):8.1f} {sir:11.1f}"
                  + (f"  modes {sorted(r['auto_mode'] for r in R)}" if "auto_mode" in R[0] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
