#!/usr/bin/env python3
"""Simulated multi-microphone meetings: one channel per speaker (docs/MULTICHANNEL_PLAN.md).

Each speaker has a close microphone that also hears the others ("leakage",
--leak dB below, through a short room response and 1-3 ms later). Turns
overlap (--overlap share of turns start before the previous one ended).
Ways to transcribe, all on the C++ engine (no library change; per-channel
runs are separate engines here, one shared engine in the plan):

  mono     the channels summed to one signal (a single table microphone,
           here without reverberation: the best case), speaker diarization
  loudest  per 10 ms the loudest channel (hysteresis), spliced into one
           signal, one engine; speaker = channel in the majority of a final
  perch    every channel through its own engine, speaker = channel
  gate_seg perch, then finals of a channel dropped when that channel was not
           the dominant one (>= max - delta dB) for most of their span
  gate_sig each channel muted where it is not dominant (30 ms fades, 150 ms
           hang-over), then perch. Muted, not attenuated: -40 dB was not
           enough, the VAD's gain for quiet speech and the level-robust ASR
           still transcribed the leaked voice

Metrics: speaker-attributed CER (cpCER), CER of the overlapped speech only,
DER (no collar), finals that only carry leaked speech, ASR seconds.
Also the inter-channel level statistic that tells two microphones apart
from one microphone recorded in stereo.

    python scripts/sim_multichannel.py --meetings 8 --jobs 4
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
SR = 16000
FR = 160  # 10 ms


# ------------------------------------------------------------------ data ----
def load_clips() -> dict[str, list[tuple[np.ndarray, str]]]:
    from sherpa_embed_asr.audio_io import read_wav

    man = REPO / ".cache/eval/jvnv/manifest.json"
    by: dict[str, list] = {}
    for r in json.loads(man.read_text(encoding="utf-8")):
        if not r.get("ok", True):
            continue
        x = read_wav(man.parent / r["wav"])[0].astype(np.float64)
        e = np.convolve(x ** 2, np.ones(FR) / FR, "same")
        idx = np.where(e > 1e-5)[0]
        if idx.size:
            x = x[max(0, idx[0] - 400): idx[-1] + 400]
        act = np.sqrt(np.mean(x[np.abs(x) > 0.01 * np.abs(x).max()] ** 2)) + 1e-9
        by.setdefault(r["spk"], []).append((x * 10 ** (-26 / 20) / act, r["text"]))
    return by


def rir(rng: np.random.Generator, rt60: float = 0.3, tail: float = 0.3) -> np.ndarray:
    """Direct path + exponential tail. A close microphone hears its own
    speaker with a weak tail (tail 0.05), the others mostly as room sound."""
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt60) * tail
    h[0] = 1.0
    return h / np.sqrt(np.sum(h ** 2))


def make_meeting(seed: int, clips, n_spk: int, overlap: float, minutes: float):
    rng = np.random.default_rng(seed)
    pyr = random.Random(seed)
    spks = pyr.sample(sorted(clips), n_spk)
    gains = {s: 10 ** (rng.uniform(-3, 3) / 20) for s in spks}
    used = {s: list(range(len(clips[s]))) for s in spks}
    for s in spks:
        pyr.shuffle(used[s])
    turns, t, prev = [], 0.5, None
    total = minutes * 60
    while t < total:
        s = pyr.choice([x for x in spks if x != prev])
        if not used[s]:
            break
        x, text = clips[s][used[s].pop()]
        dur = len(x) / SR
        if prev is not None and pyr.random() < overlap:
            start = max(0.3, t - pyr.uniform(0.5, min(2.0, dur * 0.6)))
        else:
            start = t + pyr.uniform(0.15, 0.8)
        turns.append({"spk": s, "start": start, "end": start + dur, "text": text, "x": x * gains[s]})
        t = max(t, start + dur)
        prev = s
    T = int((max(tr["end"] for tr in turns) + 1.0) * SR)
    tracks = {s: np.zeros(T) for s in spks}
    for tr in turns:
        a = int(tr["start"] * SR)
        tracks[tr["spk"]][a: a + len(tr["x"])] += tr["x"]
    return spks, turns, tracks


def channels(spks, tracks, leak_db: float, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed + 7)
    T = len(next(iter(tracks.values())))
    g = 10 ** (leak_db / 20)
    out = []
    for k, s in enumerate(spks):
        ch = np.convolve(tracks[s], rir(rng, tail=0.05), "full")[:T]
        for j, o in enumerate(spks):
            if o == s:
                continue
            d = int(rng.uniform(0.001, 0.003) * SR)
            leak = np.convolve(tracks[o], rir(rng), "full")[:T] * g
            ch[d:] += leak[: T - d]
        ch += room_noise(rng, T, NOISE_DB)
        out.append(ch.astype(np.float32))
    return out


def room_noise(rng: np.random.Generator, T: int, level_db: float) -> np.ndarray:
    """Background noise at level_db RMS. Above -60 dB: air conditioning / PC
    fans (most energy low, -3 dB/octave pink-ish), else the old white floor."""
    w = rng.standard_normal(T)
    if level_db <= -60:
        return w * 10 ** (level_db / 20)
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(T, 1 / SR)
    spec /= np.sqrt(np.maximum(f, 50.0) / 50.0)  # pink above 50 Hz
    x = np.fft.irfft(spec, T)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 10 ** (level_db / 20)


NOISE_DB = -65.0


def frame_db(x: np.ndarray) -> np.ndarray:
    n = len(x) // FR
    e = np.mean(x[: n * FR].reshape(n, FR) ** 2, axis=1)
    return 10 * np.log10(e + 1e-12)


# --------------------------------------------------------------- methods ----
def run_engine(pcm: np.ndarray, diar: bool) -> tuple[list[dict], list[tuple], list[dict]]:
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / ("configs/asr_diarization.json" if diar else "configs/asr_default.json")).resolve(REPO)
    cfg.emit_partials = False
    finals, turns, relabel = [], [], []

    def on(ev):
        t = ev.get("type")
        if t == "final" and ev.get("text"):
            finals.append(ev)
        elif t in ("speaker", "overlap") and ev.get("spk_id"):
            turns.append((ev["t0"], ev["t1"], ev["spk_id"]))
        elif t == "speaker_relabel" and ev.get("final"):
            relabel[:] = ev["segments"]

    eng = NativeStreamingAsr(cfg, on_event=on, seibunka=False, correction=False)
    eng.init()
    try:
        for i in range(0, pcm.size, 1600):
            eng.push_pcm(pcm[i: i + 1600])
        eng.flush()
    finally:
        eng.close()
    return finals, turns, relabel


def run_engine_channels(chs: list[np.ndarray], options: str) -> list[dict]:
    """The C++ engine with several channels (push_pcm_channels; native options)."""
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
    cfg.emit_partials = False
    finals: list[dict] = []
    eng = NativeStreamingAsr(cfg, on_event=lambda ev: finals.append(ev) if ev.get("type") == "final" and ev.get("text") else None,
                             seibunka=False, correction=False, native_options=options)
    eng.init()
    x = np.stack(chs, axis=1)
    try:
        for i in range(0, x.shape[0], 1600):
            eng.push_pcm_channels(x[i: i + 1600])
        eng.flush()
    finally:
        eng.close()
    return finals


def loudest_signal(chs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    db = np.stack([frame_db(c) for c in chs])  # (C, n)
    n = db.shape[1]
    sel = np.zeros(n, dtype=int)
    cur, run_k, run_n = 0, 0, 0
    for i in range(n):
        k = int(np.argmax(db[:, i]))
        if k != cur and db[k, i] > db[cur, i] + 3.0:
            run_n = run_n + 1 if k == run_k else 1
            run_k = k
            if run_n >= 15:  # 150 ms of a clearly louder channel
                cur = k
                run_n = 0
        else:
            run_n = 0
        sel[i] = cur
    out = np.zeros(n * FR, dtype=np.float32)
    fade = np.linspace(0, 1, FR, dtype=np.float32)
    for i in range(n):
        seg = chs[sel[i]][i * FR: (i + 1) * FR]
        if i and sel[i] != sel[i - 1]:  # 10 ms cross-fade at a switch
            seg = seg * fade + chs[sel[i - 1]][i * FR: (i + 1) * FR] * (1 - fade)
        out[i * FR: (i + 1) * FR] = seg
    return out, sel


def dominance(chs_db: np.ndarray, k: int, delta: float) -> np.ndarray:
    """Frames where channel k carries its own speaker: within delta dB of the
    loudest channel AND clearly above its own noise floor (in pauses every
    channel is near the floor and the loudest one is noise)."""
    others = np.delete(chs_db, k, axis=0).max(axis=0)
    # the others' level over the last 300 ms (causal): in a speaker's short
    # pause their room sound reaches every microphone about equally, and
    # without this the other channels open on it
    win = 30
    env = np.array([others[max(0, i - win): i + 1].max() for i in range(len(others))])
    floor = np.percentile(chs_db[k], 10)
    return (chs_db[k] >= env - delta) & (chs_db[k] > floor + 15.0)


def gate_signal(ch: np.ndarray, dom: np.ndarray, hang: int = 15) -> np.ndarray:
    """Mute the channel outside its own speaker's frames (hang: frames kept after, 10 ms each)."""
    m = dom.astype(np.float64)
    out = m.copy()
    last = -10 ** 9
    for i in range(len(m)):
        if m[i]:
            last = i
        elif i - last <= hang:
            out[i] = 1.0
    k = np.ones(3) / 3  # 30 ms fades
    out = np.convolve(out, k, "same")
    gs = np.repeat(out, FR)
    y = np.zeros_like(ch)
    y[: len(gs)] = ch[: len(gs)] * gs.astype(np.float32)
    y += np.random.default_rng(0).standard_normal(len(y)).astype(np.float32) * 10 ** (-70 / 20)
    return y


def filter_chars(finals: list[dict], dom: np.ndarray, before: float = 0.05, after: float = 0.15) -> list[dict]:
    """Per-channel transcript, character level: keep the characters whose
    start time falls where the channel carries its own speaker (a char
    lasts ~0.1-0.2 s after its start). Finals without char times are kept
    or dropped as a whole by their own-voice share."""
    out = []
    n = len(dom)
    for e in finals:
        cs = e.get("chars") or []
        if not cs:
            a, b = int(e["speech_t0"] * 100), max(int(e["speech_t1"] * 100), int(e["speech_t0"] * 100) + 1)
            if b <= n and np.mean(dom[a:b]) >= 0.4:
                out.append(e)
            continue
        keep = []
        for c in cs:
            a = max(0, int((c["t"] - before) * 100))
            b = min(n, int((c["t"] + after) * 100) + 1)
            if a < b and dom[a:b].any():
                keep.append(c["c"])
        if keep:
            out.append({**e, "text": "".join(keep)})
    return out


def crosstalk_cancel(chs: list[np.ndarray], chs_db: np.ndarray, delta: float, taps: int = 32,
                     mu: float = 0.3, nfft: int = 512, hop: int = 128) -> list[np.ndarray]:
    """Cross-talk cancellation (subband NLMS, as echo cancellers do): each
    channel minus the other channels filtered by an adaptive filter (taps
    frames of hop samples per frequency bin, 256 ms by default). A filter
    j <- k learns only while channel k carries its own speaker and channel
    j does not (double-talk guard), so channel j's own voice is never
    learned as cross-talk; in overlaps the filter is applied, not adapted.
    Causal: online in a real engine (one hop of delay + the STFT window)."""
    C = len(chs)
    T = len(chs[0])
    win = np.sqrt(np.hanning(nfft + 1)[:-1]).astype(np.float64)
    nfr = (T - nfft) // hop + 1
    X = np.stack([np.stack([np.fft.rfft(win * c[i * hop: i * hop + nfft]) for i in range(nfr)]) for c in chs])  # C,F,bins
    dom = np.stack([dominance(chs_db, k, delta) for k in range(C)])  # C, 10 ms frames
    def dom_at(k, i):
        f = int((i * hop + nfft / 2) / FR)
        return bool(dom[k, min(f, dom.shape[1] - 1)])
    nb = X.shape[2]
    Y = np.zeros_like(X)
    for j in range(C):
        refs = [k for k in range(C) if k != j]
        W = np.zeros((len(refs), taps, nb), dtype=np.complex128)
        for i in range(nfr):
            lo = max(0, i - taps + 1)
            buf = np.zeros((len(refs), taps, nb), dtype=np.complex128)
            seg = X[refs, lo: i + 1][:, ::-1]  # newest first
            buf[:, : seg.shape[1]] = seg
            e = X[j, i] - np.sum(W * buf, axis=(0, 1))
            Y[j, i] = e
            if dom_at(j, i):
                continue
            for r, k in enumerate(refs):
                if not dom_at(k, i):
                    continue
                p = np.sum(np.abs(buf[r]) ** 2, axis=0) + 1e-8
                W[r] += mu * np.conj(buf[r]) * e / p
    out = []
    for j in range(C):
        y = np.zeros(T)
        for i in range(nfr):
            y[i * hop: i * hop + nfft] += win * np.fft.irfft(Y[j, i], nfft)
        y *= hop / np.sum(win ** 2) * 1.0  # overlap-add normalisation (sqrt-Hann, 75 % overlap)
        y += np.random.default_rng(j).standard_normal(T) * 10 ** (-70 / 20)
        out.append(y.astype(np.float32))
    return out


# ---------------------------------------------------------------- scoring ---
def score(turns_ref, finals_spk: list[tuple[dict, str]], hyp_turns, n_audio: float) -> dict:
    from sherpa_embed_asr.cer import normalize_for_cer
    from sherpa_embed_asr.der import score_diarization
    from sherpa_embed_asr.meeting_eval import _errors, cp_errors

    ref_spk: dict[str, str] = {}
    for t in turns_ref:
        ref_spk[t["spk"]] = ref_spk.get(t["spk"], "") + t["text"]
    hyp_spk: dict[str, str] = {}
    for f, s in sorted(finals_spk, key=lambda x: x[0]["speech_t0"]):
        hyp_spk[s] = hyp_spk.get(s, "") + (f.get("text") or "")
    chars = sum(len(normalize_for_cer(v)) for v in ref_spk.values())
    # overlapped speech: reference turns that overlap another turn
    # overlapped turns only, speaker-attributed: each overlapped reference
    # turn against the finals (of any label) mostly inside it
    ov_ref_spk: dict[str, str] = {}
    ov_hyp_spk: dict[str, str] = {}
    for i, t in enumerate(turns_ref):
        if any(j != i and min(t["end"], u["end"]) - max(t["start"], u["start"]) > 0.2 for j, u in enumerate(turns_ref)):
            ov_ref_spk[t["spk"]] = ov_ref_spk.get(t["spk"], "") + t["text"]
            for f, s in finals_spk:
                if min(t["end"], f["speech_t1"]) - max(t["start"], f["speech_t0"]) > 0.5 * (f["speech_t1"] - f["speech_t0"]):
                    ov_hyp_spk[s] = ov_hyp_spk.get(s, "") + (f.get("text") or "")
    ref_rttm = [(t["start"], t["end"], t["spk"]) for t in turns_ref]
    der = score_diarization(ref_rttm, hyp_turns).der if hyp_turns else 1.0
    leak_only = 0
    for f, s in finals_spk:
        a, b = f["speech_t0"], f["speech_t1"]
        own = sum(max(0.0, min(b, t["end"]) - max(a, t["start"])) for t in turns_ref if t["spk"] == s)
        if own < 0.2 * (b - a):
            leak_only += 1
    # individual CER: each speaker's own text against their own reference
    # (labels are the true speaker ids for channel methods; mono: the cp mapping)
    rk = list(ref_spk)
    hk = [k for k in hyp_spk if k not in ref_spk]
    if hk:  # anonymous labels (mono): the best one-to-one mapping
        from scipy.optimize import linear_sum_assignment

        cand = list(hyp_spk)
        cost = np.array([[_errors(ref_spk[r], hyp_spk[h]) for h in cand] + [len(normalize_for_cer(ref_spk[r]))] * len(rk) for r in rk])
        ri, ci = linear_sum_assignment(cost)
        mapped = {rk[r]: (hyp_spk[cand[c]] if c < len(cand) else "") for r, c in zip(ri, ci)}
    else:
        mapped = {r: hyp_spk.get(r, "") for r in rk}
    spk_cer = [_errors(ref_spk[r], mapped[r]) / max(1, len(normalize_for_cer(ref_spk[r]))) for r in rk]
    return {"chars": chars, "cp_err": cp_errors(ref_spk, hyp_spk), "spk_cer": float(np.mean(spk_cer)),
            "spk_cer_max": float(np.max(spk_cer)),
            "ov_chars": sum(len(normalize_for_cer(v)) for v in ov_ref_spk.values()),
            "ov_err": cp_errors(ov_ref_spk, ov_hyp_spk) if ov_ref_spk else 0, "der": der, "ref_sec": sum(t["end"] - t["start"] for t in turns_ref),
            "leak_only": leak_only, "finals": len(finals_spk),
            "asr_sec": sum(f["speech_t1"] - f["speech_t0"] for f, _ in finals_spk), "audio_sec": n_audio}


def job(args) -> list[dict]:
    seed, leak, n_spk, overlap, minutes, methods = args
    global NOISE_DB
    NOISE_DB = float(methods.get("noise_db", -65.0))
    clips = load_clips()
    spks, turns, tracks = make_meeting(seed, clips, n_spk, overlap, minutes)
    T = len(next(iter(tracks.values())))
    rows = []
    ref = [{k: v for k, v in t.items() if k != "x"} for t in turns]
    if "mono" in methods and leak == methods["mono_leak"]:
        mix = np.sum(list(tracks.values()), axis=0).astype(np.float32)
        mix += room_noise(np.random.default_rng(seed), T, NOISE_DB).astype(np.float32)
        f, ht, rel = run_engine(mix, True)
        from sherpa_embed_asr.meeting_eval import apply_relabel

        fs = [(e, apply_relabel(e["speech_t0"], e["speech_t1"], e.get("spk_id") or "?", rel)) for e in f]
        hyp = [(a, b, apply_relabel(a, b, k, rel)) for a, b, k in ht]
        r = score(ref, fs, hyp, T / SR)
        r["leak_only"] = None  # anonymous labels: not defined for the mixed signal
        rows.append({"method": "mono", "leak": leak, "seed": seed, **r})
    chs = channels(spks, tracks, leak, seed)
    chs_db = np.stack([frame_db(c) for c in chs])
    # two microphones vs one microphone in stereo: level difference on speech frames
    active = chs_db.max(axis=0) > -45
    ild = np.abs(chs_db[0] - chs_db[1])[active]
    # one microphone (or a stereo pair at one place) recorded as two channels:
    # same signal, 0-2 dB apart, a few samples of delay
    rng2 = np.random.default_rng(seed + 11)
    mix = np.sum(list(tracks.values()), axis=0)
    l = mix * 10 ** (rng2.uniform(-1, 1) / 20) + rng2.standard_normal(T) * 10 ** (-65 / 20)
    d = int(rng2.integers(0, 8))
    r = np.roll(mix, d) * 10 ** (rng2.uniform(-1, 1) / 20) + rng2.standard_normal(T) * 10 ** (-65 / 20)
    same_db = np.stack([frame_db(l), frame_db(r)])
    act2 = same_db.max(axis=0) > -45
    rows.append({"method": "_ild", "leak": leak, "seed": seed, "ild_median": float(np.median(ild)),
                 "ild_same_median": float(np.median(np.abs(same_db[0] - same_db[1])[act2]))})
    if "loudest" in methods:
        sig, sel = loudest_signal(chs)
        f, _, _ = run_engine(sig, False)
        fs = []
        for e in f:
            a, b = int(e["speech_t0"] * 100), max(int(e["speech_t1"] * 100), int(e["speech_t0"] * 100) + 1)
            k = int(np.bincount(sel[a:b], minlength=len(chs)).argmax()) if b <= len(sel) else int(sel[-1])
            fs.append((e, spks[k]))
        rows.append({"method": "loudest", "leak": leak, "seed": seed,
                     **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
    if "oracle" in methods and leak == methods["mono_leak"]:
        # ceiling: each speaker's own voice alone (own-mic room sound, no one else)
        fs = []
        for k, sp in enumerate(spks):
            clean = np.convolve(tracks[sp], rir(np.random.default_rng(seed + k), 0.3, 0.05), "full")[:T].astype(np.float32)
            clean += room_noise(np.random.default_rng(seed + 50 + k), T, NOISE_DB).astype(np.float32)
            fs += [(e, sp) for e in run_engine(clean, False)[0]]
        rows.append({"method": "oracle", "leak": leak, "seed": seed,
                     **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
    per = [run_engine(c, False)[0] for c in chs] if any(m in methods for m in ("perch", "gate_seg", "perch_char")) else None
    if "perch" in methods:
        fs = [(e, spks[k]) for k in range(len(chs)) for e in per[k]]
        rows.append({"method": "perch", "leak": leak, "seed": seed,
                     **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
    for delta in methods.get("deltas", [6.0]):
        if "gate_seg" in methods:
            fs = []
            for k in range(len(chs)):
                dom = dominance(chs_db, k, delta)
                for e in per[k]:
                    a, b = int(e["speech_t0"] * 100), max(int(e["speech_t1"] * 100), int(e["speech_t0"] * 100) + 1)
                    sp = chs_db[k, a:b] > -55
                    share = float(np.mean(dom[a:b][sp])) if sp.any() else 0.0
                    if share >= 0.4:
                        fs.append((e, spks[k]))
            rows.append({"method": f"gate_seg{delta:g}", "leak": leak, "seed": seed,
                         **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
        if "perch_char" in methods:
            # per-channel transcripts of the whole channel, then only the
            # characters spoken while the channel carried its own speaker
            fs = []
            for k in range(len(chs)):
                fs += [(e, spks[k]) for e in filter_chars(per[k], dominance(chs_db, k, delta))]
            rows.append({"method": f"perch_char{delta:g}", "leak": leak, "seed": seed,
                         **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
        if "gate_char" in methods:
            # softer gate (400 ms hold: the recognizer keeps more context,
            # fewer chopped words) + the character filter for what leaks in
            fs = []
            for k in range(len(chs)):
                dom = dominance(chs_db, k, delta)
                f, _, _ = run_engine(gate_signal(chs[k], dom, hang=40), False)
                fs += [(e, spks[k]) for e in filter_chars(f, dom)]
            rows.append({"method": f"gate_char{delta:g}", "leak": leak, "seed": seed,
                         **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
        if "xtc" in methods or "xtc_gate" in methods:
            # cross-talk cancellation, then each channel transcribed on its own
            clean = crosstalk_cancel(chs, chs_db, delta)
            if "xtc" in methods:
                fs = []
                for k in range(len(chs)):
                    fs += [(e, spks[k]) for e in run_engine(clean[k], False)[0]]
                rows.append({"method": f"xtc{delta:g}", "leak": leak, "seed": seed,
                             **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
            if "xtc_gate" in methods:
                cdb = np.stack([frame_db(c) for c in clean])
                fs = []
                for k in range(len(chs)):
                    # the gate on the cleaned channels: leaks are far smaller, so a wide delta
                    fs += [(e, spks[k]) for e in run_engine(gate_signal(clean[k], dominance(cdb, k, delta + 6.0)), False)[0]]
                rows.append({"method": f"xtc_gate{delta:g}", "leak": leak, "seed": seed,
                             **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
        if "native" in methods:
            # the library itself: input_mode=separate (gate + share backup in C++)
            f = run_engine_channels(chs, f"input_mode=separate;channel_gate_db={delta:g};channel_speakers={','.join(spks)}"
                                    + os.environ.get("SIM_NATIVE_EXTRA", ""))
            fs = [(e, e.get("speaker") or "?") for e in f]
            rows.append({"method": f"native{delta:g}", "leak": leak, "seed": seed,
                         **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
        if "gate_sig" in methods:
            fs = []
            for k in range(len(chs)):
                f, _, _ = run_engine(gate_signal(chs[k], dominance(chs_db, k, delta)), False)
                fs += [(e, spks[k]) for e in f]
            rows.append({"method": f"gate_sig{delta:g}", "leak": leak, "seed": seed,
                         **score(ref, fs, [(e["speech_t0"], e["speech_t1"], s) for e, s in fs], T / SR)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meetings", type=int, default=8)
    ap.add_argument("--speakers", type=int, default=3)
    ap.add_argument("--overlap", type=float, default=0.4)
    ap.add_argument("--minutes", type=float, default=1.5)
    ap.add_argument("--leaks", default="-10,-15,-20")
    ap.add_argument("--deltas", default="3,6")
    ap.add_argument("--methods", default="mono,loudest,perch,gate_seg,gate_sig")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--noise-db", type=float, default=-65.0,
                    help="background noise RMS dBFS (speech is about -26); above -60: fan-like pink noise")
    ap.add_argument("--out", type=Path, default=REPO / ".cache/eval_gate/multichannel.json")
    a = ap.parse_args()
    leaks = [float(v) for v in a.leaks.split(",")]
    methods = {m: True for m in a.methods.split(",")}
    methods["deltas"] = [float(v) for v in a.deltas.split(",")]
    methods["mono_leak"] = leaks[0]
    methods["noise_db"] = a.noise_db
    jobs = [(1000 + i, lk, a.speakers, a.overlap, a.minutes, methods) for i in range(a.meetings) for lk in leaks]
    rows: list[dict] = []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(job, jobs):
            rows += r
    a.out.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
    ild = {lk: np.median([r["ild_median"] for r in rows if r["method"] == "_ild" and r["leak"] == lk]) for lk in leaks}
    print("inter-channel level difference on speech (median |dB|):", {k: round(float(v), 1) for k, v in ild.items()})
    same = [r["ild_same_median"] for r in rows if r["method"] == "_ild"]
    print(f"same signal as two channels (one microphone in stereo): median |dB| {np.median(same):.1f}, max {np.max(same):.1f}")
    names = sorted({r["method"] for r in rows if r["method"] != "_ild"}, key=lambda m: ["oracle", "mono", "loudest", "perch"].index(m) if m in ("oracle", "mono", "loudest", "perch") else 9)
    print(f"{'leak':>5} {'method':12} {'cpCER':>7} {'overlap CER':>11} {'DER':>6} {'leak-only finals':>16} {'ASR s/audio s':>13} {'indiv CER mean/worst':>20}")
    for lk in leaks:
        for m in names:
            R = [r for r in rows if r["method"] == m and (r["leak"] == lk or m in ("mono", "oracle"))]
            if not R:
                continue
            ch = sum(r["chars"] for r in R)
            oc = sum(r["ov_chars"] for r in R) or 1
            sec = sum(r["ref_sec"] for r in R)
            print(f"{lk:5g} {m:12} {100 * sum(r['cp_err'] for r in R) / ch:6.2f}% {100 * sum(r['ov_err'] for r in R) / oc:10.2f}% "
                  f"{sum(r['der'] * r['ref_sec'] for r in R) / sec:6.3f} "
                  f"{('   n/a' if R[0]['leak_only'] is None else format(sum(r['leak_only'] for r in R), '6d'))} / {sum(r['finals'] for r in R):<6d} "
                  f"{sum(r['asr_sec'] for r in R) / sum(r['audio_sec'] for r in R):12.2f} "
                  f"{100 * np.mean([r['spk_cer'] for r in R]):9.2f}% / {100 * np.mean([r['spk_cer_max'] for r in R]):6.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
