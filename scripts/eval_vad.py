#!/usr/bin/env python3
"""VAD-side evaluation through the C++ engine (docs/VAD_TUNING.md).

Sessions are built from ReazonSpeech (gate 200 + CI 60) and JVNV (150)
utterances, shuffled into ``--arrangements`` different orders, 20 per session
with 0.3-1.2 s pauses (one in five 2-3 s). Each session is degraded as a
whole, streamed through the engine (VAD + ASR; 正文化 / correction off) with
each variant's options, and scored:

* CER of the finals (punctuation removed);
* boundary losses per reference utterance: first / last character deleted,
  utterance lost entirely (no final over it);
* fragments (finals of 1-3 characters), phantom finals (no speech under
  them), finals per minute, final length (mean / p90 / share over 10 s).

Variants are compared pairwise against the first one: the CER difference
with a 95 % interval from a paired bootstrap over sessions — the run-to-run
spread of the VAD is in that interval.

    python scripts/eval_vad.py --variants "base=;off=audio_conditioning=0" --jobs 3
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
SR = 16000
CORPORA = (".cache/reazon_gate", ".cache/reazon_ci", ".cache/eval/jvnv")
CONDS = "clean,level-mixed,far,babble@10,keyboard@10,hvac@5,reverb,hum50@0,brown@5"


# ------------------------------------------------------------------ data ----
_UTTS = None


def utterances() -> list[dict]:
    global _UTTS
    if _UTTS is None:
        from eval_noise_robustness import load_corpus

        out = []
        for c in CORPORA:
            p = REPO / c
            if not p.is_dir():
                continue
            utts, _ = load_corpus(p, 100000)
            out += [{"id": f"{p.name}:{u['id']}", "audio": u["audio"].astype(np.float32), "text": u["text"]}
                    for u in utts]
        _UTTS = out
    return _UTTS


def sessions(arrangements: int, per: int = 20):
    """[(name, audio, spans[(t0, t1, text)], utt_ids)] — deterministic."""
    utts = utterances()
    out = []
    for k in range(arrangements):
        rng = np.random.default_rng(1000 + k)
        order = rng.permutation(len(utts))
        for s in range(0, len(order), per):
            idx = order[s: s + per]
            parts, spans, t = [], [], 0.0
            for i in idx:
                u = utts[int(i)]
                gap = rng.uniform(2.0, 3.0) if rng.random() < 0.2 else rng.uniform(0.3, 1.2)
                lead = np.zeros(int(0.5 * SR), np.float32) if not parts else np.zeros(0, np.float32)
                if lead.size:
                    parts.append(lead)
                    t += lead.size / SR
                parts.append(u["audio"])
                spans.append((t, t + u["audio"].size / SR, u["text"]))
                t += u["audio"].size / SR
                pause = np.zeros(int(gap * SR), np.float32)
                parts.append(pause)
                t += pause.size / SR
            out.append((f"a{k}s{s // per:02d}", np.concatenate(parts), spans, [utts[int(i)]["id"] for i in idx]))
    return out


def _active_rms(x: np.ndarray) -> float:
    from eval_noise_robustness import active_rms

    return active_rms(x)


def _babble(n: int, rng: np.random.Generator, own: set) -> np.ndarray:
    utts = [u for u in utterances() if u["id"] not in own]
    x = np.zeros(n)
    for k in rng.choice(len(utts), size=5, replace=False):
        a = utts[int(k)]["audio"].astype(np.float64)
        a = a / _active_rms(a)
        a = np.tile(a, int(np.ceil((n + SR) / a.size)))
        off = int(rng.integers(0, a.size - n))
        x += a[off: off + n]
    return x / np.sqrt(np.mean(x ** 2))


def degrade(name: str, audio: np.ndarray, spans: list, ids: list, cond: str) -> np.ndarray:
    from scipy.signal import butter, fftconvolve, lfilter, sosfilt

    from eval_noise_robustness import make_noise

    x = audio.astype(np.float64)
    rng = np.random.default_rng(zlib.crc32(f"{name}|{cond}".encode()))
    speech = np.concatenate([x[int(a * SR): int(b * SR)] for a, b, _ in spans])
    lvl = _active_rms(speech)
    floor = 1e-4 * rng.standard_normal(x.size)  # no digital silence
    if cond == "clean":
        y = x
    elif cond == "level-mixed":  # each utterance at its own level (people near / far from the mic)
        y = x.copy()
        for a, b, _ in spans:
            i, j = int(a * SR), int(b * SR)
            y[i:j] *= 10 ** (rng.uniform(-50, -20) / 20) / _active_rms(x[i:j])
        y = np.round((y + floor) * 32767) / 32767
        return np.clip(y, -1, 1).astype(np.float32)
    elif cond == "far":  # distant mic: quiet speech over room noise
        y = x * (10 ** (-42 / 20) / lvl)
        n = lfilter([1.0], [1.0, -0.97], rng.standard_normal(x.size))
        y = y + n / np.sqrt(np.mean(n ** 2)) * 10 ** ((-42 - 15) / 20)
        y = np.round(y * 32767) / 32767
        return np.clip(y, -1, 1).astype(np.float32)
    elif cond == "reverb":  # RT60 0.6 s: direct path + exponential tail
        n = int(0.6 * SR)
        h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n) * 0.25
        h[0] = 1.0
        y = fftconvolve(x, h)[: x.size]
        y = y * lvl / _active_rms(np.concatenate([y[int(a * SR): int(b * SR)] for a, b, _ in spans]))
    elif cond.startswith("hum"):
        f0, rel = float(cond[3:5]), float(cond.split("@")[1])
        t = np.arange(x.size) / SR
        h = sum(a * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.3)) for k, a in zip((1, 2, 3), (1.0, 0.5, 0.3)))
        y = x + h / np.sqrt(np.mean(h ** 2)) * lvl * 10 ** (-rel / 20)
    else:
        kind, snr = cond.split("@")
        snr = float(snr)
        if kind == "babble":
            n = _babble(x.size, rng, set(ids))
        elif kind == "hvac":  # air conditioning: low rumble + broadband hiss
            r = sosfilt(butter(4, 150, "low", fs=SR, output="sos"), rng.standard_normal(x.size + SR))[SR:]
            b = lfilter([1.0], [1.0, -0.9], rng.standard_normal(x.size))
            n = r / np.sqrt(np.mean(r ** 2)) * 2.0 + b / np.sqrt(np.mean(b ** 2))
            n /= np.sqrt(np.mean(n ** 2))
        else:
            n = make_noise(kind, x.size, rng, [], "")
        y = x + n * lvl * 10 ** (-snr / 20)
    y = y + floor
    peak = np.abs(y).max()
    if peak > 0.99:
        y *= 0.99 / peak
    return y.astype(np.float32)


# --------------------------------------------------------------- scoring ----
def _align_deleted(ref: str, hyp: str) -> list[bool]:
    """Per reference character: deleted in the edit alignment to hyp."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    out = [False] * n
    i, j = n, m
    while i > 0:
        if j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            out[i - 1] = True
            i -= 1
        else:
            j -= 1
    return out


def score(spans: list, finals: list[dict], audio_sec: float) -> dict:
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    ref_all = "".join(t for _, _, t in spans)
    hyp_all = "".join(str(e.get("text") or "") for e in finals)
    ops = character_error_ops(normalize_for_cer(ref_all), normalize_for_cer(hyp_all))
    head = tail = lost = n_utt = 0
    for a, b, text in spans:
        ref = normalize_for_cer(text)
        if len(ref) < 3:
            continue
        n_utt += 1
        over = [e for e in finals
                if min(b, float(e.get("speech_t1", e["t1"]))) - max(a, float(e.get("speech_t0", e["t0"]))) > 0.1]
        hyp = normalize_for_cer("".join(str(e.get("text") or "") for e in over))
        if not hyp:
            lost += 1
            continue
        dl = _align_deleted(ref, hyp)
        head += dl[0]
        tail += dl[-1]
    durs = [float(e.get("speech_t1", e["t1"])) - float(e.get("speech_t0", e["t0"])) for e in finals]
    phantom = 0
    for e in finals:
        a0, b0 = float(e.get("speech_t0", e["t0"])), float(e.get("speech_t1", e["t1"]))
        if b0 <= a0 or not normalize_for_cer(str(e.get("text") or "")):
            continue
        ov = sum(max(0.0, min(b0, t1) - max(a0, t0)) for t0, t1, _ in spans)
        phantom += ov < 0.3 * (b0 - a0)
    return {"err": ops.sub + ops.ins + ops.delete, "sub": ops.sub, "ins": ops.ins, "del": ops.delete,
            "chars": ops.ref_chars, "utts": n_utt, "head_del": head, "tail_del": tail, "lost": lost,
            "finals": len(finals), "fragments": sum(1 for e in finals if 0 < len(normalize_for_cer(str(e.get("text") or ""))) <= 3),
            "phantom": phantom, "durs": durs, "audio_sec": audio_sec}


# ------------------------------------------------------------------- run ----
def _job(args) -> dict:
    cond, vname, opts, arrangements = args
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs" / "asr_default.json").resolve(REPO)
    cfg.num_threads_asr = 1
    cfg.emit_partials = False
    per = {}
    for name, audio, spans, ids in sessions(arrangements):
        x = degrade(name, audio, spans, ids, cond)
        finals: list[dict] = []
        eng = NativeStreamingAsr(cfg, on_event=lambda e: e.get("type") == "final" and finals.append(e),
                                 native_options=opts, seibunka=False, correction=False)
        eng.init()
        try:
            for i in range(0, x.size, 1600):
                eng.push_pcm(x[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
        per[name] = score(spans, finals, x.size / SR)
    return {"cond": cond, "variant": vname, "sessions": per}


def summarize(per: dict) -> dict:
    t = {k: sum(s[k] for s in per.values()) for k in
         ("err", "sub", "ins", "del", "chars", "utts", "head_del", "tail_del", "lost", "finals", "fragments", "phantom", "audio_sec")}
    durs = np.array([d for s in per.values() for d in s["durs"]] or [0.0])
    return {"cer": round(100 * t["err"] / max(1, t["chars"]), 2),
            "del": round(100 * t["del"] / max(1, t["chars"]), 2), "ins": round(100 * t["ins"] / max(1, t["chars"]), 2),
            "head_del": round(100 * t["head_del"] / max(1, t["utts"]), 1),
            "tail_del": round(100 * t["tail_del"] / max(1, t["utts"]), 1),
            "lost": round(100 * t["lost"] / max(1, t["utts"]), 1),
            "fragments": t["fragments"], "phantom": t["phantom"],
            "finals_per_min": round(60 * t["finals"] / max(1e-9, t["audio_sec"]), 1),
            "len_mean": round(float(durs.mean()), 2), "len_p90": round(float(np.percentile(durs, 90)), 2),
            "over10": round(100 * float(np.mean(durs > 10)), 1)}


def paired_ci(a: dict, b: dict, n: int = 2000) -> tuple[float, float, float]:
    """CER(b) - CER(a) in points, with a 95 % bootstrap interval over sessions."""
    names = sorted(set(a) & set(b))
    ea = np.array([a[k]["err"] for k in names], float)
    eb = np.array([b[k]["err"] for k in names], float)
    ch = np.array([a[k]["chars"] for k in names], float)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(names), len(names))
        diffs.append(100 * (eb[i].sum() - ea[i].sum()) / ch[i].sum())
    d = 100 * (eb.sum() - ea.sum()) / ch.sum()
    return round(d, 2), round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--conds", default=CONDS)
    ap.add_argument("--variants", default="off=audio_conditioning=0;base=",
                    help="name=options pairs separated by ';' — options use ',' between k=v (the first is the reference)")
    ap.add_argument("--arrangements", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", type=Path, default=REPO / ".cache" / "eval_gate" / "vad.json")
    a = ap.parse_args()
    variants = []
    for part in a.variants.split(";"):
        name, _, opts = part.partition("=")
        variants.append((name.strip(), opts.replace(",", ";")))
    conds = a.conds.split(",")
    tasks = [(c, n, o, a.arrangements) for c in conds for n, o in variants]
    res = {}
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_job, tasks):
            res[(r["cond"], r["variant"])] = r["sessions"]
    report = {"variants": dict(variants), "conds": {}}
    ref = variants[0][0]
    for c in conds:
        print(f"\n== {c}")
        print("variant".ljust(14) + "CER   ΔCER [95%]        del  ins  head tail lost frag phan  /min len  p90  >10s")
        report["conds"][c] = {}
        for n, _ in variants:
            s = summarize(res[(c, n)])
            ci = paired_ci(res[(c, ref)], res[(c, n)]) if n != ref else (0.0, 0.0, 0.0)
            s["delta"] = ci
            report["conds"][c][n] = s
            print(f"{n:<14}{s['cer']:5.2f} {ci[0]:+5.2f} [{ci[1]:+5.2f},{ci[2]:+5.2f}] {s['del']:5.2f}{s['ins']:5.2f}"
                  f"{s['head_del']:5.1f}{s['tail_del']:5.1f}{s['lost']:5.1f}{s['fragments']:5d}{s['phantom']:5d}"
                  f"{s['finals_per_min']:6.1f}{s['len_mean']:5.1f}{s['len_p90']:5.1f}{s['over10']:5.1f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
