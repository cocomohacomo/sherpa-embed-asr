#!/usr/bin/env python3
"""Noise robustness: speech enhancement (DPDFNet / GTCRN) × ASR model (docs/NOISE_ROBUSTNESS.md).

Per-utterance, offline (no VAD) so the ASR + denoiser effect is isolated:

    clean ReazonSpeech utterance  +  noise at SNR  →  [denoiser]  →  ASR  →  CER

Noises (all unit-RMS, scaled against the *active-speech* RMS):

* ``brown``    stationary low-frequency room noise (the corpus-eval noise)
* ``white``    stationary broadband noise (fans, hiss)
* ``babble``   5 other corpus speakers summed (meeting / café chatter, the
               hardest case for a denoiser: it is speech)
* ``keyboard`` impulsive bursts (typing, clicks), non-stationary

Denoisers come from the sherpa-onnx speech-enhancement release (same runtime
as the product): ``gtcrn`` (gtcrn_simple, 0.5 MB) and the DeepFilterNet-
family ``dpdfnet_baseline`` / ``dpdfnet2`` / ``dpdfnet4``; ``@N`` sets the
DPDFNet attenuation limit (dB). ASR: the product Zipformer (int8, greedy,
numerals → digits like the engine) and SenseVoiceSmall int8 (2024-07-17,
language=ja, ITN on).

    python scripts/eval_noise_robustness.py --count 100 --jobs 4 \\
        --out .cache/eval_gate/noise_robustness.json

Results are cached per (condition, denoiser) under ``.cache/noise_eval`` so
reruns only compute what is missing. ``--timing`` runs one process with one
thread on a subset for clean RTF figures.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
CACHE = REPO / ".cache" / "noise_eval"
SR = 16000
ZIP = REPO / "models" / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
SV = REPO / "models" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
DEN = REPO / "models" / "denoise"


# ---------------------------------------------------------------- data ----
def load_corpus(cache: Path, count: int) -> tuple[list[dict], list[dict]]:
    """ReazonSpeech (``manifest.jsonl``: id/path/text) or JVNV (``manifest.json``:
    wav/text/ok). Returns (first ``count`` utterances, all of them as babble pool)."""
    from sherpa_embed_asr.audio_io import decode_audio

    if (cache / "manifest.jsonl").exists():
        rows = [json.loads(x) for x in (cache / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        rows = [{"id": r["id"], "path": r["path"], "text": r["text"]} for r in rows]
    else:
        rows = [r for r in json.loads((cache / "manifest.json").read_text(encoding="utf-8")) if r.get("ok", True)]
        rows = [{"id": Path(r["wav"]).stem, "path": r["wav"], "text": r["text"]} for r in rows]
    out = []
    for r in rows:
        a, sr, _fmt = decode_audio(cache / r["path"])
        a = a[:, 0] if a.shape[1] == 1 else a
        if sr != SR:
            raise SystemExit(f"{r['path']}: {sr} Hz")
        if a.ndim > 1:
            a = a.mean(axis=1)
        out.append({"id": r["id"], "text": r["text"], "audio": a})
    return out[:count], out


def active_rms(x: np.ndarray) -> float:
    """RMS over 20 ms frames within 40 dB of the loudest (speech, not pauses)."""
    f = 320
    n = x.size // f
    if n == 0:
        return float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    e = (x[: n * f].reshape(n, f) ** 2).mean(axis=1)
    keep = e >= e.max() * 1e-4
    return float(np.sqrt(e[keep].mean()) + 1e-9)


def make_noise(kind: str, n: int, rng: np.random.Generator, pool: list[dict], own_id: str) -> np.ndarray:
    if kind == "white":
        x = rng.standard_normal(n)
    elif kind == "brown":
        from scipy.signal import lfilter

        x = lfilter([1.0], [1.0, -0.97], rng.standard_normal(n))
    elif kind == "babble":
        x = np.zeros(n)
        others = [p for p in pool if p["id"] != own_id]
        for k in rng.choice(len(others), size=5, replace=False):
            a = others[int(k)]["audio"].astype(np.float64)
            a = a / active_rms(a)
            reps = int(np.ceil((n + SR) / a.size))
            a = np.tile(a, reps)
            off = int(rng.integers(0, a.size - n))
            x += a[off: off + n]
    elif kind == "keyboard":
        x = np.zeros(n)
        t = 0
        while True:
            t += int(rng.exponential(SR / 8))  # ~8 keys/s
            if t >= n:
                break
            m = int(SR * rng.uniform(0.004, 0.015))
            burst = rng.standard_normal(m) * np.exp(-np.linspace(0, 6, m)) * rng.uniform(0.5, 1.5)
            x[t: t + m] += burst[: max(0, min(m, n - t))]
    else:
        raise ValueError(kind)
    x = x - x.mean()
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def mix(utt: dict, cond: str, pool: list[dict]) -> np.ndarray:
    if cond == "clean":
        return utt["audio"]
    kind, snr = cond.rsplit("@", 1)
    seed = zlib.crc32(f"{utt['id']}|{cond}".encode())  # stable across processes
    rng = np.random.default_rng(seed)
    noise = make_noise(kind, utt["audio"].size, rng, pool, utt["id"])
    level = active_rms(utt["audio"]) / (10 ** (float(snr) / 20))
    y = utt["audio"].astype(np.float64) + noise * level
    peak = np.abs(y).max()
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


# -------------------------------------------------------------- models ----
def make_denoiser(name: str, threads: int):
    import sherpa_onnx as so

    if name == "none":
        return None
    base, _, lim = name.partition("@")
    if base == "gtcrn":
        model = so.OfflineSpeechDenoiserModelConfig(
            gtcrn=so.OfflineSpeechDenoiserGtcrnModelConfig(model=str(DEN / "gtcrn_simple.onnx")), num_threads=threads)
    else:
        model = so.OfflineSpeechDenoiserModelConfig(
            dpdfnet=so.OfflineSpeechDenoiserDpdfNetModelConfig(
                model=str(DEN / f"{base}.onnx"), attenuation_limit_db=float(lim or 0.0)),
            num_threads=threads)
    return so.OfflineSpeechDenoiser(so.OfflineSpeechDenoiserConfig(model=model))


def denoise(den, audio: np.ndarray) -> np.ndarray:
    if den is None:
        return audio
    out = den.run(audio, SR)
    y = np.asarray(out.samples, dtype=np.float32)
    if out.sample_rate != SR:
        raise SystemExit(f"denoiser returned {out.sample_rate} Hz")
    return y


def make_asr(name: str, threads: int):
    import sherpa_onnx as so

    if name == "zipformer":
        return so.OfflineRecognizer.from_transducer(
            encoder=str(ZIP / "encoder-epoch-99-avg-1.int8.onnx"),
            decoder=str(ZIP / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(ZIP / "joiner-epoch-99-avg-1.int8.onnx"),
            tokens=str(ZIP / "tokens.txt"), num_threads=threads)
    if name == "sensevoice":
        return so.OfflineRecognizer.from_sense_voice(
            model=str(SV / "model.int8.onnx"), tokens=str(SV / "tokens.txt"),
            num_threads=threads, language="ja", use_itn=True)
    raise ValueError(name)


def recognize(asr, name: str, audio: np.ndarray) -> str:
    from sherpa_embed_asr.textpost import convert_numerals

    pad = np.zeros(int(0.3 * SR), dtype=np.float32)  # engine: asr_lead_pad / min length
    s = asr.create_stream()
    s.accept_waveform(SR, np.concatenate([pad, audio, pad]))
    asr.decode_stream(s)
    text = s.result.text
    return convert_numerals(text, "digits") if name == "zipformer" else text


# ---------------------------------------------------------------- work ----
def _job(args) -> dict:
    cond, den_name, asrs, count, cache, threads, tag = args
    key = (CACHE / tag if tag else CACHE) / f"{cond}__{den_name}.json"
    if key.exists():
        done = json.loads(key.read_text(encoding="utf-8"))
        if done.get("count") == count and set(asrs) <= set(done["hyp"]):
            return done
    utts, pool = load_corpus(Path(cache), count)
    den = make_denoiser(den_name, threads)
    out = {"cond": cond, "denoiser": den_name, "count": count, "hyp": {}, "wall": {}, "audio_sec": 0.0}
    wav = []
    t_den = 0.0
    for u in utts:
        x = mix(u, cond, pool)
        t0 = time.perf_counter()
        y = denoise(den, x)
        t_den += time.perf_counter() - t0
        wav.append(y)
        out["audio_sec"] += x.size / SR
    out["wall"]["denoise"] = t_den
    for a in asrs:
        asr = make_asr(a, threads)
        hyp = []
        t0 = time.perf_counter()
        for y in wav:
            hyp.append(recognize(asr, a, y))
        out["wall"][a] = time.perf_counter() - t0
        out["hyp"][a] = hyp
        del asr
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def score(res: dict, refs: list[str]) -> dict:
    from sherpa_embed_asr.cer import character_error_ops

    out = {}
    for a, hyps in res["hyp"].items():
        errs = total = 0
        for r, h in zip(refs, hyps):
            ops = character_error_ops(r, h)
            errs += ops.sub + ops.delete + ops.ins
            total += ops.ref_chars
        out[a] = {"cer": errs / max(1, total), "rtf_asr": res["wall"][a] / res["audio_sec"]}
    out["rtf_denoise"] = res["wall"]["denoise"] / res["audio_sec"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / ".cache" / "reazon_gate"))
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--tag", default="", help="result cache subfolder (one per corpus), e.g. jvnv")
    ap.add_argument("--conds", default="clean,brown@10,brown@5,brown@0,white@10,white@5,babble@10,babble@5,babble@0,keyboard@5")
    ap.add_argument("--denoisers", default="none,gtcrn,dpdfnet_baseline,dpdfnet2,dpdfnet4")
    ap.add_argument("--asr", default="zipformer,sensevoice")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 0))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=str(REPO / ".cache" / "eval_gate" / "noise_robustness.json"))
    a = ap.parse_args()
    conds = a.conds.split(",")
    dens = a.denoisers.split(",")
    asrs = a.asr.split(",")
    utts, _ = load_corpus(Path(a.cache), a.count)
    refs = [u["text"] for u in utts]
    jobs = [(c, d, asrs, a.count, a.cache, a.threads, a.tag) for c in conds for d in dens]
    rows = []
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for res in ex.map(_job, jobs):
            sc = score(res, refs)
            row = {"cond": res["cond"], "denoiser": res["denoiser"], **{k: v for k, v in sc.items()}}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"count": a.count, "audio_sec": sum(u["audio"].size for u in utts) / SR,
                                       "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    # table: CER per ASR × denoiser per condition
    for asr in asrs:
        print(f"\n== {asr} CER% (rows: condition, cols: denoiser)")
        print("cond".ljust(12) + "".join(d.ljust(18) for d in dens))
        for c in conds:
            cells = []
            for d in dens:
                r = next(x for x in rows if x["cond"] == c and x["denoiser"] == d)
                cells.append(f"{100 * r[asr]['cer']:.2f}".ljust(18))
            print(c.ljust(12) + "".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
