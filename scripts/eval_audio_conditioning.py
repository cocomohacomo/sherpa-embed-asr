#!/usr/bin/env python3
"""Input conditioning before the Zipformer (docs/AUDIO_CONDITIONING.md): CER by
degradation x conditioning variant.

Per utterance, offline (no VAD), the product Zipformer (int8, greedy) — the
same set-up as scripts/eval_noise_robustness.py, whose noises are reused.

Degradations (what the DSP stages are meant for, plus ordinary noise as a
"do no harm" check):

* ``level-40`` / ``level-50``  active speech at -40 / -50 dBFS, 16-bit quantized
* ``dc``                       DC offset of 0.1
* ``hum50@0`` / ``hum60@10``   mains hum with 2 harmonics, dB below active speech
* ``rumble@0`` / ``rumble@-10`` noise below 80 Hz (handling, HVAC), SNR dB
* ``clip``                     +18 dB and clipped at full scale
* ``brown@5`` / ``white@5`` / ``babble@5``  ordinary noise (no stage targets it)

Variants: ``none`` (A), ``hpf`` (B: high-pass 60 Hz), ``hpf+gain`` (C),
``full`` (D: + conditional notch), ``hpf80`` (B at 80 Hz).

    python scripts/eval_audio_conditioning.py --count 100 --jobs 4
    python scripts/eval_audio_conditioning.py --engine --jobs 4   # sessions through the engine (VAD)

``--engine``: ReazonSpeech utterances joined into sessions of 20 (0.3-1.2 s
pauses), degraded as a whole (``level-mixed``: each utterance at its own
level, -50..-20 dBFS), conditioned, streamed through the C++ engine
(VAD + ASR, configs/asr_default.json); CER of the finals, fragments, finals
with no speech under them, and finals per session.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))
SR = 16000

CONDS = "clean,level-40,level-50,dc,hum50@0,hum60@10,rumble@0,rumble@-10,clip,brown@5,white@5,babble@5"
VARIANTS = "none,hpf,hpf80,hpf+gain,full"


def degrade(utt: dict, cond: str, pool: list[dict]) -> np.ndarray:
    from eval_noise_robustness import active_rms, mix

    x = utt["audio"].astype(np.float64)
    rng = np.random.default_rng(zlib.crc32(f"{utt['id']}|{cond}".encode()))
    if cond == "clean":
        y = x
    elif cond.startswith("level"):
        target = float(cond.split("level")[1])
        y = x * (10 ** (target / 20) / active_rms(x))
        y = np.round(y * 32767) / 32767  # what a 16-bit capture of a quiet mic gives
    elif cond == "dc":
        y = x + 0.1
    elif cond.startswith("hum"):
        f0 = float(cond[3:5])
        rel = float(cond.split("@")[1])
        t = np.arange(x.size) / SR
        ph = rng.uniform(0, 2 * np.pi, 3)
        h = sum(a * np.sin(2 * np.pi * f0 * k * t + p) for k, a, p in zip((1, 2, 3), (1.0, 0.5, 0.3), ph))
        h = h / np.sqrt(np.mean(h ** 2))
        y = x + h * active_rms(x) * 10 ** (-rel / 20)
    elif cond.startswith("rumble"):
        from scipy.signal import butter, sosfilt

        snr = float(cond.split("@")[1])
        n = sosfilt(butter(4, 80, "low", fs=SR, output="sos"), rng.standard_normal(x.size + SR))[SR:]
        n = n / np.sqrt(np.mean(n ** 2))
        y = x + n * active_rms(x) * 10 ** (-snr / 20)
    elif cond == "clip":
        y = x * 10 ** (18 / 20)
    else:
        return mix(utt, cond, pool)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def variant_params(v: str):
    from sherpa_embed_asr.audio_conditioning import ConditioningParams

    if v == "none":
        return None
    if v == "hpf":
        return ConditioningParams(gain=False, notch=False)
    if v == "hpf80":
        return ConditioningParams(hpf_hz=80.0, gain=False, notch=False)
    if v == "hpf+gain":
        return ConditioningParams(notch=False)
    if v == "gain":
        return ConditioningParams(hpf_hz=0.0, notch=False)
    if v.startswith("hpf") and v[3:].isdigit() and v != "hpf80":
        return ConditioningParams(hpf_hz=float(v[3:]), notch=False)
    if v == "full":
        return ConditioningParams(notch=True)
    if v.startswith("hpf+gain") and v != "hpf+gain":
        return ConditioningParams(notch=False, max_gain_db=float(v[8:]))
    raise ValueError(v)


_ASR = None


def _job(args) -> dict:
    cond, variant, count, cache = args
    global _ASR
    from eval_noise_robustness import load_corpus, make_asr, recognize
    from sherpa_embed_asr.audio_conditioning import AudioConditioner

    if _ASR is None:
        _ASR = make_asr("zipformer", 1)
    utts, pool = load_corpus(Path(cache), count)
    hyps, info, dsp = [], [], 0.0
    p = variant_params(variant)
    for u in utts:
        x = degrade(u, cond, pool)
        if p is not None:
            c = AudioConditioner(p)
            t0 = time.perf_counter()
            x = np.concatenate([c.process(x), c.flush()])
            dsp += time.perf_counter() - t0
            info.append({"gain_db": round(c.gain_db, 1), "hum": c.hum_hz, "clipped": c.clipped})
        hyps.append(recognize(_ASR, "zipformer", x))
    return {"cond": cond, "variant": variant, "hyps": hyps, "info": info,
            "audio_sec": sum(u["audio"].size for u in utts) / SR, "dsp_sec": dsp}


def cer(hyps: list[str], refs: list[str]) -> float:
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    e = n = 0
    for h, r in zip(hyps, refs):
        o = character_error_ops(normalize_for_cer(r), normalize_for_cer(h))
        e += o.sub + o.ins + o.delete
        n += o.ref_chars
    return e / max(1, n)


ENGINE_CONDS = "clean,level-40,level-50,level-mixed,dc,hum50@0,rumble@-10,clip,brown@10"


def degrade_session(sess, cond: str):
    """A corpus_eval Session degraded as a whole (same recipes as degrade())."""
    from eval_noise_robustness import active_rms

    x = sess.audio.astype(np.float64)
    rng = np.random.default_rng(zlib.crc32(f"{sess.name}|{cond}".encode()))
    speech = np.concatenate([x[int(a * SR): int(b * SR)] for a, b, _ in sess.spans])
    if cond == "level-mixed":
        y = x.copy()
        for a, b, _ in sess.spans:
            i, j = int(a * SR), int(b * SR)
            y[i:j] *= 10 ** (rng.uniform(-50, -20) / 20) / active_rms(x[i:j])
        y = np.round(np.clip(y, -1, 1) * 32767) / 32767
    elif cond.startswith("brown"):
        from scipy.signal import lfilter

        n = lfilter([1.0], [1.0, -0.97], rng.standard_normal(x.size))
        n /= np.sqrt(np.mean(n ** 2))
        y = x + n * active_rms(speech) * 10 ** (-float(cond.split("@")[1]) / 20)
    else:
        u = {"id": sess.name, "audio": x}
        y = degrade({**u, "audio": x}, cond, []).astype(np.float64)
        if cond.startswith("level"):  # degrade() measured the whole session (pauses too): use speech
            y = x * (10 ** (float(cond.split("level")[1]) / 20) / active_rms(speech))
            y = np.round(np.clip(y, -1, 1) * 32767) / 32767
    return np.clip(y, -1, 1).astype(np.float32)


def _engine_job(args) -> dict:
    cond, variant, cache, per_session = args
    from sherpa_embed_asr.audio_conditioning import AudioConditioner
    from sherpa_embed_asr.corpus_eval import build_sessions, run_session, score_session
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs" / "asr_default.json").resolve(REPO)
    cfg.num_threads_asr = 1
    if variant.startswith("native"):  # the engine's own conditioning (C++), on / off
        return _native_job(cond, variant, cache, per_session, cfg)
    p = variant_params(variant)
    scores, info = [], []
    for s in build_sessions(Path(cache), per_session=per_session):
        s.audio = degrade_session(s, cond)
        if p is not None:
            c = AudioConditioner(p)
            s.audio = np.concatenate([c.process(s.audio), c.flush()])
            info.append({"gain_db": round(c.gain_db, 1), "hum": c.hum_hz})
        r = run_session(s, cfg)
        scores.append(score_session(s, r["finals"]))
    return {"cond": cond, "variant": variant, "scores": scores, "info": info}


def _native_job(cond, variant, cache, per_session, cfg) -> dict:
    from sherpa_embed_asr.corpus_eval import build_sessions, score_session
    from sherpa_embed_asr.native_engine import NativeStreamingAsr

    opts = "audio_conditioning=0" if variant == "native-off" else ""
    scores, info = [], []
    for s in build_sessions(Path(cache), per_session=per_session):
        s.audio = degrade_session(s, cond)
        finals: list[dict] = []
        eng = NativeStreamingAsr(cfg, on_event=lambda e: e.get("type") == "final" and finals.append(e),
                                 native_options=opts, seibunka=False, correction=False)
        eng.init()
        try:
            for i in range(0, s.audio.size, 1600):
                eng.push_pcm(s.audio[i: i + 1600])
            eng.flush()
            st = json.loads(eng._read_text(eng._lib.asr_engine_stats_json) or "{}")  # noqa: SLF001
            info.append({"gain_db": st.get("audio_gain_db"), "hum": st.get("audio_hum_hz")})
        finally:
            eng.close()
        scores.append(score_session(s, finals))
    return {"cond": cond, "variant": variant, "scores": scores, "info": info}


def engine_main(a) -> int:
    tasks = [(c, v, a.cache, 20) for c in a.conds.split(",") for v in a.variants.split(",")]
    res = {}
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_engine_job, tasks):
            res[(r["cond"], r["variant"])] = r
    variants = a.variants.split(",")
    print("cond".ljust(12) + "".join(v.rjust(22) for v in variants) + "   (CER % / fragments / phantom finals)")
    table = {}
    for c in a.conds.split(","):
        row = {}
        for v in variants:
            sc = res[(c, v)]["scores"]
            err = sum(x["sub"] + x["ins"] + x["del"] for x in sc)
            n = sum(x["ref_chars"] for x in sc)
            row[v] = {"cer": round(100 * err / max(1, n), 2), "fragments": sum(x["fragments"] for x in sc),
                      "phantom": sum(x["phantom_finals"] for x in sc), "finals": sum(x["finals"] for x in sc)}
        table[c] = row
        print(c.ljust(12) + "".join(f"{row[v]['cer']:12.2f} /{row[v]['fragments']:3d} /{row[v]['phantom']:3d}" for v in variants))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"engine": table}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def main() -> int:
    from eval_noise_robustness import load_corpus

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", default=str(REPO / ".cache" / "reazon_gate"))
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--conds", default=CONDS)
    ap.add_argument("--variants", default=VARIANTS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--engine", action="store_true")
    a = ap.parse_args()
    if a.engine:
        if a.conds == CONDS:
            a.conds = ENGINE_CONDS
        if a.variants == VARIANTS:
            a.variants = "none,hpf,hpf+gain,full"
        a.out = a.out or REPO / ".cache" / "eval_gate" / "audio_conditioning_engine.json"
        return engine_main(a)
    a.out = a.out or REPO / ".cache" / "eval_gate" / "audio_conditioning.json"
    utts, _ = load_corpus(Path(a.cache), a.count)
    refs = [u["text"] for u in utts]
    tasks = [(c, v, a.count, a.cache) for c in a.conds.split(",") for v in a.variants.split(",")]
    res = {}
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(_job, tasks):
            res[(r["cond"], r["variant"])] = r
    variants = a.variants.split(",")
    table = {}
    print("cond".ljust(12) + "".join(v.rjust(10) for v in variants) + "   (CER %, gain dB / hum on)")
    for c in a.conds.split(","):
        row = {v: round(cer(res[(c, v)]["hyps"], refs) * 100, 2) for v in variants}
        full = res.get((c, "full"))
        extra = ""
        if full and full["info"]:
            g = np.mean([i["gain_db"] for i in full["info"]])
            hum = np.mean([i["hum"] > 0 for i in full["info"]])
            extra = f"   gain {g:+.1f} hum {hum:.0%}"
        print(c.ljust(12) + "".join(f"{row[v]:10.2f}" for v in variants) + extra)
        table[c] = row
    dsp = sum(r["dsp_sec"] for r in res.values() if r["variant"] == "full")
    aud = sum(r["audio_sec"] for r in res.values() if r["variant"] == "full")
    print(f"python reference DSP RTF (full): {dsp / max(1e-9, aud):.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"table": table, "corpus": a.cache, "count": a.count,
                                 "detail": {f"{c}|{v}": r["info"] for (c, v), r in res.items()}},
                                ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
