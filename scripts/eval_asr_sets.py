#!/usr/bin/env python3
"""CER of the C++ engine per data set and per set of native options (docs/ASR_SEARCH.md).

    python scripts/eval_asr_sets.py make --out .cache/eval/asr        # needs scripts/fetch_*.py data
    python scripts/eval_asr_sets.py run --in .cache/eval/asr --variants "new=;sherpa=asr_native_decode=0"

``make`` strings single utterances into meetings: broadcast speech and read speech
(fetch_eval_ds_server.py) with gaps of 0-1.5 s (--gap) at 0 to -18 dB, acted speech (JVNV), and copies of
each in babble and in pink noise; with --music (a directory of 16 kHz mono wav files) also under
music 5 dB below and 5 dB above the speech's mean level, and the music alone (``nospeech``: every
character is a false one; docs/BGM.md). ``run`` decodes them with asr_events_jsonl as fast as it goes
(finals only) and prints substitutions / insertions / deletions per 100 characters of the human
reference. The audio is fetched at run time and never stored in the repository.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
SR = 16000


def read(p: Path) -> np.ndarray:
    with wave.open(str(p)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def write(p: Path, x: np.ndarray, turns: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(p), "wb") as w:
        w.setparams((1, 2, SR, 0, "NONE", ""))
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    p.with_suffix(".json").write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfft(rng.standard_normal(n))
    f /= np.sqrt(np.maximum(np.arange(f.size), 20))
    x = np.fft.irfft(f, n)
    return (x / np.sqrt(np.mean(x ** 2))).astype(np.float32)


def make(a: argparse.Namespace) -> int:
    rng = np.random.default_rng(20261224)
    sources: dict[str, list[tuple[Path, str]]] = {}
    for spec in a.source:
        name, man = spec.split("=", 1)
        text = Path(man).read_text(encoding="utf-8")
        rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines()]
        sources[name] = [(Path(man).parent / r["wav"], r["text"]) for r in rows if r.get("ok", True)]
    babble = np.concatenate([read(p) for p, _ in next(iter(sources.values()))[:60]])
    music = [x / np.sqrt(np.mean(x ** 2)) for x in map(read, sorted(a.music.glob("*.wav")))] if a.music else []
    for name, rows in sources.items():
        rows = [rows[i] for i in rng.permutation(len(rows))]
        for f, at in enumerate(range(0, len(rows), a.per_file)):
            parts, turns, t = [np.zeros(SR // 2, np.float32)], [], 0.5
            for p, text in rows[at: at + a.per_file]:
                x = read(p)
                x = x * (0.1 / max(1e-4, float(np.sqrt(np.mean(x ** 2))))) * 10 ** (rng.uniform(-18, 0) / 20)
                turns.append({"start": round(t, 3), "end": round(t + x.size / SR, 3), "text": text})
                gap = np.zeros(int(rng.uniform(*a.gap) * SR), np.float32)
                parts += [x, gap]
                t += (x.size + gap.size) / SR
            x = np.concatenate([*parts, np.zeros(SR, np.float32)])
            x += 1e-4 * pink(x.size, rng)
            write(a.out / name / f"{name}{f:02d}.wav", x, turns)
            level = float(np.sqrt(np.mean(x ** 2)))
            k = int(rng.integers(0, babble.size))
            talk = sum(np.roll(babble, k * j)[np.arange(x.size) % babble.size] for j in range(1, 7))
            write(a.out / f"{name}-babble" / f"{name}{f:02d}.wav", x + talk * level * 10 ** (-12 / 20) / np.sqrt(np.mean(talk ** 2)), turns)
            write(a.out / f"{name}-noise" / f"{name}{f:02d}.wav", x + pink(x.size, rng) * level * 10 ** (-8 / 20), turns)
            for snr in (5, -5) if music else ():
                m = np.resize(music[f % len(music)], x.size) * level * 10 ** (-snr / 20)
                write(a.out / f"{name}-music{snr:+d}" / f"{name}{f:02d}.wav", x + m, turns)
    for f, m in enumerate(music):
        write(a.out / "nospeech" / f"music{f:02d}.wav", m[: 90 * SR] * 0.06, [])
    return 0


def tool() -> Path:
    for d in ("build", "build/Release"):
        for n in ("asr_events_jsonl", "asr_events_jsonl.exe"):
            if (REPO / d / n).is_file():
                return REPO / d / n
    raise SystemExit("build asr_events_jsonl first")


def one(job: tuple[str, str, Path]) -> tuple[str, str, list[int], float, float]:
    from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer

    variant, options, wav = job
    src, tmp = wav, None
    if m := re.search(r"(?:^|;)wav_rate=(\d+)", options):  # the same audio at another rate: the engine's own conversion
        from fractions import Fraction

        from scipy.signal import resample_poly

        options, rate = options.replace(m.group(0), ""), int(m.group(1))
        f = Fraction(rate, SR)
        tmp = src = wav.with_name(f".{wav.stem}.{variant}.tmp")
        with wave.open(str(src), "wb") as w:
            w.setparams((1, 2, rate, 0, "NONE", ""))
            w.writeframes((np.clip(resample_poly(read(wav), f.numerator, f.denominator), -1, 1) * 32767).astype("<i2").tobytes())
    t = time.time()
    p = subprocess.run([str(tool()), str(src), "--options", f"root={REPO};config={REPO / 'configs/asr_diarization.json'};emit_partials=0;{options}"],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    wall = time.time() - t
    if tmp:
        tmp.unlink()
    if "unknown options ignored" in p.stderr + p.stdout:  # the variant would silently be the default
        raise SystemExit(f"{variant}: {next(x for x in (p.stderr + p.stdout).splitlines() if 'unknown options' in x)}")
    ev = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    hyp = "".join(e.get("text") or "" for e in ev if e["type"] == "final")
    ref = "".join(x["text"] for x in json.loads(wav.with_suffix(".json").read_text(encoding="utf-8")))
    ops = character_error_ops(ref, hyp)
    with wave.open(str(wav)) as w:
        sec = w.getnframes() / SR
    return variant, wav.parent.name, [len(normalize_for_cer(ref)), ops.sub, ops.ins, ops.delete], sec, wall


def run(a: argparse.Namespace) -> int:
    variants = [v.strip().split("=", 1) for v in re.split(r"[;\n]", a.variants) if v.strip()]
    wavs = sorted(a.inp.glob("*/*.wav"))
    jobs = [(n, o.replace(",", ";"), w) for w in wavs for n, o in variants]
    acc: dict[tuple[str, str], np.ndarray] = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for v, s, ops, sec, wall in ex.map(one, jobs):
            for key in ((s, v), ("ALL", v)):
                acc[key] = acc.get(key, np.zeros(6)) + np.array([*ops, sec, wall])
    print(f"{'set':18s} {'variant':14s} {'chars':>6s} {'CER':>7s} {'sub':>6s} {'ins':>6s} {'del':>6s}")
    for s in sorted({k[0] for k in acc}, key=lambda x: (x == "ALL", x)):
        for v, _ in variants:
            n, su, i, d, sec, wall = acc[(s, v)]
            if not n:
                print(f"{s:18s} {v:14s} {int(i)} false characters in {sec:.0f} s")
                continue
            print(f"{s:18s} {v:14s} {int(n):6d} {100 * (su + i + d) / n:6.2f}% {100 * su / n:6.2f} {100 * i / n:6.2f} {100 * d / n:6.2f}"
                  + (f"   {sec:.0f} s, wall/audio {wall / sec:.3f} with {a.jobs} jobs" if s == "ALL" else ""))
    if a.report:
        a.report.write_text(json.dumps([[*k, *x.tolist()] for k, x in acc.items()]), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--source", action="append", default=[], metavar="NAME=MANIFEST", required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--per-file", type=int, default=25)
    m.add_argument("--gap", type=float, nargs=2, default=(0.0, 1.5), metavar=("MIN", "MAX"),
                   help="silence between utterances (s); 0.05 0.3 = one voice after the other without a pause the VAD ends on")
    m.add_argument("--music", type=Path, help="directory of 16 kHz mono music (wav): the music conditions")
    r = sub.add_parser("run")
    r.add_argument("--in", dest="inp", type=Path, required=True)
    r.add_argument("--variants", default="new=", help="name=key=value,key=value;name2=... ; wav_rate=48000: the audio pushed at that rate")
    r.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    r.add_argument("--report", type=Path)
    a = ap.parse_args()
    return make(a) if a.cmd == "make" else run(a)


if __name__ == "__main__":
    raise SystemExit(main())
