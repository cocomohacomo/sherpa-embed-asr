#!/usr/bin/env python3
"""Meeting DER under noise, with and without a front-end denoiser (docs/NOISE_ROBUSTNESS.md).

DER scores speaker labels only, so it isolates what a denoiser does for the
VAD and the speaker embeddings (ASR text is not scored). Each JVNV meeting
(``.cache/eval/ja_meet_gate``) gets noise at an SNR (same generators as
``eval_noise_robustness.py``), optionally runs through the offline denoiser,
then through the native engine exactly like ``refactor_gate.py``'s isolated
mode.

    python scripts/eval_noise_diarization.py --conds white@10,babble@10 \\
        --denoisers none,dpdfnet_baseline,gtcrn
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "scripts"))

import eval_noise_robustness as nr  # noqa: E402
import refactor_gate as rg  # noqa: E402


def noisy(pcm: np.ndarray, cond: str, name: str, pool: list[dict]) -> np.ndarray:
    if cond == "clean":
        return pcm
    kind, snr = cond.rsplit("@", 1)
    rng = np.random.default_rng(zlib.crc32(f"{name}|{cond}".encode()))
    noise = nr.make_noise(kind, pcm.size, rng, pool, "")
    y = pcm.astype(np.float64) + noise * nr.active_rms(pcm) / (10 ** (float(snr) / 20))
    peak = np.abs(y).max()
    return (y * (0.99 / peak) if peak > 0.99 else y).astype(np.float32)


def main() -> int:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.der import parse_rttm

    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="clean,white@10,babble@10")
    ap.add_argument("--denoisers", default="none,dpdfnet_baseline,gtcrn")
    ap.add_argument("--pool", default=str(REPO / ".cache" / "reazon_gate"), help="babble source corpus")
    ap.add_argument("--out", default=str(REPO / ".cache" / "eval_gate" / "noise_diarization.json"))
    a = ap.parse_args()
    _, pool = nr.load_corpus(Path(a.pool), 0)
    files = []
    for wav in sorted(rg.MEET.glob("meet*.wav")):
        pcm, _sr = read_wav(wav)
        files.append((wav.name, pcm, parse_rttm(wav.with_suffix(".rttm")), rg._speakers(wav.with_suffix(".rttm"))))
    rows = []
    for cond in a.conds.split(","):
        for dname in a.denoisers.split(","):
            den = nr.make_denoiser(dname, 2)
            der_w = audio = 0.0
            per = []
            for name, pcm, ref, nspk in files:
                x = nr.denoise(den, noisy(pcm, cond, name, pool))
                col = rg._Collector()
                eng = rg._engine(col, nspk, {})
                rg._push(eng, x)
                eng.close()
                d = rg._score(col, ref, x)
                per.append({"wav": name, "der": d})
                der_w += d * pcm.size
                audio += pcm.size
            row = {"cond": cond, "denoiser": dname, "der_w": der_w / audio, "files": per}
            rows.append(row)
            print(f"{cond:12s} {dname:22s} DER_w={row['der_w']:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
