#!/usr/bin/env python3
"""Spike: OnlineRecognizer + OpenVINO EP (streaming Zipformer).

Phase 6 only covered Offline Zipformer. This checks whether a chunked
online encoder avoids ORT OV EP dynamic-rank INIT_FAIL.

Prerequisites:
  switch_sherpa_ort.py OpenVino
  SHERPA_ONNX_OPENVINO=1 + third_party/sherpa_openvino/env.bat
  Do NOT import pip openvino in this process.

Example (cmd.exe)::

    set SHERPA_ONNX_OPENVINO=1
    call third_party\\sherpa_openvino\\env.bat
    C:\\py311\\python.exe scripts\\windows\\spike_online_zipformer_openvino.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import wave
from pathlib import Path

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_wav_mono16k(path: Path) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n = int(len(pcm) * 16000 / sr)
        idx = np.linspace(0, len(pcm) - 1, n).astype(np.int64)
        pcm = pcm[idx]
        sr = 16000
    return pcm, float(len(pcm) / sr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=_repo_root())
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Online Zipformer dir (default: models/_spike_online/...zh-14M)",
    )
    parser.add_argument("--wav", type=Path, default=None)
    parser.add_argument(
        "--provider",
        default="openvino:configs/openvino-cpu.config",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "python"))

    from sherpa_embed_asr.dll_guard import ensure_native_isolation
    from sherpa_embed_asr.pipeline import resolve_provider_string
    from sherpa_embed_asr.sherpa_openvino import ensure_sherpa_openvino

    iso = ensure_native_isolation()
    ov_env = ensure_sherpa_openvino()
    print("dll_guard", json.dumps(iso, ensure_ascii=False))
    print("sherpa_openvino", json.dumps(ov_env, ensure_ascii=False))

    if os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() != "1":
        print(
            "ERROR: set SHERPA_ONNX_OPENVINO=1 and call env.bat",
            file=sys.stderr,
        )
        return 2

    model_dir = args.model_dir or (
        root
        / "models"
        / "_spike_online"
        / "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23"
    )
    model_dir = model_dir if model_dir.is_absolute() else (root / model_dir)
    enc = model_dir / "encoder-epoch-99-avg-1.int8.onnx"
    dec = model_dir / "decoder-epoch-99-avg-1.int8.onnx"
    joi = model_dir / "joiner-epoch-99-avg-1.int8.onnx"
    tok = model_dir / "tokens.txt"
    for p in (enc, dec, joi, tok):
        if not p.is_file():
            print(f"ERROR missing {p}", file=sys.stderr)
            return 2

    provider = resolve_provider_string(args.provider, root)
    print("provider", provider)
    print("model_dir", model_dir)

    import sherpa_onnx

    print("INIT begin")
    t0 = time.time()
    try:
        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tok),
            encoder=str(enc),
            decoder=str(dec),
            joiner=str(joi),
            num_threads=1,
            provider=provider,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
        )
    except Exception:
        print(f"INIT_FAIL after {time.time() - t0:.3f}s")
        print("ERR_FULL:")
        traceback.print_exc()
        return 1

    print(f"INIT_OK after {time.time() - t0:.3f}s")

    wav = args.wav
    if wav is None:
        wavs = sorted((model_dir / "test_wavs").glob("*.wav"))
        if not wavs:
            print("INIT_OK but no test wav; skip decode")
            return 0
        wav = wavs[0]
    wav = wav if wav.is_absolute() else (root / wav)
    pcm, dur = _load_wav_mono16k(wav)
    print("wav", wav, "dur", round(dur, 3))

    stream = recognizer.create_stream()
    t1 = time.time()
    chunk = 3200
    for i in range(0, len(pcm), chunk):
        stream.accept_waveform(16000, pcm[i : i + chunk])
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    text = recognizer.get_result(stream)
    elapsed = time.time() - t1
    rtf = elapsed / max(dur, 1e-6)
    print("TEXT", repr(text))
    print(
        "ELAPSED",
        round(elapsed, 3),
        "RTF",
        round(rtf, 4),
        "fell_back_hint=check logs for Fallback to cpu",
    )
    print("DONE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
