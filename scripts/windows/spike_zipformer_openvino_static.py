#!/usr/bin/env python3
"""Phase 6 spike: OfflineRecognizer on static-T Zipformer + OpenVINO EP.

Prerequisites:
  1. ``.\\\\scripts\\\\windows\\\\build_sherpa_openvino.ps1`` (ready.json)
  2. ``.\\\\scripts\\\\windows\\\\switch_sherpa_ort.ps1 -Mode OpenVino``
  3. ``python scripts/windows/make_zipformer_encoder_static.py``
  4. ``$env:SHERPA_ONNX_OPENVINO=1``; do **not** preload pip openvino

Pads / trims PCM so fbank length matches static T (default 3000 ≈ 30 s).

Example::

    $env:SHERPA_ONNX_OPENVINO='1'
    call .\\\\third_party\\\\sherpa_openvino\\\\env.bat
    C:\\\\py311\\\\python.exe scripts/windows/spike_zipformer_openvino_static.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_wav_mono16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"expected 16 kHz wav, got {sr}")
    return pcm


def _pad_to_frames(pcm: np.ndarray, target_frames: int) -> np.ndarray:
    """Pad/trim PCM so knf-style 25 ms / 10 ms fbank yields ``target_frames``.

    sherpa Offline fbank: frame_length=400, frame_shift=160 (16 kHz).
    ``nframes = (nsamples - 400) // 160 + 1`` when nsamples >= 400.
    """
    frame_length = 400
    frame_shift = 160
    need = frame_length + (target_frames - 1) * frame_shift
    if need <= 0:
        raise ValueError("target_frames too small")
    if len(pcm) >= need:
        return pcm[:need].astype(np.float32, copy=False)
    out = np.zeros(need, dtype=np.float32)
    out[: len(pcm)] = pcm
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=_repo_root())
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="Input wav (default: testdata/fixtures/mic_clip_5s.wav)",
    )
    parser.add_argument("--t", type=int, default=3000)
    parser.add_argument(
        "--provider",
        default="openvino:configs/openvino-cpu.config",
    )
    parser.add_argument(
        "--encoder",
        type=Path,
        default=None,
        help="Static encoder ONNX (default: *.staticT{T}.onnx)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root / "python"))

    # Official isolation: pin sherpa ORT; never import pip openvino here.
    from sherpa_embed_asr.dll_guard import ensure_native_isolation
    from sherpa_embed_asr.sherpa_openvino import ensure_sherpa_openvino

    iso = ensure_native_isolation()
    ov_env = ensure_sherpa_openvino()
    print("dll_guard", json.dumps(iso, ensure_ascii=False))
    print("sherpa_openvino", json.dumps(ov_env, ensure_ascii=False))

    if os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() != "1":
        print(
            "ERROR: set SHERPA_ONNX_OPENVINO=1 and call env.bat "
            "(and switch_sherpa_ort -Mode OpenVino)",
            file=sys.stderr,
        )
        return 2

    model_dir = root / "models" / (
        "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    )
    encoder = args.encoder or (
        model_dir / f"encoder-epoch-99-avg-1.int8.staticT{args.t}.onnx"
    )
    encoder = encoder if encoder.is_absolute() else (root / encoder)
    if not encoder.is_file():
        print(
            f"ERROR missing static encoder: {encoder}\n"
            "Run: python scripts/windows/make_zipformer_encoder_static.py",
            file=sys.stderr,
        )
        return 2

    wav = args.wav or (root / "testdata" / "fixtures" / "mic_clip_5s.wav")
    wav = wav if wav.is_absolute() else (root / wav)
    pcm = _pad_to_frames(_load_wav_mono16k(wav), args.t)

    from sherpa_embed_asr.pipeline import resolve_provider_string

    provider = resolve_provider_string(args.provider, root)
    print(f"provider={provider}")
    print(f"encoder={encoder}")
    print(f"pcm_samples={len(pcm)} (~{len(pcm)/16000:.3f}s) target_T={args.t}")

    import sherpa_onnx

    t_init = time.perf_counter()
    try:
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(model_dir / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(model_dir / "joiner-epoch-99-avg-1.int8.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=2,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider=provider,
            debug=False,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"INIT_FAIL {type(exc).__name__}: {exc}")
        return 1
    init_s = time.perf_counter() - t_init
    print(f"INIT_OK {init_s:.2f}s")

    stream = rec.create_stream()
    t_dec = time.perf_counter()
    stream.accept_waveform(16000, pcm.tolist())
    rec.decode_stream(stream)
    dec_s = time.perf_counter() - t_dec
    text = (stream.result.text or "").strip()
    audio_s = len(pcm) / 16000.0
    rtf = dec_s / audio_s if audio_s > 0 else 0.0
    result = {
        "text": text,
        "init_s": round(init_s, 3),
        "decode_s": round(dec_s, 3),
        "audio_s": round(audio_s, 3),
        "rtf": round(rtf, 4),
        "provider": provider,
        "encoder": str(encoder),
        "SHERPA_ONNX_OPENVINO": os.environ.get("SHERPA_ONNX_OPENVINO"),
        "status": "OK" if text else "OK_EMPTY_TEXT",
    }
    out = root / "benchmark_out" / "phase6_ov_static_spike.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
