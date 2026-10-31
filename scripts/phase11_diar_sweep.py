#!/usr/bin/env python3
"""Phase 11: fast diarization parameter sweep (VAD + embedding, no ASR).

Runs Silero VAD once per WAV (same knobs as ``configs/asr_diarization.json``),
caches speaker-embedding calls, then replays
:meth:`OnlineSpeakerClusterer.label_segment` for every grid point and
scores suite-style DER against ``<wav>.rttm``.

Usage::

    python scripts/phase11_diar_sweep.py --root . --wav-dir benchmark_out/real_voice \\
      --grid '{"similarity_threshold":[0.3,0.35,0.4],"change_threshold":[0.25,0.3]}'
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def _vad_segments(pcm: np.ndarray, root: Path, cfg: dict) -> list[tuple[int, int]]:
    import sherpa_onnx

    vad = cfg.get("vad", {})
    vc = sherpa_onnx.VadModelConfig()
    vc.silero_vad.model = str(root / vad.get("model", "models/silero_vad.int8.onnx"))
    vc.silero_vad.threshold = float(vad.get("threshold", 0.35))
    vc.silero_vad.min_silence_duration = float(vad.get("min_silence_duration", 0.25))
    vc.silero_vad.min_speech_duration = float(vad.get("min_speech_duration", 0.1))
    vc.silero_vad.max_speech_duration = float(cfg.get("max_speech_sec", 20))
    vc.sample_rate = 16000
    det = sherpa_onnx.VoiceActivityDetector(vc, buffer_size_in_seconds=120)
    out: list[tuple[int, int]] = []

    def _drain() -> None:
        while not det.empty():
            seg = det.front
            out.append((int(seg.start), int(seg.start) + len(seg.samples)))
            det.pop()

    for i in range(0, pcm.size, 512):
        det.accept_waveform(pcm[i : i + 512])
        _drain()
    det.flush()
    _drain()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/asr_diarization.json"))
    ap.add_argument("--grid", default='{"change_threshold":[0.25,0.3]}')
    args = ap.parse_args(argv)
    root = args.root.resolve()
    sys.path.insert(0, str(root / "python"))
    from asr_sherpa_lfm.der import parse_rttm, score_diarization
    from asr_sherpa_lfm.der_eval import _read_wav_f32
    from asr_sherpa_lfm.diarization import DiarizationConfig, OnlineSpeakerClusterer

    cfg = json.loads((root / args.config).read_text(encoding="utf-8"))
    emb_path = root / cfg.get("diarization", {}).get(
        "embedding_model",
        "models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    )
    probe = OnlineSpeakerClusterer(DiarizationConfig())
    if not probe.try_load_embedding_model(emb_path):
        raise SystemExit(f"embedding model missing: {emb_path}")
    raw = probe._embedder
    assert raw is not None
    cache: dict[str, np.ndarray] = {}

    def cached(audio: np.ndarray, sr: int) -> np.ndarray:
        key = hashlib.md5(audio.tobytes()).hexdigest()
        if key not in cache:
            cache[key] = raw(audio, sr)
        return cache[key]

    data = []
    for wav in sorted(args.wav_dir.glob("*.wav")):
        rttm = wav.with_suffix(".rttm")
        if not rttm.is_file():
            continue
        pcm, sr = _read_wav_f32(wav)
        data.append((wav.stem, pcm, sr, _vad_segments(pcm, root, cfg), parse_rttm(rttm)))
    if not data:
        raise SystemExit(f"no WAV+RTTM pairs under {args.wav_dir}")

    grid = json.loads(args.grid)
    keys = list(grid)
    results = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        kw = dict(zip(keys, vals))
        per: dict[str, tuple[float, int]] = {}
        for name, pcm, sr, segs, ref in data:
            clus = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, **kw))
            clus._embedder = cached
            hyp = []
            for a, b in segs:
                for p in clus.label_segment(pcm[a:b], a / sr, sr):
                    s0 = p.speech_start if p.speech_start >= 0 else p.start
                    s1 = p.speech_end if p.speech_end >= 0 else p.end
                    hyp.append(((a + s0) / sr, (a + s1) / sr, p.speaker))
            score = score_diarization(ref, hyp)
            per[name] = (score.der, score.hypothesis_speakers)
        mean = float(np.mean([v[0] for v in per.values()]))
        results.append((mean, kw))
        detail = " ".join(f"{k}={d:.3f}/{n}" for k, (d, n) in per.items())
        print(f"{mean:.3f} {kw} {detail}", flush=True)
    best = min(results, key=lambda r: r[0])
    print(f"BEST mean DER={best[0]:.3f} {best[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
