#!/usr/bin/env python3
"""Phase 11/12: fast diarization parameter sweep (VAD + embedding, no ASR).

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


def _short_turn_hit(ref, hyp, mapping, max_sec: float = 1.0) -> float:
    """Share of reference turns <= max_sec covered >=50% by the right voice."""
    to_ref = {h: r for h, r in mapping if r}
    hit = total = 0
    for t0, t1, spk in ref:
        if t1 - t0 > max_sec:
            continue
        total += 1
        cov = sum(
            max(0.0, min(t1, b) - max(t0, a))
            for a, b, h in hyp
            if to_ref.get(h) == spk
        )
        hit += cov >= 0.5 * (t1 - t0)
    return hit / total if total else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/asr_diarization.json"))
    ap.add_argument("--grid", default='{"change_threshold":[0.25,0.3]}')
    ap.add_argument("--embedding-model", type=Path, default=None, help="override config embedding_model")
    ap.add_argument(
        "--segmentation",
        type=Path,
        default=None,
        help="pyannote segmentation-3.0 model.onnx (NumPy) for overlap/aizuchi",
    )
    args = ap.parse_args(argv)
    root = args.root.resolve()
    sys.path.insert(0, str(root / "python"))
    from sherpa_embed_asr.der import parse_rttm, score_regions
    from sherpa_embed_asr.der_eval import _read_wav_f32
    from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer

    cfg = json.loads((root / args.config).read_text(encoding="utf-8"))
    emb_path = root / cfg.get("diarization", {}).get(
        "embedding_model",
        "models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
    )
    if args.embedding_model is not None:
        emb_path = args.embedding_model
    probe = OnlineSpeakerClusterer(DiarizationConfig())
    if not probe.try_load_embedding_model(emb_path):
        raise SystemExit(f"embedding model missing: {emb_path}")
    raw = probe._embedder
    assert raw is not None
    cache: dict[str, np.ndarray] = {}

    emb_stats = {"calls": 0, "sec": 0.0, "audio": 0.0}

    def cached(audio: np.ndarray, sr: int) -> np.ndarray:
        key = hashlib.md5(audio.tobytes()).hexdigest()
        if key not in cache:
            import time as _t

            t = _t.perf_counter()
            cache[key] = raw(audio, sr)
            emb_stats["sec"] += _t.perf_counter() - t
            emb_stats["audio"] += audio.size / sr
            emb_stats["calls"] += 1
        return cache[key]

    seg_cached = None
    if args.segmentation is not None:
        from sherpa_embed_asr.segmentation import PyannoteSegmenter

        seg = PyannoteSegmenter(root / args.segmentation if not args.segmentation.is_absolute() else args.segmentation)
        seg_cache: dict[str, np.ndarray] = {}

        class _CachedSeg:
            def frames(self, audio: np.ndarray) -> np.ndarray:
                key = hashlib.md5(audio.tobytes()).hexdigest()
                if key not in seg_cache:
                    seg_cache[key] = seg.frames(audio)
                return seg_cache[key]

        seg_cached = _CachedSeg()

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
        per: dict[str, dict[str, float]] = {}
        for name, pcm, sr, segs, ref in data:
            clus = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, **kw))
            clus._embedder = cached
            clus._segmenter = seg_cached
            hyp = []
            for a, b in segs:
                for p in clus.label_segment(pcm[a:b], a / sr, sr):
                    s0 = p.speech_start if p.speech_start >= 0 else p.start
                    s1 = p.speech_end if p.speech_end >= 0 else p.end
                    hyp.append(((a + s0) / sr, (a + s1) / sr, p.speaker))
                    for o0, o1, o_spk in p.overlaps:
                        o0, o1 = max(o0, s0), min(o1, s1)
                        if o1 > o0 and o_spk:
                            hyp.append(((a + o0) / sr, (a + o1) / sr, o_spk))
            reg = score_regions(ref, hyp)
            per[name] = {
                "der": reg.all.der,
                "spk": reg.all.hypothesis_speakers,
                "ov_der": reg.overlap.der,
                "ov_p": reg.detection.precision,
                "ov_r": reg.detection.recall,
                "bc": _short_turn_hit(ref, hyp, reg.all.mapping),
            }
        mean = {k: float(np.mean([v[k] for v in per.values()])) for k in next(iter(per.values()))}
        results.append((mean["der"], kw))
        print(
            f"DER={mean['der']:.3f} ovDER={mean['ov_der']:.3f} "
            f"ovP={mean['ov_p']:.2f} ovR={mean['ov_r']:.2f} "
            f"aizuchi_hit={mean['bc']:.2f} {kw}",
            flush=True,
        )
    if emb_stats["audio"]:
        print(f"EMB {emb_path.name}: {emb_stats['calls']} calls, embed RTF {emb_stats['sec'] / emb_stats['audio']:.4f}")
    best = min(results, key=lambda r: r[0])
    print(f"BEST mean DER={best[0]:.3f} {best[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
