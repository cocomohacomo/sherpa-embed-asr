"""Optional batch diarization via local whisper-diarization-suite.

Legacy / A-B path. Product default remains embedding
(``OnlineSpeakerClusterer``). Prefer vendored
``sherpa_embed_asr.community1`` (``der_eval --backend community1``)
when Suite checkout is unavailable.

Does **not** vendor suite models or CC BY-NC samples. Requires:

- ``WHISPER_DIARIZATION_SUITE_ROOT`` (or ``suite_root``) pointing at a
  checkout that already has ``models/diarization/`` ONNX files
- importable ``whisper_diarization_suite`` (``src`` on ``PYTHONPATH`` or
  editable install)
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class SuiteBatchResult:
    """Turns + wall clock for one suite batch diarization run."""

    turns: list[tuple[float, float, str]]
    elapsed_sec: float
    audio_sec: float
    slice_seconds: float
    suite_root: str
    similarity_threshold: float | None

    @property
    def rtf(self) -> float:
        """Wall / audio duration (diarization-only)."""
        if self.audio_sec <= 0:
            return 0.0
        return self.elapsed_sec / self.audio_sec

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable summary (turns omitted; count only)."""
        return {
            "backend": "suite_pyannote_streaming",
            "suite_root": self.suite_root,
            "n_turns": len(self.turns),
            "elapsed_sec": self.elapsed_sec,
            "audio_sec": self.audio_sec,
            "rtf": self.rtf,
            "slice_seconds": self.slice_seconds,
            "similarity_threshold": self.similarity_threshold,
            "hypothesis_speakers": len({t[2] for t in self.turns}),
        }


def resolve_suite_root(suite_root: str | Path | None = None) -> Path:
    """Resolve suite checkout; raise ``FileNotFoundError`` if missing."""
    raw = (
        suite_root
        or os.environ.get("WHISPER_DIARIZATION_SUITE_ROOT")
        or r"D:\DX\whisper-suite"
    )
    root = Path(raw)
    if not root.is_dir():
        raise FileNotFoundError(
            f"suite root not found: {root} "
            "(set WHISPER_DIARIZATION_SUITE_ROOT)"
        )
    return root.resolve()


def _ensure_suite_importable(suite_root: Path) -> None:
    """Prefer installed package; else prepend ``<root>/src``."""
    try:
        import whisper_diarization_suite  # noqa: F401

        return
    except ImportError:
        pass
    src = suite_root / "src"
    if not src.is_dir():
        raise ImportError(
            f"whisper_diarization_suite not importable and missing {src}"
        )
    path = str(src)
    if path not in sys.path:
        sys.path.insert(0, path)


def diarize_pcm_suite(
    pcm: Sequence[float] | np.ndarray,
    sample_rate: int = 16000,
    *,
    suite_root: str | Path | None = None,
    slice_seconds: float = 0.0,
    similarity_threshold: float | None = None,
) -> SuiteBatchResult:
    """Run suite ``PyannoteStreamingDiarizer`` on mono PCM.

    ``slice_seconds`` 0 = one call on the whole buffer (eval_diarization
    style). 30 matches suite product windowing with centroid carry-over.
    """
    root = resolve_suite_root(suite_root)
    _ensure_suite_importable(root)

    from dataclasses import replace

    from whisper_diarization_suite.audio.condition import (
        condition_for_kotoba,
    )
    from whisper_diarization_suite.config import PipelineConfig
    from whisper_diarization_suite.diarization.streaming import (
        PyannoteStreamingDiarizer,
    )

    audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if sample_rate != 16000:
        raise ValueError(
            f"suite diarizer expects 16 kHz, got {sample_rate}"
        )
    audio = condition_for_kotoba(audio, 16000)
    audio_sec = float(audio.size) / 16000.0

    config = PipelineConfig.windows_iris_xe(asr_device="CPU")
    if similarity_threshold is not None:
        config = replace(
            config,
            similarity_threshold=float(similarity_threshold),
        )

    width = int(slice_seconds * 16000) if slice_seconds > 0 else 0
    turns: list[tuple[float, float, str]] = []
    diarizer = PyannoteStreamingDiarizer(config)
    t0 = time.perf_counter()
    try:
        step = width or max(1, audio.size)
        for start in range(0, audio.size, step):
            piece = audio[start : start + step] if width else audio
            offset = start / 16000.0
            for turn in diarizer.diarize(piece, 16000):
                turns.append(
                    (
                        float(turn.start) + offset,
                        float(turn.end) + offset,
                        str(turn.speaker),
                    )
                )
    finally:
        close = getattr(diarizer, "close", None)
        if callable(close):
            close()
    elapsed = time.perf_counter() - t0
    return SuiteBatchResult(
        turns=turns,
        elapsed_sec=elapsed,
        audio_sec=audio_sec,
        slice_seconds=float(slice_seconds),
        suite_root=str(root),
        similarity_threshold=similarity_threshold,
    )


def diarize_wav_suite(
    wav_path: str | Path,
    *,
    suite_root: str | Path | None = None,
    slice_seconds: float = 0.0,
    similarity_threshold: float | None = None,
    max_seconds: float | None = None,
) -> SuiteBatchResult:
    """Load WAV (16-bit PCM) and run suite batch diarization."""
    import wave

    path = Path(wav_path)
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if max_seconds is not None and max_seconds > 0:
        n = int(float(max_seconds) * sr)
        pcm = pcm[:n]
    if sr != 16000:
        # suite load_audio resamples; keep spike simple for 16 kHz fixtures.
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return diarize_pcm_suite(
        pcm,
        16000,
        suite_root=suite_root,
        slice_seconds=slice_seconds,
        similarity_threshold=similarity_threshold,
    )
