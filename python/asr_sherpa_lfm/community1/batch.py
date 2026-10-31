"""File / batch community-1 diarization (no suite checkout)."""

from __future__ import annotations

import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .labeler import _to_spk
from .models import default_model_dir, models_ready
from .streaming import Community1Config, PyannoteStreamingDiarizer


@dataclass(frozen=True)
class Community1BatchResult:
    """Turns + wall clock for one vendored community-1 run."""

    turns: list[tuple[float, float, str]]
    elapsed_sec: float
    audio_sec: float
    slice_seconds: float
    model_dir: str
    similarity_threshold: float
    speaker_embedding: str

    @property
    def rtf(self) -> float:
        if self.audio_sec <= 0:
            return 0.0
        return self.elapsed_sec / self.audio_sec

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": "community1",
            "model_dir": self.model_dir,
            "n_turns": len(self.turns),
            "elapsed_sec": self.elapsed_sec,
            "audio_sec": self.audio_sec,
            "rtf": self.rtf,
            "slice_seconds": self.slice_seconds,
            "similarity_threshold": self.similarity_threshold,
            "speaker_embedding": self.speaker_embedding,
            "hypothesis_speakers": len({t[2] for t in self.turns}),
        }


def diarize_pcm_community1(
    pcm: Sequence[float] | np.ndarray,
    sample_rate: int = 16000,
    *,
    model_dir: str | Path | None = None,
    slice_seconds: float = 0.0,
    similarity_threshold: float = 0.2,
    max_speakers: int = 3,
    speaker_embedding: str = "encoder_mean",
    num_threads: int = 2,
) -> Community1BatchResult:
    """Run vendored ``PyannoteStreamingDiarizer`` on mono PCM."""
    md = Path(model_dir) if model_dir else default_model_dir()
    need_proj = speaker_embedding == "community1"
    if not models_ready(md, need_projection=need_proj):
        from .models import missing_files

        raise FileNotFoundError(
            "community-1 models missing: "
            + ", ".join(missing_files(md, need_projection=need_proj))
        )
    if sample_rate != 16000:
        raise ValueError(f"community-1 expects 16 kHz, got {sample_rate}")

    audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
    audio_sec = float(audio.size) / 16000.0
    cfg = Community1Config(
        max_speakers=max(1, min(3, int(max_speakers) or 3)),
        similarity_threshold=float(similarity_threshold),
        speaker_embedding=speaker_embedding,
        num_threads=int(num_threads),
        model_dir=str(md),
    )
    width = int(slice_seconds * 16000) if slice_seconds > 0 else 0
    turns: list[tuple[float, float, str]] = []
    diarizer = PyannoteStreamingDiarizer(cfg)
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
                        _to_spk(str(turn.speaker)),
                    )
                )
    finally:
        diarizer.close()
    elapsed = time.perf_counter() - t0
    return Community1BatchResult(
        turns=turns,
        elapsed_sec=elapsed,
        audio_sec=audio_sec,
        slice_seconds=float(slice_seconds),
        model_dir=str(md),
        similarity_threshold=float(similarity_threshold),
        speaker_embedding=speaker_embedding,
    )


def diarize_wav_community1(
    wav_path: str | Path,
    *,
    model_dir: str | Path | None = None,
    slice_seconds: float = 0.0,
    similarity_threshold: float = 0.2,
    max_speakers: int = 3,
    speaker_embedding: str = "encoder_mean",
    num_threads: int = 2,
    max_seconds: float | None = None,
) -> Community1BatchResult:
    """Load 16-bit PCM WAV and run community-1 batch diarization."""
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
        pcm = pcm[: int(float(max_seconds) * sr)]
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return diarize_pcm_community1(
        pcm,
        16000,
        model_dir=model_dir,
        slice_seconds=slice_seconds,
        similarity_threshold=similarity_threshold,
        max_speakers=max_speakers,
        speaker_embedding=speaker_embedding,
        num_threads=num_threads,
    )
