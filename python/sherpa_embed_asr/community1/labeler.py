"""Online product adapter: community-1 streaming → ``spk_N`` labels.

Feeds absolute-time PCM (``accept_pcm``) into ``PyannoteStreamingDiarizer``
in **full 10 s windows** (suite-compatible). ASR finals use majority
overlap with completed turns; uncovered spans use embedding fallback
until ``finalize()``.

``der_eval --backend online`` re-labels finals after ``finalize()`` so
file DER tracks batch community-1 quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..diarization import DiarizationConfig, OnlineSpeakerClusterer
from .models import default_model_dir, models_ready
from .streaming import Community1Config, PyannoteStreamingDiarizer


def _to_spk(label: str) -> str:
    """Map suite ``SPEAKER_00`` → product ``spk_0``."""
    if label.startswith("spk_"):
        return label
    if label.startswith("SPEAKER_"):
        try:
            return f"spk_{int(label.split('_', 1)[1])}"
        except ValueError:
            pass
    return label


@dataclass
class Community1OnlineLabeler:
    """Duck-types ``OnlineSpeakerClusterer`` for ``SimulateStreamingAsr``."""

    model_dir: str = ""
    similarity_threshold: float = 0.2
    max_speakers: int = 3
    speaker_memory: int = 50
    speaker_embedding: str = "encoder_mean"
    num_threads: int = 2
    sample_rate: int = 16000
    window_seconds: float = 10.0
    min_overlap_sec: float = 0.12
    fallback_cfg: DiarizationConfig | None = None

    _diarizer: PyannoteStreamingDiarizer | None = field(
        default=None, init=False, repr=False
    )
    _fallback: OnlineSpeakerClusterer | None = field(
        default=None, init=False, repr=False
    )
    _pending: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32),
        init=False,
        repr=False,
    )
    _pending_t0: float = field(default=0.0, init=False, repr=False)
    _cursor_t: float = field(default=0.0, init=False, repr=False)
    _turns: list[tuple[float, float, str]] = field(
        default_factory=list, init=False, repr=False
    )
    _ready: bool = field(default=False, init=False, repr=False)
    _embedder: object | None = field(default=None, init=False, repr=False)
    _finalized: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        md = self.model_dir or str(default_model_dir())
        self.model_dir = md
        need_proj = self.speaker_embedding == "community1"
        self._ready = models_ready(md, need_projection=need_proj)
        fb = self.fallback_cfg or DiarizationConfig(
            enabled=True,
            sample_rate=self.sample_rate,
        )
        self._fallback = OnlineSpeakerClusterer(fb)
        if self._ready:
            cfg = Community1Config(
                max_speakers=max(1, min(3, int(self.max_speakers) or 3)),
                similarity_threshold=float(self.similarity_threshold),
                speaker_memory=int(self.speaker_memory),
                speaker_embedding=self.speaker_embedding,
                num_threads=int(self.num_threads),
                model_dir=md,
            )
            self._diarizer = PyannoteStreamingDiarizer(cfg)
            self._embedder = self._diarizer

    @property
    def backend_name(self) -> str:
        return "community1" if self._ready else "embedding_fallback"

    @property
    def turns(self) -> list[tuple[float, float, str]]:
        """Completed diarization turns (absolute time, ``spk_N``)."""
        return list(self._turns)

    @property
    def speaker_count(self) -> int:
        labels = {t[2] for t in self._turns}
        if labels:
            return len(labels)
        if self._fallback is not None:
            return self._fallback.speaker_count
        return 0

    def try_load_embedding_model(self, path: str | Path) -> bool:
        """Load fallback embedding ONNX (community-1 uses its own ONNX)."""
        if self._fallback is None:
            return self._ready
        loaded = self._fallback.try_load_embedding_model(path)
        return self._ready or loaded

    def accept_pcm(
        self,
        samples: Sequence[float] | np.ndarray,
        absolute_t0: float | None = None,
    ) -> None:
        """Append absolute-time PCM; diarize only full windows."""
        if not self._ready or self._diarizer is None:
            return
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return
        if self._pending.size == 0:
            self._pending_t0 = (
                float(absolute_t0)
                if absolute_t0 is not None
                else self._cursor_t
            )
        self._pending = np.concatenate((self._pending, pcm))
        self._cursor_t = self._pending_t0 + (
            self._pending.size / float(self.sample_rate)
        )
        self._drain_full_windows()

    def _drain_full_windows(self) -> None:
        if self._diarizer is None:
            return
        win = int(self.window_seconds * self.sample_rate)
        while self._pending.size >= win:
            piece = self._pending[:win]
            origin = self._pending_t0
            self._pending = self._pending[win:]
            self._pending_t0 = origin + self.window_seconds
            self._diarize_piece(piece, origin)

    def finalize(self) -> None:
        """Diarize trailing pending once (end of session / file)."""
        if self._finalized:
            return
        self._finalized = True
        self._drain_full_windows()
        if (
            not self._ready
            or self._diarizer is None
            or self._pending.size == 0
        ):
            return
        piece = self._pending
        origin = self._pending_t0
        pending_sec = piece.size / float(self.sample_rate)
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_t0 = origin + pending_sec
        self._diarize_piece(piece, origin)

    def flush_pending(self) -> None:
        """Alias for ``finalize()`` (pipeline flush hook)."""
        self.finalize()

    def _diarize_piece(self, piece: np.ndarray, origin: float) -> None:
        assert self._diarizer is not None
        for turn in self._diarizer.diarize(piece, self.sample_rate):
            self._turns.append(
                (
                    float(turn.start) + origin,
                    float(turn.end) + origin,
                    _to_spk(str(turn.speaker)),
                )
            )

    def assign(
        self,
        pcm: Sequence[float] | np.ndarray,
        t0: float,
        t1: float,
    ) -> str:
        """Label from completed turns only; else embedding fallback.

        Never flushes short pending windows and never re-feeds PCM
        (``push_pcm`` / ``accept_pcm`` already streamed the audio).
        """
        if self._ready and self._diarizer is not None:
            label = self._dominant(t0, t1)
            if label is not None:
                return label
        assert self._fallback is not None
        return self._fallback.assign(pcm, t0, t1)

    def label_span(self, t0: float, t1: float) -> Optional[str]:
        """Majority speaker on ``[t0, t1]`` after turns are available."""
        return self._dominant(t0, t1)

    def _dominant(self, t0: float, t1: float) -> Optional[str]:
        scores: dict[str, float] = {}
        for start, end, spk in self._turns:
            lo = max(start, t0)
            hi = min(end, t1)
            if hi > lo:
                scores[spk] = scores.get(spk, 0.0) + (hi - lo)
        if not scores:
            return None
        best_spk, best_ov = max(scores.items(), key=lambda item: item[1])
        if best_ov < float(self.min_overlap_sec):
            return None
        return best_spk

    def reset(self) -> None:
        """Clear centroids / turns; keep ONNX sessions when possible."""
        self._pending = np.zeros(0, dtype=np.float32)
        self._pending_t0 = 0.0
        self._cursor_t = 0.0
        self._turns.clear()
        self._finalized = False
        if self._diarizer is not None:
            self._diarizer.reset()
        if self._fallback is not None:
            self._fallback.reset()

    def close(self) -> None:
        """Release ONNX sessions."""
        if self._diarizer is not None:
            self._diarizer.close()
            self._diarizer = None
