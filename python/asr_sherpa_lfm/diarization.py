"""Unbounded online speaker clustering (anonymous ``spk_N``).

Mirrors suite online cosine centroids (``diarization/streaming.py``) but
**does not** hard-cap at suite ``MAX_SPEAKERS=3``. Product default is
unbounded with an RSS soft-cap (LRU / nearest merge).

Embedding sources:
  1. Optional WeSpeaker / sherpa speaker embedding ONNX (when present)
  2. Lightweight PCM band-energy fingerprint (always available fallback)

Phase 8: gap sticky (lower bar within ``speaker_gap_seconds``) to curb
oversegmentation; the previous ``best_i < 0`` guard never fired once any
prototype existed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


@dataclass
class DiarizationConfig:
    """Online clustering knobs (suite-named where semantics match)."""

    enabled: bool = False
    # 0 = unbounded; soft_cap is memory guard only (NOT suite hard N=3).
    max_speakers: int = 0
    soft_cap: int = 32
    # Cosine match bar (lower → fewer new speakers). Suite community≈0.2.
    similarity_threshold: float = 0.35
    # Within speaker_gap_seconds, reuse last speaker if sim >= this (≤ main).
    sticky_similarity: float = 0.20
    speaker_memory: int = 50
    speaker_gap_seconds: float = 2.5
    embedding_model: str = ""
    sample_rate: int = 16000


@dataclass
class _Prototype:
    spk_id: str
    centroid: np.ndarray
    weight: float = 1.0
    last_end: float = 0.0
    touch: int = 0


@dataclass
class OnlineSpeakerClusterer:
    """Cosine online clustering → anonymous ``spk_N`` (unbounded)."""

    config: DiarizationConfig = field(default_factory=DiarizationConfig)
    _prototypes: list[_Prototype] = field(default_factory=list, init=False)
    _next_id: int = field(default=0, init=False)
    _touch: int = field(default=0, init=False)
    _last_spk: Optional[str] = field(default=None, init=False)
    _last_end: float = field(default=-1e9, init=False)
    _embedder: Optional[object] = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        """Clear prototypes; keep config / embedder."""
        self._prototypes.clear()
        self._next_id = 0
        self._touch = 0
        self._last_spk = None
        self._last_end = -1e9

    @property
    def speaker_count(self) -> int:
        return len(self._prototypes)

    def set_soft_cap(self, max_prototypes: int) -> None:
        """Update soft prototype cap (0 → library default 32)."""
        self.config.soft_cap = 32 if max_prototypes <= 0 else int(max_prototypes)
        self._enforce_soft_cap()

    def assign(
        self,
        pcm: Sequence[float] | np.ndarray,
        t0: float,
        t1: float,
    ) -> str:
        """Embed segment PCM and return ``spk_N`` (fail-open → gap / new)."""
        try:
            emb = self.embed(pcm)
        except Exception:
            return self._gap_or_new(t0, t1)

        if emb is None or emb.size == 0:
            return self._gap_or_new(t0, t1)

        emb = _l2_normalize(emb)
        best_i = -1
        best_sim = -1.0
        for i, proto in enumerate(self._prototypes):
            sim = float(np.dot(emb, proto.centroid))
            if sim > best_sim:
                best_sim = sim
                best_i = i

        if best_i >= 0 and best_sim >= self.config.similarity_threshold:
            return self._update_proto(best_i, emb, t1)

        # Sticky continuation: short pause + near last speaker → reuse.
        # (Phase 8: replaces dead ``best_i < 0`` gap branch.)
        if (
            self._last_spk is not None
            and (t0 - self._last_end) <= self.config.speaker_gap_seconds
        ):
            last_i = self._index_of(self._last_spk)
            if last_i >= 0:
                last_sim = float(
                    np.dot(emb, self._prototypes[last_i].centroid)
                )
                sticky = min(
                    self.config.sticky_similarity,
                    self.config.similarity_threshold,
                )
                if last_sim >= sticky:
                    return self._update_proto(last_i, emb, t1)

        return self._new_speaker(emb, t1)

    def embed(self, pcm: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return L2-normalized embedding (model or band fingerprint)."""
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return np.zeros(32, dtype=np.float32)
        if self._embedder is not None:
            try:
                vec = self._embedder(audio, self.config.sample_rate)
                return _l2_normalize(np.asarray(vec, dtype=np.float32))
            except Exception:
                pass
        return _band_energy_fingerprint(audio, self.config.sample_rate)

    def try_load_embedding_model(self, path: str | Path) -> bool:
        """Best-effort load sherpa-onnx speaker embedding model."""
        path = Path(path)
        if not path.is_file():
            return False
        try:
            import sherpa_onnx

            config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(path),
                num_threads=1,
                provider="cpu",
            )
            extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

            def _run(audio: np.ndarray, sample_rate: int) -> np.ndarray:
                stream = extractor.create_stream()
                stream.accept_waveform(sample_rate, audio)
                stream.input_finished()
                return np.asarray(extractor.compute(stream), dtype=np.float32)

            self._embedder = _run
            self.config.embedding_model = str(path)
            return True
        except Exception:
            self._embedder = None
            return False

    def _index_of(self, spk_id: str) -> int:
        for i, proto in enumerate(self._prototypes):
            if proto.spk_id == spk_id:
                return i
        return -1

    def _update_proto(
        self,
        index: int,
        emb: np.ndarray,
        t1: float,
    ) -> str:
        proto = self._prototypes[index]
        mem = max(1, self.config.speaker_memory)
        # Weighted running mean capped by speaker_memory (suite-like).
        w = min(proto.weight, float(mem - 1))
        proto.centroid = _l2_normalize(
            (proto.centroid * w + emb) / (w + 1.0)
        )
        proto.weight = w + 1.0
        proto.last_end = t1
        self._touch += 1
        proto.touch = self._touch
        self._last_spk = proto.spk_id
        self._last_end = t1
        return proto.spk_id

    def _new_speaker(self, emb: np.ndarray, t1: float) -> str:
        spk_id = f"spk_{self._next_id}"
        self._next_id += 1
        self._touch += 1
        self._prototypes.append(
            _Prototype(
                spk_id=spk_id,
                centroid=emb.copy(),
                weight=1.0,
                last_end=t1,
                touch=self._touch,
            )
        )
        self._enforce_soft_cap()
        self._last_spk = spk_id
        self._last_end = t1
        return spk_id

    def _gap_or_new(self, t0: float, t1: float) -> str:
        if (
            self._last_spk is not None
            and (t0 - self._last_end) <= self.config.speaker_gap_seconds
        ):
            self._last_end = t1
            return self._last_spk
        # Unknown → new anonymous id with zero embedding seed.
        emb = np.zeros(32, dtype=np.float32)
        emb[0] = 1.0
        return self._new_speaker(_l2_normalize(emb), t1)

    def _enforce_soft_cap(self) -> None:
        """Soft memory guard: merge least-recent into nearest neighbor.

        Never applies suite hard N=3. ``max_speakers==0`` means unbounded
        aside from soft_cap. If max_speakers > 0 it acts as an additional
        soft ceiling (still merge, never refuse).
        """
        cap = self.config.soft_cap
        if self.config.max_speakers > 0:
            cap = (
                min(cap, self.config.max_speakers)
                if cap > 0
                else self.config.max_speakers
            )
        if cap <= 0:
            return
        while len(self._prototypes) > cap:
            victim = min(self._prototypes, key=lambda p: p.touch)
            others = [p for p in self._prototypes if p is not victim]
            if not others:
                break
            best = max(
                others,
                key=lambda p: float(np.dot(victim.centroid, p.centroid)),
            )
            w = best.weight + victim.weight
            best.centroid = _l2_normalize(
                (best.centroid * best.weight + victim.centroid * victim.weight)
                / w
            )
            best.weight = w
            best.last_end = max(best.last_end, victim.last_end)
            self._prototypes = [p for p in self._prototypes if p is not victim]
            if self._last_spk == victim.spk_id:
                self._last_spk = best.spk_id


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        out = np.zeros_like(v)
        if out.size:
            out[0] = 1.0
        return out
    return v / n


def _band_energy_fingerprint(
    audio: np.ndarray,
    sample_rate: int,
    n_bands: int = 32,
) -> np.ndarray:
    """Cheap spectral fingerprint when WeSpeaker is unavailable."""
    if audio.size < 16:
        audio = np.pad(audio, (0, 16 - audio.size))
    # Hann-windowed magnitude spectrum → log band energies.
    window = np.hanning(audio.size).astype(np.float32)
    spec = np.abs(np.fft.rfft(audio * window))
    spec = np.maximum(spec, 1e-8)
    edges = np.linspace(0, spec.size, n_bands + 1, dtype=np.int32)
    bands = np.zeros(n_bands, dtype=np.float32)
    for i in range(n_bands):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            hi = min(lo + 1, spec.size)
        bands[i] = math.log(float(np.mean(spec[lo:hi])) + 1e-8)
    # Fold sample-rate cue so 16 kHz vs others don't collide silently.
    bands[-1] += math.log(float(sample_rate) / 16000.0 + 1.0)
    return _l2_normalize(bands)
