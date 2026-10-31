"""Unbounded online speaker diarization (anonymous ``spk_N``).

Mirrors suite online cosine centroids (``diarization/streaming.py``) but
**does not** hard-cap at suite ``MAX_SPEAKERS=3``. Product default is
unbounded with an RSS soft-cap (LRU / nearest merge).

Embedding sources:
  1. Optional WeSpeaker / sherpa speaker embedding ONNX (when present)
  2. Lightweight PCM band-energy fingerprint (always available fallback)

Phase 8: gap sticky (lower bar within ``speaker_gap_seconds``) to curb
oversegmentation.

Phase 11 (pipeline optimisation):

* **Speaker change detection inside a VAD segment.** Silero merges
  turns separated by short pauses, so one VAD segment frequently holds
  several speakers (real-voice eval: 31 turns → 6–11 segments). Labeling
  the whole segment with one id was the dominant DER term.
  :meth:`OnlineSpeakerClusterer.label_segment` slides ``change_window_sec``
  windows, splits where left/right context similarity drops below
  ``change_threshold``, snaps each cut to the quietest frame and labels
  each piece.
* **Duration-aware clustering.** Short pieces neither open a new
  speaker (``min_new_speaker_sec``) nor move centroids
  (``min_update_sec``); centroid updates are weighted by speech seconds.
* **Robustness.** Embedding-dimension mismatches (model ↔ fingerprint
  fallback) no longer raise from :meth:`assign`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence

import numpy as np

Embedder = Callable[[np.ndarray, int], np.ndarray]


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
    # --- Phase 11: in-segment speaker change detection -----------------
    change_detection: bool = True
    change_window_sec: float = 1.5
    change_hop_sec: float = 0.75
    # cos(left context, right context) below this → speaker change.
    change_threshold: float = 0.30
    # Pieces shorter than this are never produced by a split.
    min_piece_sec: float = 1.0
    # Pieces shorter than this cannot open a new speaker (noisy emb).
    min_new_speaker_sec: float = 1.0
    # Pieces shorter than this do not update centroids.
    min_update_sec: float = 0.8
    # Edge-silence trim for speaker-turn timing: frames quieter than the
    # segment's loud level (p90) minus this many dB. 0 disables.
    trim_silence_db: float = 30.0


class SpeakerPiece(NamedTuple):
    """Labeled sub-span of a VAD segment (samples relative to segment).

    ``start``/``end`` tile the segment (ASR cut points). ``speech_start``
    / ``speech_end`` trim edge silence (VAD hangover, bridged pauses) for
    speaker-turn timing.
    """

    start: int
    end: int
    speaker: str
    speech_start: int = -1
    speech_end: int = -1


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
    _dim: int = field(default=0, init=False)
    _embedder: Optional[Embedder] = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Clear prototypes; keep config / embedder."""
        self._prototypes.clear()
        self._next_id = 0
        self._touch = 0
        self._last_spk = None
        self._last_end = -1e9
        self._dim = 0

    @property
    def speaker_count(self) -> int:
        return len(self._prototypes)

    def set_soft_cap(self, max_prototypes: int) -> None:
        """Update soft prototype cap (0 → library default 32)."""
        self.config.soft_cap = 32 if max_prototypes <= 0 else int(max_prototypes)
        self._enforce_soft_cap()

    # ------------------------------------------------------------------
    # public labeling API
    # ------------------------------------------------------------------
    def assign(
        self,
        pcm: Sequence[float] | np.ndarray,
        t0: float,
        t1: float,
    ) -> str:
        """Embed segment PCM and return ``spk_N`` (fail-open → gap / new)."""
        try:
            emb = self.embed(pcm)
        except Exception:  # noqa: BLE001 — fail-open like suite
            return self._gap_or_new(t0, t1)
        return self.assign_embedding(emb, t0, t1)

    def assign_embedding(
        self,
        emb: Optional[np.ndarray],
        t0: float,
        t1: float,
        *,
        allow_sticky: bool = True,
    ) -> str:
        """Cluster one pre-computed embedding spanning ``[t0, t1]``."""
        if emb is None or emb.size == 0:
            return self._gap_or_new(t0, t1)
        emb = _l2_normalize(emb)
        if self._dim and emb.size != self._dim:
            # Model ↔ fingerprint mix (embedder failed mid-session).
            return self._gap_or_new(t0, t1)
        dur = max(0.0, float(t1) - float(t0))
        cfg = self.config

        sims = self._similarities(emb)
        best_i = int(np.argmax(sims)) if sims.size else -1
        best_sim = float(sims[best_i]) if best_i >= 0 else -1.0

        if best_i >= 0 and best_sim >= cfg.similarity_threshold:
            return self._update_proto(best_i, emb, t1, dur)

        # Sticky continuation: short pause + near last speaker → reuse.
        if (
            allow_sticky
            and self._last_spk is not None
            and (t0 - self._last_end) <= cfg.speaker_gap_seconds
        ):
            last_i = self._index_of(self._last_spk)
            if last_i >= 0:
                sticky = min(cfg.sticky_similarity, cfg.similarity_threshold)
                # A fail-open seed (zero centroid) adopts its first voice.
                seed = not np.any(self._prototypes[last_i].centroid)
                if seed or float(sims[last_i]) >= sticky:
                    return self._update_proto(last_i, emb, t1, dur)

        # Too short to trust as a brand-new voice → nearest existing.
        if best_i >= 0 and dur < cfg.min_new_speaker_sec:
            return self._touch_proto(best_i, t1)

        return self._new_speaker(emb, t1, dur)

    def label_segment(
        self,
        pcm: Sequence[float] | np.ndarray,
        t0: float,
        sample_rate: Optional[int] = None,
    ) -> list[SpeakerPiece]:
        """Split a VAD segment at speaker changes and label each piece.

        ``t0`` is the absolute start time of ``pcm``. Returned sample
        offsets are relative to ``pcm`` and tile it contiguously.
        """
        sr = int(sample_rate or self.config.sample_rate)
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        n = int(audio.size)
        if n == 0:
            return []
        try:
            spans, embs = self._plan(audio, sr)
        except Exception:  # noqa: BLE001 — fail-open: whole segment
            spans, embs = [(0, n)], [None]
        out: list[SpeakerPiece] = []
        for k, ((a, b), emb) in enumerate(zip(spans, embs)):
            p0 = t0 + a / sr
            p1 = t0 + b / sr
            if emb is None:
                try:
                    emb = self.embed(audio[a:b])
                except Exception:  # noqa: BLE001
                    emb = None
            # Pieces after a detected change must not stick to the previous.
            spk = self.assign_embedding(emb, p0, p1, allow_sticky=(k == 0))
            out.append(SpeakerPiece(a, b, spk))
        out = _merge_adjacent(out)
        if self.config.trim_silence_db > 0:
            out = _trim_pieces(audio, sr, out, self.config.trim_silence_db)
        return out

    # ------------------------------------------------------------------
    # embeddings
    # ------------------------------------------------------------------
    def embed(self, pcm: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return L2-normalized embedding (model or band fingerprint)."""
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if self._embedder is not None and audio.size:
            try:
                vec = self._embedder(audio, self.config.sample_rate)
                return _l2_normalize(np.asarray(vec, dtype=np.float32))
            except Exception:  # noqa: BLE001
                pass
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)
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
        except Exception:  # noqa: BLE001
            self._embedder = None
            return False

    # ------------------------------------------------------------------
    # change detection
    # ------------------------------------------------------------------
    def _plan(
        self, audio: np.ndarray, sr: int
    ) -> tuple[list[tuple[int, int]], list[Optional[np.ndarray]]]:
        """Return contiguous pieces + their embeddings (None → embed later)."""
        cfg = self.config
        n = int(audio.size)
        win = int(cfg.change_window_sec * sr)
        hop = max(1, int(cfg.change_hop_sec * sr))
        min_piece = int(cfg.min_piece_sec * sr)
        if (
            not cfg.change_detection
            or self._embedder is None
            or win <= 0
            or n < max(2 * min_piece, win + hop)
        ):
            return [(0, n)], [None]

        starts = list(range(0, n - win + 1, hop))
        if starts[-1] + win < n:
            starts.append(n - win)  # tail-aligned last window
        w_embs = np.stack([self.embed(audio[s : s + win]) for s in starts])

        cuts = self._change_points(audio, sr, starts, win, w_embs, min_piece)
        bounds = [0, *cuts, n]
        spans = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
        embs: list[Optional[np.ndarray]] = []
        for a, b in spans:
            inside = [
                i for i, s in enumerate(starts) if s >= a and s + win <= b
            ]
            embs.append(
                _l2_normalize(w_embs[inside].mean(axis=0)) if inside else None
            )
        return spans, embs

    def _change_points(
        self,
        audio: np.ndarray,
        sr: int,
        starts: list[int],
        win: int,
        w_embs: np.ndarray,
        min_piece: int,
    ) -> list[int]:
        """Greedy lowest-similarity cuts between non-overlapping contexts."""
        cfg = self.config
        n = int(audio.size)
        cands: list[tuple[float, int]] = []
        for i, s in enumerate(starts):
            b = s + win  # boundary at end of window i
            if b < min_piece or n - b < min_piece:
                continue
            left = [j for j, sj in enumerate(starts) if sj + win <= b][-2:]
            right = [j for j, sj in enumerate(starts) if sj >= b][:2]
            if not left or not right:
                continue
            lv = _l2_normalize(w_embs[left].mean(axis=0))
            rv = _l2_normalize(w_embs[right].mean(axis=0))
            sim = float(np.dot(lv, rv))
            if sim < cfg.change_threshold:
                cands.append((sim, b))
        cuts: list[int] = []
        for _sim, b in sorted(cands):
            if all(abs(b - c) >= min_piece for c in cuts):
                cuts.append(b)
        # Snap to the quietest 20 ms frame within ±hop/2 of each cut.
        hop = int(cfg.change_hop_sec * sr)
        snapped = sorted(
            _quietest(audio, c, hop // 2, int(0.02 * sr)) for c in cuts
        )
        out: list[int] = []
        prev = 0
        for c in snapped:
            if c - prev >= min_piece // 2 and n - c >= min_piece // 2:
                out.append(c)
                prev = c
        return out

    # ------------------------------------------------------------------
    # prototypes
    # ------------------------------------------------------------------
    def _similarities(self, emb: np.ndarray) -> np.ndarray:
        if not self._prototypes:
            return np.zeros(0, dtype=np.float32)
        return np.array(
            [
                float(np.dot(p.centroid, emb))
                if p.centroid.size == emb.size
                else 0.0  # fail-open seed of unknown dim
                for p in self._prototypes
            ],
            dtype=np.float32,
        )

    def _index_of(self, spk_id: str) -> int:
        for i, proto in enumerate(self._prototypes):
            if proto.spk_id == spk_id:
                return i
        return -1

    def _touch_proto(self, index: int, t1: float) -> str:
        proto = self._prototypes[index]
        self._touch += 1
        proto.touch = self._touch
        proto.last_end = max(proto.last_end, t1)
        self._last_spk = proto.spk_id
        self._last_end = t1
        return proto.spk_id

    def _update_proto(
        self,
        index: int,
        emb: np.ndarray,
        t1: float,
        dur: float = 1.0,
    ) -> str:
        proto = self._prototypes[index]
        if dur >= self.config.min_update_sec:
            mem = float(max(1, self.config.speaker_memory))
            # Duration-weighted running mean capped by speaker_memory.
            w = min(proto.weight, mem)
            add = max(dur, 1e-3)
            if proto.centroid.size != emb.size or not np.any(proto.centroid):
                proto.centroid = emb.copy()  # fail-open seed → real voice
            else:
                proto.centroid = _l2_normalize(
                    proto.centroid * w + emb * add
                )
            proto.weight = w + add
        return self._touch_proto(index, t1)

    def _new_speaker(self, emb: np.ndarray, t1: float, dur: float = 1.0) -> str:
        spk_id = f"spk_{self._next_id}"
        self._next_id += 1
        self._touch += 1
        if not self._dim and np.any(emb):
            self._dim = int(emb.size)
        self._prototypes.append(
            _Prototype(
                spk_id=spk_id,
                centroid=emb.copy(),
                weight=max(dur, 1e-3),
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
        # Unknown voice → new id with an all-zero (unmatchable) centroid;
        # the first real embedding routed to it becomes the seed.
        dim = self._dim or 1
        return self._new_speaker(np.zeros(dim, dtype=np.float32), t1, 0.0)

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
                key=lambda p: float(np.dot(victim.centroid, p.centroid))
                if p.centroid.size == victim.centroid.size
                else -1.0,
            )
            if best.centroid.size == victim.centroid.size:
                w = best.weight + victim.weight
                if w > 0:
                    best.centroid = _l2_normalize(
                        best.centroid * best.weight
                        + victim.centroid * victim.weight
                    )
                best.weight = w
            best.last_end = max(best.last_end, victim.last_end)
            self._prototypes = [p for p in self._prototypes if p is not victim]
            if self._last_spk == victim.spk_id:
                self._last_spk = best.spk_id


def _trim_pieces(
    audio: np.ndarray,
    sr: int,
    pieces: list[SpeakerPiece],
    rel_db: float,
    margin_sec: float = 0.05,
) -> list[SpeakerPiece]:
    """Attach edge-trimmed speech spans (never empty, never widened)."""
    frame = max(1, int(0.02 * sr))
    nf = audio.size // frame
    if nf < 3:
        return pieces
    rms = np.sqrt(
        np.mean(audio[: nf * frame].reshape(nf, frame) ** 2, axis=1) + 1e-12
    )
    db = 20.0 * np.log10(rms)
    floor = float(np.percentile(db, 90)) - float(rel_db)
    voiced = db > floor
    margin = int(margin_sec * sr)
    out: list[SpeakerPiece] = []
    for p in pieces:
        f0 = p.start // frame
        f1 = min(nf, -(-p.end // frame))
        idx = np.flatnonzero(voiced[f0:f1])
        if idx.size == 0:
            out.append(p._replace(speech_start=p.start, speech_end=p.end))
            continue
        s0 = max(p.start, (f0 + int(idx[0])) * frame - margin)
        s1 = min(p.end, (f0 + int(idx[-1]) + 1) * frame + margin)
        if s1 <= s0:
            s0, s1 = p.start, p.end
        out.append(p._replace(speech_start=s0, speech_end=s1))
    return out


def _merge_adjacent(pieces: list[SpeakerPiece]) -> list[SpeakerPiece]:
    """Coalesce consecutive pieces that ended up with the same speaker."""
    out: list[SpeakerPiece] = []
    for p in pieces:
        if out and out[-1].speaker == p.speaker and out[-1].end == p.start:
            out[-1] = SpeakerPiece(out[-1].start, p.end, p.speaker)
        else:
            out.append(p)
    return out


def _quietest(audio: np.ndarray, center: int, radius: int, frame: int) -> int:
    """Sample index of the lowest-energy frame near ``center``."""
    lo = max(0, center - radius)
    hi = min(audio.size - frame, center + radius)
    if frame <= 0 or hi <= lo:
        return center
    seg = audio[lo : hi + frame].astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(seg)))
    energy = csum[frame:] - csum[:-frame]
    return lo + int(np.argmin(energy[: hi - lo + 1])) + frame // 2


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
