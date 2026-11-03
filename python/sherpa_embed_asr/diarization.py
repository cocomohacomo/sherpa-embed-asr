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

from .config_schema import default as _default

Embedder = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class DiarizationConfig:
    """Online clustering knobs (suite-named where semantics match).

    Knobs that are engine settings take the product default from
    ``config_schema.json`` (same as AsrHarnessConfig and the C++
    DiarizationOptions); the rest are component internals."""

    enabled: bool = False
    # 0 = unbounded; soft_cap is memory guard only (NOT suite hard N=3).
    max_speakers: int = _default("max_speakers")
    soft_cap: int = _default("diarization_soft_cap")
    # Cosine match bar (lower → fewer new speakers). Suite community≈0.2.
    similarity_threshold: float = _default("diarization_similarity")
    # Within speaker_gap_seconds, reuse last speaker if sim >= this (≤ main).
    sticky_similarity: float = _default("diarization_sticky_similarity")
    # Phase 16: sticky continuation only for pieces shorter than this.
    # Long pieces (e.g. back-to-back early-commit segments) have reliable
    # embeddings; stickiness merged similar voices (cos 0.33 ≥ sticky 0.30).
    sticky_max_sec: float = _default("diarization_sticky_max_sec")
    # Phase 17 session re-labeling (relabel()): pieces >= relabel_min_sec
    # join streaming micro-clusters (cos >= relabel_micro_threshold), which
    # average-linkage AHC merges down to relabel_threshold.
    relabel_micro_threshold: float = _default("diarization_relabel_micro_threshold")
    relabel_threshold: float = _default("diarization_relabel_threshold")
    # Session mean removal before re-clustering: the embedding mean of the
    # session's long pieces (language / channel / room, shared by everyone)
    # is subtracted, which spreads same-gender voices apart (JVNV clips:
    # clustering accuracy 0.914 -> 0.980). Cosines shrink, so it has its
    # own merge threshold.
    relabel_center: bool = _default("diarization_relabel_center")
    relabel_center_threshold: float = _default("diarization_relabel_center_threshold")
    # Live assignment also checks session-centred cosines once enough long
    # pieces exist (the mean of the recorded long pieces is subtracted from
    # the piece and every prototype). They may only split: joining needs the
    # raw AND the centred cosine (docs/DIAR_SAME_GENDER.md).
    live_center: bool = _default("diarization_live_center")
    live_center_threshold: float = _default("diarization_live_center_threshold")
    live_center_sticky: float = _default("diarization_live_center_sticky")
    live_center_min_pieces: int = _default("diarization_live_center_min_pieces")
    relabel_min_sec: float = 1.0
    relabel_max_items: int = 20000
    relabel_short_follow: bool = True
    relabel_min_cluster_sec: float = _default("diarization_relabel_min_cluster_sec")
    # Phase 19: every live_relabel_sec of stream, re-cluster the session and
    # rebuild the live prototypes from the corrected clusters (0 = off).
    live_relabel_sec: float = _default("diarization_live_relabel_sec")
    live_relabel_min_pieces: int = 6
    speaker_memory: int = _default("diarization_speaker_memory")
    speaker_gap_seconds: float = _default("diarization_gap_seconds")
    embedding_model: str = ""
    sample_rate: int = _default("sample_rate")
    # --- Phase 11: in-segment speaker change detection -----------------
    change_detection: bool = _default("diarization_change_detection")
    change_window_sec: float = _default("diarization_change_window_sec")
    change_hop_sec: float = _default("diarization_change_hop_sec")
    # cos(left context, right context) below this → speaker change.
    change_threshold: float = _default("diarization_change_threshold")
    # Phase 15: a candidate cut inside a real pause (>= pause_min_sec of
    # frames below p90 - pause_db) uses this relaxed bar instead. Longer
    # VAD segments (min_silence 0.5 s) otherwise hide turn changes.
    pause_change_threshold: float = _default("diarization_pause_change_threshold")  # tried 0.45–0.65: no gain (PHASE15)
    pause_min_sec: float = 0.25
    pause_db: float = 30.0
    # Pieces shorter than this are never produced by a split.
    min_piece_sec: float = _default("diarization_min_piece_sec")
    # Where a change cut lands (docs/DIAR_CHANGE_SPLIT.md): "quietest" = the
    # quietest 20 ms within +-hop/2 (often inside a word -> both sides wrote
    # the split word); "pause" = the middle of a pause (>= change_snap_pause_sec
    # below p90 - pause_db) within +-hop/2, else the quietest frame;
    # "pause_only" = no cut without such a pause.
    change_cut: str = _default("diarization_change_cut")
    change_snap_pause_sec: float = _default("diarization_change_snap_pause_sec")
    change_snap_db: float = _default("diarization_change_snap_db")
    # Pieces shorter than this cannot open a new speaker (noisy emb).
    min_new_speaker_sec: float = 0.6
    # Pieces shorter than this do not update centroids.
    min_update_sec: float = 0.8
    # Short pieces: True = Phase 11 order (sticky to last speaker first),
    # False = nearest established voice (aizuchi-friendly).
    short_piece_sticky: bool = False
    # Edge-silence trim for speaker-turn timing: frames quieter than the
    # segment's loud level (p90) minus this many dB. 0 disables.
    trim_silence_db: float = _default("diarization_trim_silence_db")
    # --- Phase 12: overlap (cross-talk / overlapped aizuchi) ---------------
    # A window (or piece) is "two voices" when its 2nd-best established
    # speaker scores >= overlap_min_sim and is within overlap_margin of
    # the best. Never opens a phantom speaker from mixed audio.
    # Embedding-mixture heuristic (Phase 12 experiment: P≈0.1 / R≈0.05 on
    # real-voice cross-talk → off; the segmentation model replaces it).
    overlap_detection: bool = _default("diarization_overlap_detection")
    overlap_min_sim: float = _default("diarization_overlap_min_sim")
    overlap_margin: float = _default("diarization_overlap_margin")
    # Only speakers with this much speech can be an overlap partner.
    overlap_min_speaker_sec: float = 2.0
    # Pieces / overlap ranges up to this long are flagged as backchannel.
    backchannel_seconds: float = _default("turn_backchannel_seconds")
    # --- Phase 12: pyannote segmentation-3.0 (pure NumPy, no 2nd ORT) ------
    segmentation_model: str = ""
    # Frames with two local speakers → overlap range + partner voice.
    seg_overlap: bool = _default("diarization_seg_overlap")
    seg_min_overlap_sec: float = 0.2
    # Exclusive run of another local speaker inside a piece → aizuchi piece.
    seg_aizuchi: bool = _default("diarization_seg_aizuchi")
    seg_min_aizuchi_sec: float = 0.25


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
    # Simultaneous second voice: ((start, end, speaker|None), ...) relative.
    overlaps: tuple[tuple[int, int, Optional[str]], ...] = ()


@dataclass
class SegmentAnalysis:
    """Audio-only features of one VAD segment (see ``analyze``)."""

    audio: np.ndarray
    sample_rate: int
    spans: list[tuple[int, int]]
    embeddings: list[Optional[np.ndarray]]
    window_starts: list[int]
    window_embeddings: Optional[np.ndarray]
    seg_classes: Optional[np.ndarray]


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
    _segmenter: Optional[object] = field(default=None, init=False, repr=False)
    # Phase 17: labeled pieces [t0, t1, emb, spk, micro] + micro-cluster sums.
    _history: list = field(default_factory=list, init=False, repr=False)
    _micro: list = field(default_factory=list, init=False, repr=False)
    _last_live_relabel: float = field(default=0.0, init=False, repr=False)
    # Running duration-weighted sum of long-piece embeddings (session mean).
    _mu_sum: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _mu_w: float = field(default=0.0, init=False, repr=False)
    _mu_n: int = field(default=0, init=False, repr=False)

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
        self._history.clear()
        self._micro.clear()
        self._last_live_relabel = 0.0
        self._mu_sum = None
        self._mu_w = 0.0
        self._mu_n = 0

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
        return self._assign(emb, t0, t1, allow_sticky=allow_sticky)[0]

    def _assign(
        self,
        emb: Optional[np.ndarray],
        t0: float,
        t1: float,
        *,
        allow_sticky: bool = True,
    ) -> tuple[str, Optional[str]]:
        """Return ``(speaker, overlap_partner_or_None)``."""
        if emb is None or emb.size == 0:
            return self._gap_or_new(t0, t1), None
        emb = _l2_normalize(emb)
        if self._dim and emb.size != self._dim:
            # Model ↔ fingerprint mix (embedder failed mid-session).
            return self._gap_or_new(t0, t1), None
        dur = max(0.0, float(t1) - float(t0))
        cfg = self.config

        sims = self._similarities(emb)
        best_i = int(np.argmax(sims)) if sims.size else -1
        sticky_thr = min(cfg.sticky_similarity, cfg.similarity_threshold)
        # live_center: the session-centred cosine may only *split* — a voice
        # joins a prototype when the raw AND the centred cosine pass. Alone,
        # centring merged two English voices in a Chinese-majority meeting
        # (it amplifies traits shared by a subgroup only).
        centred = self._centred_similarities(emb)
        joinable = sims >= cfg.similarity_threshold
        if centred is not None:
            joinable &= centred >= cfg.live_center_threshold
            cand = np.where(joinable)[0]
            if cand.size:
                best_i = int(cand[np.argmax(centred[cand])])

        if best_i >= 0 and bool(joinable[best_i]):
            return self._update_proto(best_i, emb, t1, dur), None

        # Too short to trust (aizuchi, fragments): nearest established
        # voice by similarity — *not* sticky, which would hand a listener's
        # 「はい」 to the speaker who was just talking.
        short = best_i >= 0 and dur < cfg.min_new_speaker_sec
        if short and not cfg.short_piece_sticky:
            return self._touch_proto(best_i, t1), None

        # Two known voices at once → primary + partner, never a new id.
        pair = self._mixture(sims)
        if pair is not None:
            i1, i2 = pair
            return (
                self._touch_proto(i1, t1),
                self._prototypes[i2].spk_id,
            )

        # Sticky continuation: short pause + near last speaker → reuse.
        if (
            allow_sticky
            and dur < cfg.sticky_max_sec
            and self._last_spk is not None
            and (t0 - self._last_end) <= cfg.speaker_gap_seconds
        ):
            last_i = self._index_of(self._last_spk)
            if last_i >= 0:
                # A fail-open seed (zero centroid) adopts its first voice.
                seed = not np.any(self._prototypes[last_i].centroid)
                ok = float(sims[last_i]) >= sticky_thr
                if ok and centred is not None:
                    ok = float(centred[last_i]) >= min(cfg.live_center_sticky, cfg.live_center_threshold)
                if seed or ok:
                    return self._update_proto(last_i, emb, t1, dur), None

        if short:
            return self._touch_proto(best_i, t1), None
        return self._new_speaker(emb, t1, dur), None

    def _centred_similarities(self, emb: np.ndarray) -> Optional[np.ndarray]:
        """Cosines to the prototypes after removing the session mean, or None
        (live_center off, too few long pieces, or a dimension mismatch)."""
        cfg = self.config
        if not cfg.live_center or self._mu_sum is None or self._mu_n < cfg.live_center_min_pieces:
            return None
        if self._mu_sum.size != emb.size or not self._prototypes:
            return None
        mu = self._mu_sum / self._mu_w
        e = emb.astype(np.float64) - mu
        e /= np.linalg.norm(e) + 1e-12
        out = np.zeros(len(self._prototypes), dtype=np.float64)
        for i, p in enumerate(self._prototypes):
            if p.centroid.size != emb.size or not np.any(p.centroid):
                continue
            c = p.centroid.astype(np.float64) - mu
            out[i] = float(np.dot(c / (np.linalg.norm(c) + 1e-12), e))
        return out

    def _mixture(self, sims: np.ndarray) -> Optional[tuple[int, int]]:
        """Indices (best, second) when ``sims`` looks like two voices."""
        cfg = self.config
        if not cfg.overlap_detection or sims.size < 2:
            return None
        ok = [
            i
            for i, p in enumerate(self._prototypes)
            if p.weight >= cfg.overlap_min_speaker_sec and np.any(p.centroid)
        ]
        if len(ok) < 2:
            return None
        order = sorted(ok, key=lambda i: float(sims[i]), reverse=True)
        i1, i2 = order[0], order[1]
        s1, s2 = float(sims[i1]), float(sims[i2])
        if s2 >= cfg.overlap_min_sim and (s1 - s2) <= cfg.overlap_margin:
            return i1, i2
        return None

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
        return self.label_analyzed(self.analyze(pcm, sample_rate), t0)

    def analyze(
        self,
        pcm: Sequence[float] | np.ndarray,
        sample_rate: Optional[int] = None,
    ) -> "SegmentAnalysis":
        """Stateless half of :meth:`label_segment` (thread-safe).

        Window embeddings, change points, piece embeddings and the
        segmentation frames depend only on the audio, so they can run on a
        worker pool; :meth:`label_analyzed` then clusters in stream order.
        """
        sr = int(sample_rate or self.config.sample_rate)
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        n = int(audio.size)
        if n == 0:
            return SegmentAnalysis(audio, sr, [], [], [], None, None)
        try:
            spans, embs, starts, w_embs = self._plan(audio, sr)
        except Exception:  # noqa: BLE001 — fail-open: whole segment
            spans, embs, starts, w_embs = [(0, n)], [None], [], None
        filled: list[Optional[np.ndarray]] = []
        for (a, b), emb in zip(spans, embs):
            if emb is None:
                try:
                    emb = self.embed(audio[a:b])
                except Exception:  # noqa: BLE001
                    emb = None
            filled.append(emb)
        seg_cls = None
        if self._segmenter is not None and n >= int(0.5 * sr):
            try:
                seg_cls = np.asarray(self._segmenter.frames(audio))  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001 — fail-open: no overlap pass
                seg_cls = None
        return SegmentAnalysis(audio, sr, spans, filled, starts, w_embs, seg_cls)

    def label_analyzed(
        self, analysis: "SegmentAnalysis", t0: float
    ) -> list[SpeakerPiece]:
        """Stateful half: cluster pieces in stream order (not thread-safe)."""
        audio, sr = analysis.audio, analysis.sample_rate
        spans, embs = analysis.spans, analysis.embeddings
        starts, w_embs = analysis.window_starts, analysis.window_embeddings
        if audio.size == 0:
            return []
        out: list[SpeakerPiece] = []
        for k, ((a, b), emb) in enumerate(zip(spans, embs)):
            p0 = t0 + a / sr
            p1 = t0 + b / sr
            # Pieces after a detected change must not stick to the previous.
            spk, partner = self._assign(emb, p0, p1, allow_sticky=(k == 0))
            self._record(emb, p0, p1, spk)
            ov = ((a, b, partner),) if partner else ()
            out.append(SpeakerPiece(a, b, spk, overlaps=ov))
        out = _merge_adjacent(out)
        if w_embs is not None and self.config.overlap_detection:
            out = self._window_overlaps(out, starts, w_embs, sr)
        if analysis.seg_classes is not None:
            try:
                out = self._apply_segmentation(
                    audio, sr, t0, out, analysis.seg_classes
                )
            except Exception:  # noqa: BLE001 — fail-open: keep pieces
                pass
        if self.config.trim_silence_db > 0:
            out = _trim_pieces(audio, sr, out, self.config.trim_silence_db)
        return out

    # ------------------------------------------------------------------
    # segmentation-3.0 (overlap + aizuchi)
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # session re-labeling (Phase 17)
    # ------------------------------------------------------------------
    def _record(self, emb: Optional[np.ndarray], t0: float, t1: float, spk: str) -> None:
        """Remember a labeled piece; long ones join a micro-cluster."""
        cfg = self.config
        if emb is None or emb.size == 0 or len(self._history) >= cfg.relabel_max_items:
            return
        e = _l2_normalize(np.asarray(emb, dtype=np.float32)).astype(np.float64)
        micro = -1
        if t1 - t0 >= cfg.relabel_min_sec:
            best, best_k = -2.0, -1
            for k, m in enumerate(self._micro):
                v = float(np.dot(e, m / np.linalg.norm(m)))
                if v > best:
                    best, best_k = v, k
            if best_k >= 0 and best >= cfg.relabel_micro_threshold:
                self._micro[best_k] = self._micro[best_k] + e
                micro = best_k
            else:
                self._micro.append(e.copy())
                micro = len(self._micro) - 1
        if micro >= 0:
            w = max(1e-3, float(t1) - float(t0))
            if self._mu_sum is None or self._mu_sum.size != e.size:
                self._mu_sum, self._mu_w, self._mu_n = np.zeros_like(e), 0.0, 0
            self._mu_sum = self._mu_sum + w * e
            self._mu_w += w
            self._mu_n += 1
        # [t0, t1, emb, emitted id, micro-cluster, current (corrected) id]
        self._history.append([float(t0), float(t1), e, spk, micro, spk])

    def relabel(self) -> list[tuple[float, float, str, str]]:
        """Re-cluster the whole session offline → (t0, t1, old, new) per piece.

        Live labels come from single-pass online clustering, which merges
        similar voices (same-gender, emotional speech) once a centroid has
        drifted. Here the long pieces are grouped (streaming micro-clusters,
        or rebuilt on centred vectors), the groups merged (average-linkage
        AHC or spectral), and short pieces follow their live id. Cluster ids
        keep the online id with the most shared speech (one-to-one), new
        clusters get fresh ids. Does not change the live prototypes.
        """
        cfg = self.config
        hist = self._history
        if not hist:
            return []
        vec = self._relabel_vectors(hist)
        groups, sums = self._relabel_groups(hist, vec)
        if not groups:
            return [(h[0], h[1], h[3], h[5]) for h in hist]
        gid = [-1] * len(hist)
        for g, members_ in enumerate(groups):
            for i in members_:
                gid[i] = g
        X = np.stack([hist[i][2] for g in groups for i in g])
        cluster_of_group, n_cl = self._relabel_merge(groups, sums, hist)
        cent = np.zeros((n_cl, X.shape[1]))
        for gi, g in enumerate(groups):
            for i in g:
                cent[cluster_of_group[gi]] += vec[i]
        cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12
        # Short pieces (aizuchi, fragments) keep the live rules' decision:
        # they follow where their live id went (by long-piece duration);
        # only ids without long pieces fall back to the nearest cluster.
        follow: dict[str, dict[int, float]] = {}
        for i, h in enumerate(hist):
            if gid[i] >= 0:
                c = cluster_of_group[gid[i]]
                follow.setdefault(h[5], {})
                follow[h[5]][c] = follow[h[5]].get(c, 0.0) + (h[1] - h[0])
        target = {
            spk: min(d.items(), key=lambda kv: (-kv[1], kv[0]))[0] for spk, d in follow.items()
        }
        assign = []
        for i, h in enumerate(hist):
            if gid[i] >= 0:
                assign.append(cluster_of_group[gid[i]])
            elif cfg.relabel_short_follow and h[5] in target:
                assign.append(target[h[5]])
            else:
                assign.append(int(np.argmax(cent @ vec[i])))
        # cluster -> id: keep the online id sharing the most speech
        share: dict[tuple[int, str], float] = {}
        for h, c in zip(hist, assign):
            share[c, h[5]] = share.get((c, h[5]), 0.0) + (h[1] - h[0])
        names: dict[int, str] = {}
        used: set[str] = set()
        for (c, spk), _dur in sorted(share.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
            if c in names or spk in used:
                continue
            names[c] = spk
            used.add(spk)
        # A cluster may only introduce a new speaker with enough speech;
        # smaller unmatched clusters keep their live labels.
        total: dict[int, float] = {}
        for h, c in zip(hist, assign):
            total[c] = total.get(c, 0.0) + (h[1] - h[0])
        for c in range(n_cl):
            if c not in names and total.get(c, 0.0) >= cfg.relabel_min_cluster_sec:
                names[c] = f"spk_{self._next_id}"
                self._next_id += 1
        return [(h[0], h[1], h[3], names.get(c, h[5])) for h, c in zip(hist, assign)]


    def _relabel_groups(self, hist: list, vec: list) -> tuple[list[list[int]], np.ndarray]:
        """Long pieces grouped by streaming micro-cluster → (members, sums).

        (Rebuilding the groups on centred vectors was tried and was worse:
        centred cosines between pieces of one voice are too low to group,
        docs/DIAR_SAME_GENDER.md.)
        """
        centred = self._relabel_centred(hist)
        by_micro: list[list[int]] = [[] for _ in self._micro]
        for i, h in enumerate(hist):
            if h[4] >= 0:
                by_micro[h[4]].append(i)
        used = [k for k, g in enumerate(by_micro) if g]
        groups = [by_micro[k] for k in used]
        if not groups:
            return [], np.zeros((0, 0))
        if centred:
            M = np.stack([np.sum([vec[i] for i in g], axis=0) for g in groups])
        else:
            # Streaming sums (bit-identical to the native engine).
            M = np.stack([np.asarray(self._micro[k], dtype=np.float64) for k in used])
        return groups, M

    def _relabel_merge(self, groups: list[list[int]], M: np.ndarray, hist: list) -> tuple[list[int], int]:
        """Average-linkage AHC of the groups → (cluster per group, count).

        (Spectral clustering with an eigengap speaker count was tried and was
        worse on Japanese meetings, docs/DIAR_SAME_GENDER.md.)
        """
        cfg = self.config
        sizes = np.array([len(g) for g in groups], dtype=np.float64)
        # Average linkage from the group sums: mean member dot product =
        # dot(sum_a, sum_b) / (n_a n_b) → O(m^2 d), not O(n^2 d).
        B = M @ M.T
        merge_thr = cfg.relabel_center_threshold if self._relabel_centred(hist) else cfg.relabel_threshold
        m = len(groups)
        alive = list(range(m))
        members = {a: [a] for a in range(m)}
        while len(alive) > 1:
            best, ba, bb = -9.0, -1, -1
            for x in range(len(alive)):
                a = alive[x]
                for y in range(x + 1, len(alive)):
                    b = alive[y]
                    v = B[a, b] / (sizes[a] * sizes[b])
                    if v > best:
                        best, ba, bb = v, a, b
            if best < merge_thr:
                break
            B[ba, :] += B[bb, :]
            B[:, ba] += B[:, bb]
            sizes[ba] += sizes[bb]
            members[ba] += members.pop(bb)
            alive.remove(bb)
        cluster_of_group = [0] * m
        for c, a in enumerate(alive):
            for g in members[a]:
                cluster_of_group[g] = c
        return cluster_of_group, len(alive)

    def _relabel_centred(self, hist: list) -> bool:
        """Centring applies (on, and one embedding dimension: C++ the same)."""
        if not self.config.relabel_center or not hist:
            return False
        dim = hist[0][2].size
        return all(h[2].size == dim for h in hist) and any(h[4] >= 0 for h in hist)

    def _relabel_vectors(self, hist: list) -> list:
        """Per-piece vectors for relabel(): as recorded, or session-centred."""
        if not self._relabel_centred(hist):
            return [h[2] for h in hist]
        long = [h for h in hist if h[4] >= 0]
        w = np.array([max(1e-3, h[1] - h[0]) for h in long])
        mu = (np.stack([h[2] for h in long]) * w[:, None]).sum(axis=0) / w.sum()
        out = []
        for h in hist:
            v = h[2] - mu
            out.append(v / (np.linalg.norm(v) + 1e-12))
        return out

    def maybe_live_relabel(self, t_now: float) -> Optional[list[tuple[float, float, str, str]]]:
        """Periodic session re-clustering fed back into the live prototypes.

        Every ``live_relabel_sec`` of stream time (once enough long pieces
        exist): :meth:`relabel`, then each corrected speaker's prototype is
        rebuilt from its long pieces (normalized mean, duration weight) and
        the history's current ids follow the correction, so later live
        labels use clean per-speaker centroids instead of drifted merges.
        Returns the relabel segments (emitted id → corrected id), else None.
        """
        cfg = self.config
        if cfg.live_relabel_sec <= 0 or t_now - self._last_live_relabel < cfg.live_relabel_sec:
            return None
        if sum(1 for h in self._history if h[4] >= 0) < cfg.live_relabel_min_pieces:
            return None
        self._last_live_relabel = t_now
        segs = self.relabel()
        self._apply_relabel(segs)
        return segs

    def _apply_relabel(self, segs: list[tuple[float, float, str, str]]) -> None:
        """Rebuild prototypes of corrected ids; other prototypes stay."""
        sums: dict[str, np.ndarray] = {}
        dur: dict[str, float] = {}
        last: dict[str, float] = {}
        order: list[str] = []
        for h, (_t0, _t1, _old, new) in zip(self._history, segs):
            h[5] = new
            if new not in last:
                order.append(new)
            last[new] = max(last.get(new, -1e9), h[1])
            if h[4] >= 0:
                sums[new] = sums.get(new, 0.0) + h[2]
                dur[new] = dur.get(new, 0.0) + (h[1] - h[0])
        mem = float(max(1, self.config.speaker_memory))
        by_id = {p.spk_id: p for p in self._prototypes}
        for spk in order:
            if spk not in sums:
                continue
            cent = _l2_normalize(np.asarray(sums[spk], dtype=np.float32))
            p = by_id.get(spk)
            if p is None:
                self._touch += 1
                p = _Prototype(spk_id=spk, centroid=cent, weight=1.0, last_end=last[spk], touch=self._touch)
                self._prototypes.append(p)
                by_id[spk] = p
            p.centroid = cent
            p.weight = min(dur[spk], mem)
            p.last_end = max(p.last_end, last[spk])
        if self._history:
            self._last_spk = self._history[-1][5]
        self._enforce_soft_cap()

    def find_turn_cut(
        self,
        audio: np.ndarray,
        sr: int,
        lo: int,
        hi: int,
        win: int,
        threshold: float,
        pause_sec: float,
        pause_db: float,
        after: int,
    ) -> tuple[int, int, int, int]:
        """Earliest pause with a voice change across it (turn commit).

        Pauses are quiet runs (:func:`_pause_mask`) of the open utterance
        ``audio``; a pause centred at c in [lo, hi] and later than
        ``after`` qualifies when the ``win`` samples before and after it
        embed with cosine < ``threshold``. Stateless (thread-safe).
        Returns (cut sample or -1, last pause centre examined or ``after``,
        pause start, pause end).
        """
        if self._embedder is None or hi <= lo or win <= 0:
            return -1, after, -1, -1
        mask = _pause_mask(audio, sr, pause_sec, pause_db)
        frame = max(1, int(0.02 * sr))
        nf = int(mask.size)
        checked = after
        i = 0
        while i < nf:
            if not mask[i]:
                i += 1
                continue
            j = i
            while j < nf and mask[j]:
                j += 1
            c = ((i + j) // 2) * frame + frame // 2
            if c > hi:
                break
            if c >= lo and c > after and c - win >= 0 and c + win <= audio.size:
                checked = c
                left = self.embed(audio[c - win : c])
                right = self.embed(audio[c : c + win])
                if float(np.dot(left, right)) < threshold:
                    radius = (j - i) * frame // 2
                    cut = _quietest(audio, c, radius, frame)
                    return cut, checked, i * frame, j * frame
            i = j
        return -1, checked, -1, -1

    def try_load_segmentation_model(self, path: str | Path) -> bool:
        """Load pyannote segmentation-3.0 (NumPy forward; no extra deps)."""
        path = Path(path)
        if not path.is_file():
            return False
        try:
            from .segmentation import PyannoteSegmenter

            self._segmenter = PyannoteSegmenter(path)
            self.config.segmentation_model = str(path)
            return True
        except Exception:  # noqa: BLE001
            self._segmenter = None
            return False

    def _apply_segmentation(
        self,
        audio: np.ndarray,
        sr: int,
        t0: float,
        pieces: list[SpeakerPiece],
        cls: np.ndarray,
    ) -> list[SpeakerPiece]:
        from .segmentation import FRAME_SHIFT, POWERSET, frame_to_sample

        cfg = self.config
        n_frames = cls.size
        # Sample span of each frame (centre ± shift/2), clipped.
        f_lo = np.clip(
            np.array([frame_to_sample(f) - FRAME_SHIFT // 2 for f in range(n_frames)]),
            0,
            audio.size,
        )
        f_hi = np.clip(f_lo + FRAME_SHIFT, 0, audio.size)
        out: list[SpeakerPiece] = []
        for piece in pieces:
            inside = (f_lo >= piece.start) & (f_hi <= piece.end)
            idx = np.flatnonzero(inside)
            if idx.size == 0:
                out.append(piece)
                continue
            # Dominant local speaker = most exclusive frames in the piece.
            excl = np.zeros(3)
            for c in cls[idx]:
                if len(POWERSET[c]) == 1:
                    excl[POWERSET[c][0]] += 1
            dom = int(np.argmax(excl)) if excl.any() else -1
            new_ov = list(piece.overlaps)
            if cfg.seg_overlap and dom >= 0:
                new_ov.extend(
                    self._seg_overlaps(audio, sr, piece, cls, idx, f_lo, f_hi, dom)
                )
            piece = piece._replace(overlaps=tuple(new_ov))
            if cfg.seg_aizuchi and dom >= 0:
                out.extend(
                    self._seg_aizuchi(audio, sr, t0, piece, cls, idx, f_lo, f_hi, dom)
                )
            else:
                out.append(piece)
        return out

    def _runs(
        self, mask: np.ndarray, idx: np.ndarray, min_frames: int
    ) -> list[tuple[int, int]]:
        """Contiguous runs (frame indices into ``idx``) of True."""
        runs: list[tuple[int, int]] = []
        start = None
        for j, ok in enumerate(mask):
            if ok and start is None:
                start = j
            elif not ok and start is not None:
                if j - start >= min_frames:
                    runs.append((int(idx[start]), int(idx[j - 1]) + 1))
                start = None
        if start is not None and len(mask) - start >= min_frames:
            runs.append((int(idx[start]), int(idx[-1]) + 1))
        return runs

    def _partner(
        self, emb: Optional[np.ndarray], primary: str
    ) -> Optional[str]:
        """Most similar *other* known voice for an overlapped / short run."""
        if emb is None or emb.size == 0 or not self._prototypes:
            return None
        sims = self._similarities(_l2_normalize(emb))
        best, best_sim = None, -1.0
        for i, p in enumerate(self._prototypes):
            if p.spk_id == primary or not np.any(p.centroid):
                continue
            if float(sims[i]) > best_sim:
                best, best_sim = p.spk_id, float(sims[i])
        return best

    def _seg_overlaps(self, audio, sr, piece, cls, idx, f_lo, f_hi, dom):
        from .segmentation import FRAME_SHIFT, POWERSET

        cfg = self.config
        min_frames = max(1, int(cfg.seg_min_overlap_sec * sr / FRAME_SHIFT))
        two = np.array([len(POWERSET[c]) == 2 and dom in POWERSET[c] for c in cls[idx]])
        found: list[tuple[int, int, str]] = []
        for a, b in self._runs(two, idx, min_frames):
            others = {o for c in cls[a:b] for o in POWERSET[c] if o != dom}
            partner_local = min(others) if others else None
            # Prefer the partner's exclusive frames in the segment for identity.
            emb = None
            if partner_local is not None:
                excl = np.flatnonzero(
                    np.array([POWERSET[c] == (partner_local,) for c in cls])
                )
                if excl.size * FRAME_SHIFT >= int(0.4 * sr):
                    clip = np.concatenate([audio[f_lo[f] : f_hi[f]] for f in excl])
                    emb = self.embed(clip)
            if emb is None:
                emb = self.embed(audio[f_lo[a] : f_hi[b - 1]])
            # Unknown partner (no second known voice yet) still flags the
            # range — suite parity for ``overlapped`` / ``overlap_ranges``.
            spk = self._partner(emb, piece.speaker)
            found.append((int(f_lo[a]), int(f_hi[b - 1]), spk))
        return found

    def _seg_aizuchi(self, audio, sr, t0, piece, cls, idx, f_lo, f_hi, dom):
        """Split exclusive runs of another local speaker out of ``piece``."""
        from .segmentation import FRAME_SHIFT, POWERSET

        cfg = self.config
        min_frames = max(1, int(cfg.seg_min_aizuchi_sec * sr / FRAME_SHIFT))
        other = np.array(
            [len(POWERSET[c]) == 1 and POWERSET[c][0] != dom for c in cls[idx]]
        )
        runs = self._runs(other, idx, min_frames)
        if not runs:
            return [piece]
        out: list[SpeakerPiece] = []
        cursor = piece.start
        pi = self._index_of(piece.speaker)
        frag = int(0.2 * sr)  # never leave sub-0.2 s fragments
        for a, b in runs:
            lo, hi = int(f_lo[a]), int(f_hi[b - 1])
            if lo - cursor < frag:
                lo = cursor
            if piece.end - hi < frag:
                hi = piece.end
            if hi - lo > int(cfg.min_piece_sec * sr) * 2:
                continue  # long run: change detection's job, not aizuchi
            emb = self.embed(audio[lo:hi])
            sims = self._similarities(_l2_normalize(emb)) if emb.size else np.zeros(0)
            spk = self._partner(emb, piece.speaker)
            if spk is None or pi < 0:
                continue
            si = self._index_of(spk)
            # Only when the voice really is closer to the partner.
            if sims.size and float(sims[si]) <= float(sims[pi]):
                continue
            if lo > cursor:
                out.append(piece._replace(start=cursor, end=lo, overlaps=_clip_ov(piece.overlaps, cursor, lo)))
            out.append(SpeakerPiece(lo, hi, spk))
            self._touch_proto(si, t0 + hi / sr)
            cursor = hi
        if not out:
            return [piece]
        if cursor < piece.end:
            out.append(piece._replace(start=cursor, end=piece.end, overlaps=_clip_ov(piece.overlaps, cursor, piece.end)))
        if pi >= 0:
            self._touch_proto(pi, t0 + piece.end / sr)
        return out

    def _window_overlaps(
        self,
        pieces: list[SpeakerPiece],
        starts: list[int],
        w_embs: np.ndarray,
        sr: int,
    ) -> list[SpeakerPiece]:
        """Flag windows whose embedding mixes the piece speaker + another."""
        cfg = self.config
        win = int(cfg.change_window_sec * sr)
        hop = max(1, int(cfg.change_hop_sec * sr))
        idx = {p.spk_id: i for i, p in enumerate(self._prototypes)}
        found: dict[int, list[tuple[int, int, str]]] = {}
        for s, emb in zip(starts, w_embs):
            center = s + win // 2
            k = next(
                (j for j, p in enumerate(pieces) if p.start <= center < p.end),
                -1,
            )
            if k < 0 or pieces[k].overlaps:
                continue
            primary = idx.get(pieces[k].speaker, -1)
            pair = self._mixture(self._similarities(_l2_normalize(emb)))
            if pair is None or primary not in pair:
                continue
            other = pair[1] if pair[0] == primary else pair[0]
            lo = max(pieces[k].start, s + (win - hop) // 2)
            hi = min(pieces[k].end, s + (win + hop) // 2)
            if hi > lo:
                found.setdefault(k, []).append(
                    (lo, hi, self._prototypes[other].spk_id)
                )
        if not found:
            return pieces
        out = list(pieces)
        for k, ranges in found.items():
            merged: list[tuple[int, int, str]] = []
            for lo, hi, spk in sorted(ranges):
                if merged and merged[-1][2] == spk and lo <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(hi, merged[-1][1]), spk)
                else:
                    merged.append((lo, hi, spk))
            out[k] = out[k]._replace(overlaps=tuple(merged))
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
    ) -> tuple[
        list[tuple[int, int]],
        list[Optional[np.ndarray]],
        list[int],
        Optional[np.ndarray],
    ]:
        """Pieces, their embeddings (None → embed later), window grid."""
        cfg = self.config
        n = int(audio.size)
        win = int(cfg.change_window_sec * sr)
        hop = max(1, int(cfg.change_hop_sec * sr))
        min_piece = int(cfg.min_piece_sec * sr)
        can_split = cfg.change_detection and n >= max(2 * min_piece, win + hop)
        # Overlap windows only pay off once two partners exist.
        # Stateless (thread-safe): do not consult prototypes here.
        want_ov = cfg.overlap_detection and n >= win + hop
        if self._embedder is None or win <= 0 or not (can_split or want_ov):
            return [(0, n)], [None], [], None

        starts = list(range(0, n - win + 1, hop))
        if starts[-1] + win < n:
            starts.append(n - win)  # tail-aligned last window
        w_embs = np.stack([self.embed(audio[s : s + win]) for s in starts])

        cuts = (
            self._change_points(audio, sr, starts, win, w_embs, min_piece)
            if can_split
            else []
        )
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
        return spans, embs, starts, w_embs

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
        paused = _pause_mask(audio, sr, cfg.pause_min_sec, cfg.pause_db)
        frame = max(1, int(0.02 * sr))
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
            # Relaxed bar when a real pause lies within ±hop/2 of b.
            hop = int(cfg.change_hop_sec * sr)
            f0 = max(0, (b - hop // 2) // frame)
            f1 = min(paused.size, (b + hop // 2) // frame + 1)
            bar = (
                max(cfg.change_threshold, cfg.pause_change_threshold)
                if paused.size and paused[f0:f1].any()
                else cfg.change_threshold
            )
            if sim < bar:
                cands.append((sim, b))
        cuts: list[int] = []
        for _sim, b in sorted(cands):
            if all(abs(b - c) >= min_piece for c in cuts):
                cuts.append(b)
        # Snap each cut within ±hop/2: into a pause, or the quietest 20 ms.
        hop = int(cfg.change_hop_sec * sr)
        mode = (cfg.change_cut or "quietest").strip().lower()
        snap_mask = (
            _pause_mask(audio, sr, cfg.change_snap_pause_sec, cfg.change_snap_db)
            if mode in ("pause", "pause_only")
            else np.zeros(0, dtype=bool)
        )
        snapped_raw: list[int] = []
        for c in cuts:
            p = _pause_center(snap_mask, c, hop // 2, frame)
            if p >= 0:
                snapped_raw.append(p)
            elif mode != "pause_only":
                snapped_raw.append(_quietest(audio, c, hop // 2, int(0.02 * sr)))
        snapped = sorted(snapped_raw)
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


def _clip_ov(
    ovs: tuple[tuple[int, int, str], ...], lo: int, hi: int
) -> tuple[tuple[int, int, str], ...]:
    return tuple(
        (max(a, lo), min(b, hi), s) for a, b, s in ovs if min(b, hi) > max(a, lo)
    )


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
            out[-1] = SpeakerPiece(
                out[-1].start,
                p.end,
                p.speaker,
                overlaps=out[-1].overlaps + p.overlaps,
            )
        else:
            out.append(p)
    return out


def _pause_mask(audio: np.ndarray, sr: int, min_sec: float, rel_db: float) -> np.ndarray:
    """Per 20 ms frame: inside a quiet run of at least ``min_sec``."""
    frame = max(1, int(0.02 * sr))
    nf = audio.size // frame
    if nf < 3 or min_sec <= 0:
        return np.zeros(0, dtype=bool)
    rms = np.sqrt(np.mean(audio[: nf * frame].reshape(nf, frame) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    quiet = db < float(np.percentile(db, 90)) - float(rel_db)
    need = max(1, int(round(min_sec / 0.02)))
    out = np.zeros(nf, dtype=bool)
    i = 0
    while i < nf:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < nf and quiet[j]:
            j += 1
        if j - i >= need:
            out[i:j] = True
        i = j
    return out


def _pause_center(mask: np.ndarray, center: int, radius: int, frame: int) -> int:
    """Middle sample of the paused run nearest ``center`` (-1: none).

    ``mask`` is a per-frame :func:`_pause_mask`; only runs overlapping
    ``center +- radius`` count.
    """
    if mask.size == 0 or frame <= 0:
        return -1
    f_lo = max(0, (center - radius) // frame)
    f_hi = min(mask.size, (center + radius) // frame + 1)
    best, best_d = -1, None
    i = f_lo
    while i < f_hi:
        if not mask[i]:
            i += 1
            continue
        a = i
        while a > 0 and mask[a - 1]:
            a -= 1
        b = i
        while b < mask.size and mask[b]:
            b += 1
        mid = (a + b) * frame // 2
        d = abs(mid - center)
        if best_d is None or d < best_d:
            best, best_d = mid, d
        i = b
    return best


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
