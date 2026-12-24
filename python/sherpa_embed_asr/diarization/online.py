"""Online speaker clustering: live assignment, embeddings, prototypes.

Concerns split into mixins: :mod:`.relabel` (session re-labeling),
:mod:`.change` (in-segment change split), :mod:`.overlap` (second voice).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from .options import Embedder, DiarizationConfig, SpeakerPiece, SegmentAnalysis, _Prototype
from .audio import _trim_pieces, _merge_adjacent, _l2_normalize, _band_energy_fingerprint
from .change import _ChangeMixin
from .overlap import _OverlapMixin
from .refine import _RefineMixin
from .relabel import _RelabelMixin


@dataclass
class OnlineSpeakerClusterer(
    _RelabelMixin, _ChangeMixin, _OverlapMixin, _RefineMixin
):
    """Cosine online clustering → anonymous ``spk_N`` (unbounded)."""

    config: DiarizationConfig = field(default_factory=DiarizationConfig)
    _prototypes: list[_Prototype] = field(default_factory=list, init=False)
    _next_id: int = field(default=0, init=False)
    _touch: int = field(default=0, init=False)
    _last_spk: Optional[str] = field(default=None, init=False)
    _last_end: float = field(default=-1e9, init=False)
    _dim: int = field(default=0, init=False)
    _embedder: Optional[Embedder] = field(default=None, init=False, repr=False)
    _embedder_many: Optional[
        Callable[[Sequence[np.ndarray], int], Sequence[np.ndarray]]
    ] = field(default=None, init=False, repr=False)
    _segmenter: Optional[object] = field(default=None, init=False, repr=False)
    # Phase 17: labeled pieces [t0, t1, emb, spk, micro] + micro-cluster sums.
    _history: list = field(default_factory=list, init=False, repr=False)
    _micro: list = field(default_factory=list, init=False, repr=False)
    _last_live_relabel: float = field(default=0.0, init=False, repr=False)
    # Running duration-weighted sum of long-piece embeddings (session mean).
    _mu_sum: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _mu_w: float = field(default=0.0, init=False, repr=False)
    _mu_n: int = field(default=0, init=False, repr=False)
    # Speakers created during the current label_analyzed call (retract()).
    _created: list = field(default_factory=list, init=False, repr=False)
    # The engine merges for the soft cap only after it retracted the job's
    # text-less speakers (enforce_soft_cap), so a phantom never merges two
    # real voices. Direct users keep the immediate merge.
    defer_soft_cap: bool = field(default=False, init=False, repr=False)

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
        self._created = []

    @property
    def speaker_count(self) -> int:
        return len(self._prototypes)

    def enforce_soft_cap(self) -> None:
        """Merge down to the soft cap now (after deferred creations)."""
        self._enforce_soft_cap()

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
        if cfg.x_micro > 0 and sims.size:
            sims = self._micro_similarities(emb, sims)
        best_i = int(np.argmax(sims)) if sims.size else -1
        sticky_thr = min(cfg.sticky_similarity, cfg.similarity_threshold)
        # live_center: the session-centred cosine may only *split* — a voice
        # joins a prototype when the raw AND the centred cosine pass. Alone,
        # centring merged two English voices in a Chinese-majority meeting
        # (it amplifies traits shared by a subgroup only).
        centred = self._centred_similarities(emb)
        thr = cfg.similarity_threshold
        if centred is None and cfg.live_center:
            thr = max(thr, cfg.warmup_similarity)
        joinable = sims >= thr
        if centred is not None:
            alike = centred >= cfg.live_center_threshold
            if cfg.live_raw_join > 0:  # plainly the same voice: centring has no say
                alike |= sims >= cfg.live_raw_join
            joinable &= alike
            cand = np.where(joinable)[0]
            if cand.size:
                best_i = int(cand[np.argmax(centred[cand])])

        if best_i >= 0 and bool(joinable[best_i]):
            return self._update_proto(best_i, emb, t1, dur), None

        # Too short to trust (aizuchi, fragments): nearest established
        # voice by similarity — *not* sticky, which would hand a listener's
        # 「はい」 to the speaker who was just talking.
        short = best_i >= 0 and dur < cfg.min_new_speaker_sec
        if short and cfg.x_short_center > 0 and centred is not None:
            best_i = int(np.argmax(sims + cfg.x_short_center * centred))
        if short and cfg.x_short_last > 0 and self._last_spk is not None and t0 - self._last_end <= cfg.speaker_gap_seconds:
            li = self._index_of(self._last_spk)
            if li >= 0 and sims[li] + cfg.x_short_last >= sims[best_i]:
                best_i = li
        if short and not cfg.short_piece_sticky:
            return self._touch_proto(best_i, t1), None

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
        young = self._unsettled_match(sims, centred)
        if young >= 0:
            return self._update_proto(young, emb, t1, dur), None
        # Expected speaker count (a prior, not a cap): past it, a further
        # voice needs a longer piece; shorter ones go to the nearest voice.
        if (
            cfg.expected_speakers > 0
            and best_i >= 0
            and len(self._prototypes) >= cfg.expected_speakers
            and dur < cfg.extra_speaker_min_sec
        ):
            return self._touch_proto(best_i, t1), None
        return self._new_speaker(emb, t1, dur), None

    def _micro_similarities(self, emb: np.ndarray, sims: np.ndarray) -> np.ndarray:
        votes: dict = {}
        n: dict = {}
        for h in self._history:
            if h[4] >= 0:
                n[h[4]] = n.get(h[4], 0) + 1
                votes.setdefault(h[4], {}).setdefault(h[5], 0.0)
                votes[h[4]][h[5]] += h[1] - h[0]
        out = sims.copy()
        for k, v in votes.items():
            if n[k] < self.config.x_micro:
                continue
            i = self._index_of(max(v, key=v.get))
            m = self._micro[k]
            if i >= 0:
                out[i] = max(out[i], float(emb @ m) / float(np.linalg.norm(m)))
        return out

    def _unsettled_match(self, sims: np.ndarray, centred: Optional[np.ndarray]) -> int:
        """The nearest speaker known from less than ``min_new_speaker_sec``
        of speech, when close enough for such a short sample; else -1."""
        cfg = self.config
        if cfg.unsettled_similarity <= 0:
            return -1
        floor = min(cfg.unsettled_similarity, cfg.similarity_threshold)
        centred_floor = min(cfg.live_center_sticky, cfg.live_center_threshold)
        best = -1
        for i, p in enumerate(self._prototypes):
            if p.weight >= cfg.min_new_speaker_sec or float(sims[i]) < floor:
                continue
            if centred is not None and float(centred[i]) < centred_floor:
                continue
            if best < 0 or sims[i] > sims[best]:
                best = i
        return best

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

    def label_segment(
        self,
        pcm: Sequence[float] | np.ndarray,
        t0: float,
        sample_rate: Optional[int] = None,
    ) -> list[SpeakerPiece]:
        """Split PCM at speaker changes and label each piece (tests / tools).

        This is **not** user voiceprint naming. The live pipeline calls
        :meth:`analyze` then :meth:`label_analyzed` and never this method.
        ``t0`` is the absolute start time of ``pcm``. Returned sample
        offsets are relative to ``pcm`` and tile it contiguously.
        """
        return self.label_analyzed(self.analyze(pcm, sample_rate), t0)

    def analyze(
        self,
        pcm: Sequence[float] | np.ndarray,
        sample_rate: Optional[int] = None,
    ) -> "SegmentAnalysis":
        """Stateless half of live labeling (thread-safe).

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
        cfg = self.config
        want_seg = bool(cfg.seg_overlap or cfg.seg_aizuchi)
        skip_no_change = bool(cfg.seg_skip_no_change and len(spans) <= 1)
        if (
            self._segmenter is not None
            and n >= int(0.5 * sr)
            and want_seg
            and not skip_no_change
        ):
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
        self._created = []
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
        if analysis.seg_classes is not None:
            try:
                out = self._apply_segmentation(
                    audio, sr, t0, out, analysis.seg_classes
                )
            except Exception:  # noqa: BLE001 — fail-open: keep pieces
                pass
        if self.config.trim_silence_db > 0:
            out = _trim_pieces(audio, sr, out, self.config.trim_silence_db)
        if analysis.seg_classes is not None and (
            self.config.frame_refine or self.config.seg_change_split
        ):
            out = self._frame_refine(analysis, t0, out)
        return out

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

    def embed_many(
        self, clips: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        """L2-normalized embedding for each clip (empty → skip)."""
        many = self._embedder_many
        if many is not None and clips:
            try:
                raw = many(clips, self.config.sample_rate)
                return [
                    _l2_normalize(np.asarray(vec, dtype=np.float32))
                    for vec in raw
                ]
            except Exception:  # noqa: BLE001
                pass
        return [self.embed(clip) for clip in clips]

    def try_load_embedding_model(self, path: str | Path) -> bool:
        """Load CAM++ via sherpa-onnx (one ORT). ``embedder=ort`` is ignored."""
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

            def _run_one(
                stream_audio: np.ndarray, sample_rate: int
            ) -> np.ndarray:
                stream = extractor.create_stream()
                stream.accept_waveform(sample_rate, stream_audio)
                stream.input_finished()
                return np.asarray(
                    extractor.compute(stream), dtype=np.float32
                )

            def _run_many(
                clips: Sequence[np.ndarray], sample_rate: int
            ) -> list[np.ndarray]:
                # sherpa-onnx has no compute_batch; keep one extractor and
                # create_stream+compute per window (true ONNX batch would
                # need a second ORT session).
                return [_run_one(clip, sample_rate) for clip in clips]

            self._embedder = _run_one
            self._embedder_many = _run_many
            self.config.embedding_model = str(path)
            return True
        except Exception:  # noqa: BLE001
            self._embedder = None
            self._embedder_many = None
            return False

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
        proto.uses += 1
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
        if not self.defer_soft_cap:
            before = len(self._prototypes)
            self._enforce_soft_cap()
            if len(self._prototypes) < before:
                # Creating it merged two others: that cannot be undone.
                self._prototypes[-1].retractable = False
        self._created.append(spk_id)
        self._last_spk = spk_id
        self._last_end = t1
        return spk_id

    def created_speakers(self) -> list[tuple[str, int]]:
        """Speakers the last label_analyzed call created, with their use
        counts at that point (the engine retracts those left without text)."""
        out = []
        for spk in self._created:
            i = self._index_of(spk)
            if i >= 0:
                out.append((spk, self._prototypes[i].uses))
        return out

    def retract(
        self, spk_id: str, uses: int, movable: Optional[dict] = None
    ) -> Optional[dict]:
        """Undo a speaker that only text-less pieces created (noise heard as
        a voice): prototype, id, its history records with their micro-cluster
        and session-mean shares. Only when nothing else used it since
        (``uses`` unchanged) and it was never merged / rebuilt. Newer ids
        must all be in ``movable`` ({id: uses}, the same job's other new
        speakers, not emitted yet) with unchanged uses: they move down one so
        the numbering has no gap. Returns {old id: new id} (empty when it was
        the newest), or None and nothing changes."""
        i = self._index_of(spk_id)
        if i < 0 or not spk_id.startswith("spk_"):
            return None
        proto = self._prototypes[i]
        if not proto.retractable or proto.uses != uses:
            return None
        idx = int(spk_id[4:])
        newer = [f"spk_{k}" for k in range(idx + 1, self._next_id)]
        movable = movable or {}
        for nid in newer:
            j = self._index_of(nid)
            if nid not in movable or j < 0 or self._prototypes[j].uses != movable[nid]:
                return None
        drop = [k for k, h in enumerate(self._history) if h[3] == spk_id]
        members = [0] * len(self._micro)
        for h in self._history:
            if h[4] >= 0:
                members[h[4]] += 1
        for k in drop:
            if self._history[k][4] >= 0:
                members[self._history[k][4]] -= 1
        emptied = [m for m, n in enumerate(members) if n == 0]
        for k in drop:
            t0, t1, e, _spk, m, _cur = self._history[k]
            if m < 0:
                continue
            if members[m] > 0:
                self._micro[m] = self._micro[m] - e
            w = max(1e-3, float(t1) - float(t0))
            self._mu_sum = self._mu_sum - w * e
            self._mu_w -= w
            self._mu_n -= 1
        dropped = set(drop)
        self._history = [h for k, h in enumerate(self._history) if k not in dropped]
        if emptied:
            # Micro-clusters left without members go; later indices move down.
            gone = set(emptied)
            remap, kept = {}, []
            for m, sums in enumerate(self._micro):
                if m not in gone:
                    remap[m] = len(kept)
                    kept.append(sums)
            self._micro = kept
            for h in self._history:
                if h[4] >= 0:
                    h[4] = remap[h[4]]
        del self._prototypes[i]
        if self._last_spk == spk_id:
            if self._history:
                self._last_spk, self._last_end = self._history[-1][5], float(self._history[-1][1])
            else:
                self._last_spk, self._last_end = None, -1e9
        renames = {nid: f"spk_{int(nid[4:]) - 1}" for nid in newer}
        for p in self._prototypes:
            p.spk_id = renames.get(p.spk_id, p.spk_id)
        for h in self._history:
            h[3] = renames.get(h[3], h[3])
            h[5] = renames.get(h[5], h[5])
        if self._last_spk in renames:
            self._last_spk = renames[self._last_spk]
        self._created = [renames.get(x, x) for x in self._created if x != spk_id]
        self._next_id -= 1
        return renames

    def _gap_or_new(self, t0: float, t1: float) -> str:
        if (
            self._last_spk is not None
            and (t0 - self._last_end) <= self.config.speaker_gap_seconds
        ):
            self._last_end = t1
            i = self._index_of(self._last_spk)
            if i >= 0:
                self._prototypes[i].uses += 1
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
            best.uses += victim.uses
            best.retractable = False
            self._prototypes = [p for p in self._prototypes if p is not victim]
            if self._last_spk == victim.spk_id:
                self._last_spk = best.spk_id
