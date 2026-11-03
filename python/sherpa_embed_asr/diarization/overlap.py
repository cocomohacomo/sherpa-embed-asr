"""Second simultaneous voice: pyannote segmentation-3.0 (overlap ranges +
overlapped aizuchi, Phase 12) and the embedding-mixture heuristic.

Mixin of :class:`~sherpa_embed_asr.diarization.OnlineSpeakerClusterer`
(state lives there).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .options import SpeakerPiece
from .audio import _clip_ov, _l2_normalize


class _OverlapMixin:
    """Methods only; mixed into OnlineSpeakerClusterer."""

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

    def try_load_segmentation_model(self, path: str | Path) -> bool:
        """Load pyannote segmentation-3.0 (NumPy forward; no extra deps)."""
        path = Path(path)
        if not path.is_file():
            return False
        try:
            from ..segmentation import PyannoteSegmenter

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
        from ..segmentation import FRAME_SHIFT, POWERSET, frame_to_sample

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
        from ..segmentation import FRAME_SHIFT, POWERSET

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
        from ..segmentation import FRAME_SHIFT, POWERSET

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
