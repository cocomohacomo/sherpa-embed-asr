"""In-segment speaker change detection (Phase 11): sliding-window context
similarity, cut placement (quietest / pause / pause_only;
docs/DIAR_CHANGE_SPLIT.md) and the turn-commit cut search.

Mixin of :class:`~sherpa_embed_asr.diarization.OnlineSpeakerClusterer`
(state lives there).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .audio import _pause_mask, _pause_center, _quietest, _l2_normalize


class _ChangeMixin:
    """Methods only; mixed into OnlineSpeakerClusterer."""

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
        ``after`` qualifies when Plan-style hop-grid context windows
        (``change_window_sec`` / ``change_hop_sec``, ≤2 left/right) have
        cosine < ``threshold`` (Phase 23; falls back to ``c±win`` if the
        grid is empty). Stateless (thread-safe).
        Returns (cut sample or -1, last pause centre examined or ``after``,
        pause start, pause end).
        """
        if self._embedder is None or hi <= lo or win <= 0:
            return -1, after, -1, -1
        cfg = self.config
        plan_win = int(cfg.change_window_sec * sr)
        hop = max(1, int(cfg.change_hop_sec * sr))
        use_win = plan_win if plan_win > 0 else win
        n = int(audio.size)
        starts: list[int] = []
        if use_win > 0 and n >= use_win:
            starts = list(range(0, n - use_win + 1, hop))
            if starts and starts[-1] + use_win < n:
                starts.append(n - use_win)
        mask = _pause_mask(audio, sr, pause_sec, pause_db)
        frame = max(1, int(0.02 * sr))
        nf = int(mask.size)
        checked = after
        cache: dict[int, np.ndarray] = {}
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
            if c >= lo and c > after and c - win >= 0 and c + win <= n:
                checked = c
                if starts:
                    left = [k for k, s in enumerate(starts) if s + use_win <= c][-2:]
                    right = [k for k, s in enumerate(starts) if s >= c][:2]
                    if left and right:
                        lv = _l2_normalize(
                            np.stack(
                                [
                                    self._cached_window(
                                        audio, starts[k], use_win, cache
                                    )
                                    for k in left
                                ]
                            ).mean(axis=0)
                        )
                        rv = _l2_normalize(
                            np.stack(
                                [
                                    self._cached_window(
                                        audio, starts[k], use_win, cache
                                    )
                                    for k in right
                                ]
                            ).mean(axis=0)
                        )
                        sim = float(np.dot(lv, rv))
                    else:
                        sim = 1.0
                else:
                    left = self._cached_window(audio, c - win, win, cache)
                    right = self._cached_window(audio, c, win, cache)
                    sim = float(np.dot(left, right))
                if sim < threshold:
                    radius = (j - i) * frame // 2
                    cut = _quietest(audio, c, radius, frame)
                    return cut, checked, i * frame, j * frame
            i = j
        return -1, checked, -1, -1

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
        # Stateless (thread-safe): do not consult prototypes here.
        if self._embedder is None or win <= 0 or not can_split:
            return [(0, n)], [None], [], None

        starts = list(range(0, n - win + 1, hop))
        if starts[-1] + win < n:
            starts.append(n - win)  # tail-aligned last window
        needed = self._needed_change_windows(
            audio, sr, starts, win, hop, min_piece
        )
        if not needed:
            # pause_only with no snappable pause: one full-clip embed later.
            return [(0, n)], [None], starts, None
        clips = [audio[starts[i] : starts[i] + win] for i in needed]
        vecs = self.embed_many(clips)
        dim = int(vecs[0].size)
        w_embs = np.full((len(starts), dim), np.nan, dtype=np.float32)
        for i, vec in zip(needed, vecs):
            w_embs[i] = vec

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
            valid = [i for i in inside if np.isfinite(w_embs[i, 0])]
            # Partial coverage (sparse pause_only windows) would bias the
            # piece toward the cut; fall back to a full-piece embed later.
            if valid and len(valid) == len(inside):
                embs.append(_l2_normalize(w_embs[valid].mean(axis=0)))
            else:
                embs.append(None)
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
            ctx = left + right
            if (
                not left
                or not right
                or not np.all(np.isfinite(w_embs[ctx, 0]))
            ):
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

    def _cached_window(
        self,
        audio: np.ndarray,
        start: int,
        win: int,
        cache: dict[int, np.ndarray],
    ) -> np.ndarray:
        """Embed ``audio[start:start+win]``, reusing ``cache`` by start."""
        got = cache.get(start)
        if got is None:
            got = self.embed(audio[start : start + win])
            cache[start] = got
        return got

    def _needed_change_windows(
        self,
        audio: np.ndarray,
        sr: int,
        starts: Sequence[int],
        win: int,
        hop: int,
        min_piece: int,
    ) -> list[int]:
        """Window indices that can affect a cut (all hops, or pause_only).

        Product ``change_cut=pause_only`` drops any hop that cannot snap
        into a pause, so those CAM++ forwards are skipped. Other modes
        still embed the full hop grid (cut placement without a pause).
        """
        n_win = len(starts)
        mode = (self.config.change_cut or "quietest").strip().lower()
        if mode != "pause_only":
            return list(range(n_win))
        n = int(audio.size)
        frame = max(1, int(0.02 * sr))
        snap_mask = _pause_mask(
            audio,
            sr,
            self.config.change_snap_pause_sec,
            self.config.change_snap_db,
        )
        needed: set[int] = set()
        for s in starts:
            b = s + win
            if b < min_piece or n - b < min_piece:
                continue
            if _pause_center(snap_mask, b, hop // 2, frame) < 0:
                continue
            left = [j for j, sj in enumerate(starts) if sj + win <= b][-2:]
            right = [j for j, sj in enumerate(starts) if sj >= b][:2]
            needed.update(left)
            needed.update(right)
        return sorted(needed)
