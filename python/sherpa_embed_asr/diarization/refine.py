"""Frame-level piece refinement from segmentation-3.0 (DER, low RTF).

Uses frames already computed in :meth:`analyze` (no extra model). Splits a
piece at a local-speaker change and/or at long in-piece pauses, then
tightens each span to speech. Measured helpful for file DER when the
session ends with ``relabel()`` (docs from onnx-embed-diarization
``docs/der-refactor.md``); leave off for live until re-measured.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .options import SpeakerPiece


class _RefineMixin:
    """Methods only; mixed into OnlineSpeakerClusterer."""

    def _frame_refine(
        self,
        analysis,
        t0: float,
        pieces: list[SpeakerPiece],
    ) -> list[SpeakerPiece]:
        """Refine ``pieces`` using ``analysis.seg_classes`` (fail-open)."""
        if analysis.seg_classes is None or not pieces:
            return pieces
        cfg = self.config
        if not cfg.frame_refine and not cfg.seg_change_split:
            return pieces
        try:
            return self._frame_refine_impl(analysis, t0, pieces)
        except Exception:  # noqa: BLE001 — keep host pieces
            return pieces

    def _frame_refine_impl(
        self,
        analysis,
        t0: float,
        pieces: list[SpeakerPiece],
    ) -> list[SpeakerPiece]:
        from ..segmentation import FRAME_SHIFT, POWERSET, frame_to_sample

        cfg = self.config
        audio, sr = analysis.audio, analysis.sample_rate
        cls = np.asarray(analysis.seg_classes).reshape(-1)
        n = int(audio.size)
        centre = np.clip(
            np.array([frame_to_sample(f) for f in range(cls.size)]), 0, n
        )
        speech = cls > 0
        local = np.array(
            [
                POWERSET[c][0] if len(POWERSET[c]) == 1 else -1
                for c in cls
            ]
        )

        def frames_in(a: int, b: int) -> np.ndarray:
            return np.flatnonzero((centre >= a) & (centre < b))

        def runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
            out: list[tuple[int, int, bool]] = []
            i = 0
            while i < mask.size:
                j = i
                while j < mask.size and mask[j] == mask[i]:
                    j += 1
                out.append((i, j, bool(mask[i])))
                i = j
            return out

        out: list[SpeakerPiece] = []
        for p in pieces:
            subs: list[tuple[int, int, str]] = [(p.start, p.end, p.speaker)]
            idx = frames_in(p.start, p.end)
            if cfg.seg_change_split and idx.size:
                loc = local[idx]
                seq = [
                    (k, int(loc[k]))
                    for k in range(loc.size)
                    if loc[k] >= 0
                ]
                cut: Optional[int] = None
                if seq:
                    first = seq[0][1]
                    for k, spk in seq:
                        if spk != first:
                            left = sum(
                                1 for kk, s2 in seq if kk < k and s2 == first
                            )
                            right = sum(
                                1 for kk, s2 in seq if kk >= k and s2 == spk
                            )
                            if (
                                min(left, right) * FRAME_SHIFT / sr
                                >= cfg.seg_change_min_sec
                            ):
                                cut = int(centre[idx[k]])
                            break
                if cut is not None and p.start < cut < p.end:
                    k0 = round(t0 + p.start / sr, 3)
                    k1 = round(t0 + p.end / sr, 3)
                    self._history = [
                        h
                        for h in self._history
                        if (round(h[0], 3), round(h[1], 3)) != (k0, k1)
                    ]
                    subs = []
                    for a, b in ((p.start, cut), (cut, p.end)):
                        emb = self.embed(audio[a:b])
                        spk, _ = self._assign(
                            emb,
                            t0 + a / sr,
                            t0 + b / sr,
                            allow_sticky=False,
                        )
                        self._record(emb, t0 + a / sr, t0 + b / sr, spk)
                        subs.append((a, b, spk))
            if not cfg.frame_refine:
                for a, b, spk in subs:
                    ov = tuple(
                        o for o in p.overlaps if o[1] > a and o[0] < b
                    )
                    out.append(SpeakerPiece(a, b, spk, a, b, ov))
                continue
            for a, b, spk in subs:
                fi = frames_in(a, b)
                ov = tuple(o for o in p.overlaps if o[1] > a and o[0] < b)
                if fi.size == 0:
                    out.append(SpeakerPiece(a, b, spk, a, b, ov))
                    continue
                rr = runs(speech[fi])
                min_pause = cfg.pause_split_sec * sr / FRAME_SHIFT
                spans: list[list[int]] = []
                cur: Optional[list[int]] = None
                for i, j, sp in rr:
                    if sp:
                        cur = [i, j] if cur is None else [cur[0], j]
                    elif cur is not None and (j - i) >= min_pause:
                        spans.append(cur)
                        cur = None
                if cur is not None:
                    spans.append(cur)
                if not spans:
                    out.append(SpeakerPiece(a, b, spk, a, b, ov))
                    continue
                bounds = (
                    [a]
                    + [
                        int(
                            (
                                centre[fi[spans[k][1] - 1]]
                                + centre[fi[spans[k + 1][0]]]
                            )
                            // 2
                        )
                        for k in range(len(spans) - 1)
                    ]
                    + [b]
                )
                for k, (i, j) in enumerate(spans):
                    lo, hi = bounds[k], bounds[k + 1]
                    s0 = max(lo, int(centre[fi[i]]) - FRAME_SHIFT // 2)
                    s1 = min(hi, int(centre[fi[j - 1]]) + FRAME_SHIFT // 2)
                    out.append(
                        SpeakerPiece(
                            lo,
                            hi,
                            spk,
                            s0,
                            max(s1, s0 + 1),
                            tuple(
                                o
                                for o in ov
                                if o[1] > lo and o[0] < hi
                            ),
                        )
                    )
        return out
