"""Frame-level DER mirrored from suite ``diarization/metrics.py``.

Eval-only (not on the product hot path). Segments are
``(start_sec, end_sec, speaker_id)``.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

_STEP = 0.01

Turn = tuple[float, float, str]


@dataclass(frozen=True)
class DiarizationScore:
    """DER and breakdown; times are seconds."""

    reference_seconds: float
    missed: float
    false_alarm: float
    confusion: float
    reference_speakers: int
    hypothesis_speakers: int
    mapping: tuple[tuple[str, Optional[str]], ...]

    @property
    def der(self) -> float:
        """(missed + false_alarm + confusion) / reference speech time."""
        if self.reference_seconds <= 0:
            return 0.0
        error = self.missed + self.false_alarm + self.confusion
        return error / self.reference_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "der": self.der,
            "reference_seconds": self.reference_seconds,
            "missed": self.missed,
            "false_alarm": self.false_alarm,
            "confusion": self.confusion,
            "reference_speakers": self.reference_speakers,
            "hypothesis_speakers": self.hypothesis_speakers,
            "mapping": [
                {"hyp": h, "ref": r} for h, r in self.mapping
            ],
        }


@dataclass(frozen=True)
class OverlapDetection:
    """Overlap (2+ speakers) detection quality; times are seconds."""

    reference_seconds: float
    detected_seconds: float
    hit_seconds: float

    @property
    def precision(self) -> float:
        if self.detected_seconds <= 0:
            return 0.0
        return self.hit_seconds / self.detected_seconds

    @property
    def recall(self) -> float:
        if self.reference_seconds <= 0:
            return 0.0
        return self.hit_seconds / self.reference_seconds

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        if total <= 0:
            return 0.0
        return 2 * self.precision * self.recall / total

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_seconds": self.reference_seconds,
            "detected_seconds": self.detected_seconds,
            "hit_seconds": self.hit_seconds,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass(frozen=True)
class RegionScores:
    """DER split into single-speaker vs overlap regions."""

    all: DiarizationScore
    single: DiarizationScore
    overlap: DiarizationScore
    detection: OverlapDetection

    def to_dict(self) -> dict[str, Any]:
        return {
            "all": self.all.to_dict(),
            "single": self.single.to_dict(),
            "overlap": self.overlap.to_dict(),
            "detection": self.detection.to_dict(),
        }


def score_diarization(
    reference: Sequence[Turn],
    hypothesis: Sequence[Turn],
    *,
    step: float = _STEP,
    collar: float = 0.0,
) -> DiarizationScore:
    """Compare turn lists at ``step``-second frames (suite mapping).

    ``collar`` > 0: frames within that many seconds of a reference turn
    start / end are not scored (the usual 0.25 s forgiveness for boundary
    timing, so the remaining error is about who spoke, not when exactly).
    """
    frames = _Frames.build(reference, hypothesis, step)
    if collar <= 0:
        return frames.score()
    mask = np.ones(frames.ref.shape[1], dtype=bool)
    for start, stop, _spk in reference:
        for t in (start, stop):
            a = max(0, int(np.floor((t - collar) / step)))
            b = min(mask.size, int(np.ceil((t + collar) / step)) + 1)
            mask[a:b] = False
    return frames.score(mask)


def score_regions(
    reference: Sequence[Turn],
    hypothesis: Sequence[Turn],
    *,
    step: float = _STEP,
) -> RegionScores:
    """Overall / single / overlap DER plus overlap detection."""
    frames = _Frames.build(reference, hypothesis, step)
    ref_count = frames.ref.sum(axis=0)
    hyp_count = frames.hyp.sum(axis=0)
    truth = ref_count >= 2
    found = hyp_count >= 2
    return RegionScores(
        all=frames.score(),
        single=frames.score(ref_count == 1),
        overlap=frames.score(truth),
        detection=OverlapDetection(
            reference_seconds=float(truth.sum() * step),
            detected_seconds=float(found.sum() * step),
            hit_seconds=float((truth & found).sum() * step),
        ),
    )


def parse_rttm(path: Path | str) -> list[Turn]:
    """Parse SPEAKER lines from an RTTM file into turns."""
    turns: list[Turn] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        parts = line.split()
        if len(parts) < 8 or parts[0].upper() != "SPEAKER":
            continue
        start = float(parts[3])
        dur = float(parts[4])
        spk = parts[7]
        turns.append((start, start + dur, spk))
    return turns


def turns_to_rttm(
    turns: Iterable[Turn],
    *,
    file_id: str = "utt",
) -> str:
    """Serialize turns as RTTM SPEAKER lines."""
    lines: list[str] = []
    for start, end, spk in turns:
        dur = max(0.0, end - start)
        lines.append(
            f"SPEAKER {file_id} 1 {start:.3f} {dur:.3f} "
            f"<NA> <NA> {spk} <NA> <NA>"
        )
    return "\n".join(lines) + ("\n" if lines else "")


@dataclass(frozen=True)
class _Frames:
    ref: np.ndarray
    hyp: np.ndarray
    ref_names: list[str]
    hyp_names: list[str]
    mapping: dict[int, Optional[int]]
    step: float

    @classmethod
    def build(
        cls,
        reference: Sequence[Turn],
        hypothesis: Sequence[Turn],
        step: float,
    ) -> "_Frames":
        if step <= 0:
            raise ValueError("step must be positive")
        ref_names = sorted({speaker for _s, _e, speaker in reference})
        hyp_names = sorted({speaker for _s, _e, speaker in hypothesis})
        end = max(
            [stop for _s, stop, _n in (*reference, *hypothesis)] or [0.0]
        )
        frames = int(np.ceil(end / step)) + 1
        ref = _activity(reference, ref_names, frames, step)
        hyp = _activity(hypothesis, hyp_names, frames, step)
        overlap = ref.astype(np.int64) @ hyp.T.astype(np.int64)
        return cls(
            ref, hyp, ref_names, hyp_names, _best_mapping(overlap), step
        )

    def score(self, mask: Optional[np.ndarray] = None) -> DiarizationScore:
        keep = (
            np.ones(self.ref.shape[1], dtype=bool)
            if mask is None
            else mask
        )
        ref = self.ref[:, keep]
        hyp = self.hyp[:, keep]
        ref_count = ref.sum(axis=0)
        hyp_count = hyp.sum(axis=0)
        correct = np.zeros(ref.shape[1], dtype=np.int64)
        for hyp_index, ref_index in self.mapping.items():
            if ref_index is not None:
                correct += ref[ref_index] & hyp[hyp_index]
        missed = np.maximum(ref_count - hyp_count, 0).sum()
        false_alarm = np.maximum(hyp_count - ref_count, 0).sum()
        confusion = (np.minimum(ref_count, hyp_count) - correct).sum()
        step = self.step
        return DiarizationScore(
            reference_seconds=float(ref_count.sum() * step),
            missed=float(missed * step),
            false_alarm=float(false_alarm * step),
            confusion=float(confusion * step),
            reference_speakers=len(self.ref_names),
            hypothesis_speakers=len(self.hyp_names),
            mapping=tuple(
                (
                    self.hyp_names[hyp_index],
                    self.ref_names[ref_index]
                    if ref_index is not None
                    else None,
                )
                for hyp_index, ref_index in sorted(self.mapping.items())
            ),
        )


def _activity(
    turns: Sequence[Turn],
    names: Sequence[str],
    frames: int,
    step: float,
) -> np.ndarray:
    index = {name: position for position, name in enumerate(names)}
    active = np.zeros((len(names), frames), dtype=bool)
    for start, stop, speaker in turns:
        begin = max(0, int(round(start / step)))
        finish = min(frames, int(round(stop / step)))
        if finish > begin:
            active[index[speaker], begin:finish] = True
    return active


def _best_mapping(overlap: np.ndarray) -> dict[int, Optional[int]]:
    """Hyp → ref 1:1 mapping maximizing total overlap (exact).

    Dynamic programming over subsets of reference speakers, O(hyps · 2^refs
    · refs), instead of the exhaustive (refs+1)^hyps product that never
    finished on long meetings with many hypothesis clusters. Same optimum
    (hence the same DER) as the suite's exhaustive search.
    """
    refs, hyps = overlap.shape
    full = 1 << refs
    # states[h][mask]: best total using hyps < h with refs in mask taken
    states = np.full((hyps + 1, full), -1, dtype=np.int64)
    states[0, 0] = 0
    for h in range(hyps):
        cur, nxt = states[h], states[h + 1]
        for mask in range(full):
            base = cur[mask]
            if base < 0:
                continue
            if base > nxt[mask]:
                nxt[mask] = base  # hyp h unmapped
            for r in range(refs):
                bit = 1 << r
                if not mask & bit:
                    v = base + int(overlap[r, h])
                    if v > nxt[mask | bit]:
                        nxt[mask | bit] = v
    mask = int(np.argmax(states[hyps]))
    mapping: dict[int, Optional[int]] = {}
    for h in range(hyps - 1, -1, -1):
        target = states[h + 1, mask]
        if states[h, mask] == target:
            mapping[h] = None
            continue
        for r in range(refs):
            bit = 1 << r
            if mask & bit and states[h, mask ^ bit] >= 0 and states[h, mask ^ bit] + int(overlap[r, h]) == target:
                mapping[h] = r
                mask ^= bit
                break
    return {h: mapping.get(h) for h in range(hyps)}
