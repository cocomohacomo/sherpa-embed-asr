"""segmentation の powerset 出力を話者区間へ戻す。"""

from __future__ import annotations

import numpy as np

_MAX_LOCAL_SPEAKERS = 3
# pyannote の powerset（話者3、同時2人まで）の並び。
_CLASS_TO_SPEAKERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
    ],
    dtype=np.int8,
)


def speaker_spans(
    logits: np.ndarray,
    duration: float,
    *,
    origin: float = 0.0,
    min_duration: float = 0.2,
) -> dict[int, list[tuple[float, float]]]:
    """フレーム logits から、ローカル話者番号ごとの区間を返す。"""
    if duration <= 0:
        raise ValueError("duration は正の数です。")
    scores = np.asarray(logits)
    if scores.ndim != 2 or scores.shape[1] != _CLASS_TO_SPEAKERS.shape[0]:
        raise ValueError("logits は (frames, 7) である必要があります。")
    if scores.shape[0] == 0:
        return {}
    classes = np.argmax(scores, axis=1)
    masks = _CLASS_TO_SPEAKERS[classes]
    hop = duration / float(scores.shape[0])
    spans: dict[int, list[tuple[float, float]]] = {}
    for speaker in range(_MAX_LOCAL_SPEAKERS):
        regions = _mask_to_spans(masks[:, speaker] > 0, hop, origin)
        kept = [
            (start, end)
            for start, end in _bridge(regions, min_duration)
            if end - start >= min_duration
        ]
        if kept:
            spans[speaker] = kept
    return spans


def speaker_masks(logits: np.ndarray) -> np.ndarray:
    """(frames, 3) の、ローカル話者ごとに話しているフレーム（真偽）。"""
    scores = np.asarray(logits)
    if scores.ndim != 2 or scores.shape[1] != _CLASS_TO_SPEAKERS.shape[0]:
        raise ValueError("logits は (frames, 7) である必要があります。")
    return _CLASS_TO_SPEAKERS[np.argmax(scores, axis=1)] > 0


def exclusive_speaker_spans(
    logits: np.ndarray,
    duration: float,
    *,
    origin: float = 0.0,
    min_duration: float = 0.2,
) -> dict[int, list[tuple[float, float]]]:
    """ローカル話者ごとに、その話者だけが話している区間を返す。

    話者の埋め込みは、他の話者と重なったフレームを含めると混ざる。
    """
    if duration <= 0:
        raise ValueError("duration は正の数です。")
    scores = np.asarray(logits)
    if scores.ndim != 2 or scores.shape[1] != _CLASS_TO_SPEAKERS.shape[0]:
        raise ValueError("logits は (frames, 7) である必要があります。")
    if scores.shape[0] == 0:
        return {}
    masks = _CLASS_TO_SPEAKERS[np.argmax(scores, axis=1)]
    alone = masks.sum(axis=1) == 1
    hop = duration / float(scores.shape[0])
    spans: dict[int, list[tuple[float, float]]] = {}
    for speaker in range(_MAX_LOCAL_SPEAKERS):
        regions = _mask_to_spans((masks[:, speaker] > 0) & alone, hop, origin)
        kept = [
            (start, end) for start, end in regions if end - start >= min_duration
        ]
        if kept:
            spans[speaker] = kept
    return spans


def overlap_regions(
    logits: np.ndarray,
    duration: float,
    *,
    origin: float = 0.0,
    min_duration: float = 0.3,
) -> list[tuple[float, float]]:
    """2 人以上が同時に活動している区間を返す。"""
    if duration <= 0:
        raise ValueError("duration は正の数です。")
    scores = np.asarray(logits)
    if scores.ndim != 2 or scores.shape[1] != _CLASS_TO_SPEAKERS.shape[0]:
        raise ValueError("logits は (frames, 7) である必要があります。")
    if scores.shape[0] == 0:
        return []
    classes = np.argmax(scores, axis=1)
    active = _CLASS_TO_SPEAKERS[classes].sum(axis=1) >= 2
    hop = duration / float(scores.shape[0])
    spans = _mask_to_spans(active, hop, origin)
    return [
        (start, end)
        for start, end in spans
        if end - start >= min_duration
    ]


def merge_regions(
    regions: list[tuple[float, float]],
    gap: float = 1e-3,
) -> list[tuple[float, float]]:
    """隣接する重なり区間を一つにまとめる。"""
    return _bridge(list(regions), gap)


def _mask_to_spans(
    active: np.ndarray,
    hop: float,
    origin: float,
) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    start: int | None = None
    for index, flag in enumerate(active.tolist()):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            spans.append((origin + start * hop, origin + index * hop))
            start = None
    if start is not None:
        spans.append(
            (origin + start * hop, origin + len(active) * hop)
        )
    return spans


def _bridge(
    spans: list[tuple[float, float]],
    gap: float,
) -> list[tuple[float, float]]:
    if not spans:
        return []
    merged = [spans[0]]
    for start, end in spans[1:]:
        previous_start, previous_end = merged[-1]
        if start - previous_end <= gap:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged
