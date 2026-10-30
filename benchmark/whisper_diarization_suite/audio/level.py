"""マイクの入力レベル（声が届いているかを画面で見るため）。"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

# これより小さい値は無音として扱う（log10(0) を避ける下限）。
SILENCE_DBFS = -100.0


@dataclass(frozen=True)
class InputLevel:
    """直近の入力レベル。

    - ``peak_dbfs`` / ``rms_dbfs``: 直近 ``window_seconds`` のピークと実効値
      （dBFS、0 が最大）。
    - ``age_seconds``: 最後に音声を受け取ってからの秒数。大きければ音声が
      届いていない。一度も受け取っていなければ ``math.inf``。
    """

    peak_dbfs: float
    rms_dbfs: float
    age_seconds: float

    def to_dict(self) -> dict[str, float | None]:
        return {
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "age_seconds": (
                None if math.isinf(self.age_seconds) else self.age_seconds
            ),
        }


# 旧 shim 名・テスト互換。
LevelReading = InputLevel


def to_dbfs(value: float) -> float:
    """振幅（0〜1）を dBFS にする。"""
    if value <= 0.0 or not math.isfinite(value):
        return SILENCE_DBFS
    return max(SILENCE_DBFS, 20.0 * math.log10(value))


class LevelMeter:
    """取り込みのスレッドで ``update()``、表示側で ``level()`` を呼ぶ。

    直近 ``window_seconds`` 分のフレームの二乗和とピークだけを持つ。
    Web UI / GUI / console は ``rms_dbfs``・``peak_dbfs``・``age_seconds``
    を期待する（旧 shim の ``dbfs``/``peak`` ではメーターが NaN/NULL になる）。
    """

    def __init__(
        self, sample_rate: int, window_seconds: float = 0.1
    ) -> None:
        if sample_rate <= 0 or window_seconds <= 0:
            raise ValueError("sample_rate と window_seconds は正の数です。")
        self.sample_rate = int(sample_rate)
        self._window = max(1, int(sample_rate * window_seconds))
        self._lock = threading.Lock()
        # (サンプル数, 二乗和, ピーク)
        self._frames: deque[tuple[int, float, float]] = deque()
        self._samples = 0
        self._last: float | None = None

    def update(self, frame) -> None:
        audio = np.asarray(frame, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return
        finite = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        entry = (
            int(finite.size),
            float(np.dot(finite, finite)),
            float(np.abs(finite).max()),
        )
        with self._lock:
            self._frames.append(entry)
            self._samples += entry[0]
            # 窓に収まる分だけ残す（最新の 1 フレームは必ず残す）。
            while (
                len(self._frames) > 1
                and self._samples - self._frames[0][0] >= self._window
            ):
                self._samples -= self._frames.popleft()[0]
            self._last = time.monotonic()

    def level(self) -> InputLevel:
        with self._lock:
            frames = list(self._frames)
            last = self._last
        if not frames or last is None:
            return InputLevel(SILENCE_DBFS, SILENCE_DBFS, math.inf)
        count = sum(item[0] for item in frames)
        energy = sum(item[1] for item in frames)
        peak = max(item[2] for item in frames)
        return InputLevel(
            peak_dbfs=to_dbfs(peak),
            rms_dbfs=to_dbfs(math.sqrt(energy / count)),
            age_seconds=time.monotonic() - last,
        )
