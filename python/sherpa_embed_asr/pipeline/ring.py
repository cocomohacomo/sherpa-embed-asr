"""Bounded absolute-index PCM ring used by the streaming engine."""

from __future__ import annotations

import numpy as np


class PcmRing:
    """Bounded absolute-index float32 PCM ring (amortised O(1) append).

    Replaces the former ``list[float]`` ring whose ``ring[drop:]`` trim
    copied ~20 s of Python floats on every pushed chunk.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self._buf = np.zeros(2 * self.capacity, dtype=np.float32)
        self._len = 0
        self.start = 0  # absolute sample index of _buf[0]

    @property
    def end(self) -> int:
        return self.start + self._len

    def __len__(self) -> int:
        return self._len

    def clear(self) -> None:
        self._len = 0
        self.start = 0

    def append(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = int(chunk.size)
        if n >= self.capacity:
            self.start += self._len + n - self.capacity
            self._buf[: self.capacity] = chunk[-self.capacity :]
            self._len = self.capacity
            return
        if self._len + n > self._buf.size:
            keep = self.capacity - n
            drop = self._len - keep
            self._buf[:keep] = self._buf[drop : self._len]
            self.start += drop
            self._len = keep
        self._buf[self._len : self._len + n] = chunk
        self._len += n

    def slice(self, abs_start: int, abs_end: int) -> np.ndarray:
        """Copy of an absolute range, clipped to what is still retained."""
        lo = max(int(abs_start), self.start) - self.start
        hi = min(int(abs_end), self.end) - self.start
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        return self._buf[lo:hi].copy()
