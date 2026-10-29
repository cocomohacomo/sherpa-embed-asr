"""Simple input level meter (dBFS)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class LevelReading:
    dbfs: float
    peak: float
    clipping: bool
    quiet: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dbfs": self.dbfs,
            "peak": self.peak,
            "clipping": self.clipping,
            "quiet": self.quiet,
        }


class LevelMeter:
    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._peak = 0.0
        self._rms = 0.0

    def update(self, frame) -> None:
        data = np.asarray(frame, dtype=np.float32).reshape(-1)
        if data.size == 0:
            return
        self._peak = float(np.max(np.abs(data)))
        self._rms = float(np.sqrt(np.mean(data * data)))

    def level(self) -> LevelReading:
        peak = self._peak
        rms = max(self._rms, 1e-12)
        dbfs = 20.0 * math.log10(rms)
        return LevelReading(
            dbfs=dbfs,
            peak=peak,
            clipping=peak >= 0.99,
            quiet=dbfs <= -60.0,
        )
