"""RTF / RSS measurement helpers for the JA Zipformer hot path."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional


def rss_bytes() -> int:
    """Best-effort resident set size in bytes (Linux / Windows / macOS)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    # kB
                    return int(parts[1]) * 1024
    except OSError:
        pass
    # Windows: WorkingSetSize via GetProcessMemoryInfo
    if sys.platform.startswith("win"):
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle,
                ctypes.byref(counters),
                counters.cb,
            )
            if ok:
                return int(counters.WorkingSetSize)
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux: kB; macOS: bytes
        if os.uname().sysname == "Darwin":
            return int(usage)
        return int(usage) * 1024
    except Exception:
        return 0


@dataclass
class RtfSample:
    """One decoded segment timing sample."""

    audio_sec: float
    wall_sec: float
    text: str = ""
    is_final: bool = True

    @property
    def rtf(self) -> float:
        if self.audio_sec <= 0:
            return 0.0
        return self.wall_sec / self.audio_sec


@dataclass
class RtfAccumulator:
    """Aggregate RTF = sum(wall) / sum(audio); gate target ≤ 1.2.

    ``diarization_wall_sec`` is tracked separately so combined RTF
    (ASR decode + embedding/cluster) can be reported without mixing
    init/load time into the hot-path gate.
    """

    warn_threshold: float = 1.2
    samples: list[RtfSample] = field(default_factory=list)
    provider_used: str = ""
    fell_back_to_cpu: bool = False
    diarization_wall_sec: float = 0.0
    # Pause-aware / rule punctuation wall (shown as UI "整形（句読点など）").
    punctuation_wall_sec: float = 0.0
    # Interim (partial) decodes: not in the RTF gate, but real CPU time.
    partial_wall_sec: float = 0.0
    partial_calls: int = 0

    def add(
        self,
        audio_sec: float,
        wall_sec: float,
        text: str = "",
        is_final: bool = True,
    ) -> RtfSample:
        sample = RtfSample(
            audio_sec=audio_sec,
            wall_sec=wall_sec,
            text=text,
            is_final=is_final,
        )
        if is_final:
            self.samples.append(sample)
        else:
            self.partial_wall_sec += float(wall_sec)
            self.partial_calls += 1
        return sample

    def add_diarization_wall(self, wall_sec: float) -> None:
        """Accumulate embedding + clustering wall time (finals only)."""
        if wall_sec > 0:
            self.diarization_wall_sec += float(wall_sec)

    def add_punctuation_wall(self, wall_sec: float) -> None:
        """Accumulate text post-process (句読点) wall time."""
        if wall_sec > 0:
            self.punctuation_wall_sec += float(wall_sec)

    def clear_run(self) -> None:
        """Drop per-run samples / side walls; keep provider flags."""
        self.samples.clear()
        self.diarization_wall_sec = 0.0
        self.punctuation_wall_sec = 0.0
        self.partial_wall_sec = 0.0
        self.partial_calls = 0

    @property
    def audio_sec_total(self) -> float:
        return sum(s.audio_sec for s in self.samples)

    @property
    def wall_sec_total(self) -> float:
        return sum(s.wall_sec for s in self.samples)

    @property
    def rtf(self) -> float:
        audio = self.audio_sec_total
        if audio <= 0:
            return 0.0
        return self.wall_sec_total / audio

    @property
    def rtf_combined(self) -> float:
        """ASR decode wall + diarization wall over speech audio seconds."""
        audio = self.audio_sec_total
        if audio <= 0:
            return 0.0
        return (self.wall_sec_total + self.diarization_wall_sec) / audio

    @property
    def passes_gate(self) -> bool:
        return self.rtf <= self.warn_threshold

    def summary(self) -> dict:
        return {
            "segment_count": len(self.samples),
            "audio_sec": self.audio_sec_total,
            "wall_sec": self.wall_sec_total,
            "diarization_wall_sec": self.diarization_wall_sec,
            "punctuation_wall_sec": self.punctuation_wall_sec,
            "rtf": self.rtf,
            "rtf_combined": self.rtf_combined,
            "rtf_warn_threshold": self.warn_threshold,
            "passes_rtf_gate": self.passes_gate,
            "passes_combined_rtf_lt_1": self.rtf_combined < 1.0,
            "provider_used": self.provider_used,
            "fell_back_to_cpu": self.fell_back_to_cpu,
            "rss_bytes": rss_bytes(),
        }


class WallTimer:
    """Context manager for wall-clock seconds."""

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._t0: Optional[float] = None

    def __enter__(self) -> "WallTimer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        assert self._t0 is not None
        self.elapsed = time.perf_counter() - self._t0
