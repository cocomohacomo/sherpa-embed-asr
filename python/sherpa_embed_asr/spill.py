"""Zero-loss FIFO for PCM: RAM up to a cap, then temp files on disk.

Replaces the Phase 12 "drop and substitute silence" overflow. Audio that
the engine cannot process yet is appended to raw float32 files (5-minute
parts, ~1.15 MB/min) and read back in order; a part is deleted as soon as
it has been consumed, so disk usage tracks the *unprocessed* backlog only.
Silence substitution remains only as a last resort when the disk is not
writable or ``max_spill_seconds`` is exceeded — and is then reported.
"""

from __future__ import annotations

import collections
import os
import tempfile
import threading
from pathlib import Path
from typing import Optional

import numpy as np

_PART_SAMPLES = 16000 * 300  # 5 min per spill part at 16 kHz


class SpillBuffer:
    """Thread-safe FIFO of float32 chunks (producer: push, consumer: pop)."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        max_memory_seconds: float = 60.0,
        max_spill_seconds: float = 4 * 3600.0,
        spill_dir: Optional[str | Path] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.max_memory = int(max_memory_seconds * sample_rate)
        self.max_spill = int(max_spill_seconds * sample_rate)
        self.spill_dir = Path(spill_dir) if spill_dir else None
        self._mem: collections.deque[np.ndarray] = collections.deque()
        self._mem_samples = 0
        # Disk parts: [path, write_pos, read_pos] (positions in samples).
        self._parts: collections.deque[list] = collections.deque()
        self._disk_samples = 0
        # Silence markers queued behind disk data (FIFO preserved).
        self._pending_gaps: collections.deque[np.ndarray] = collections.deque()
        self._cond = threading.Condition()
        self._closed = False
        self._tmpdir: Optional[tempfile.TemporaryDirectory] = None
        self.spilled_samples = 0  # total ever written to disk
        self.lost_samples = 0  # last-resort silence substitution
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------
    @property
    def backlog_samples(self) -> int:
        with self._cond:
            return self._mem_samples + self._disk_samples + sum(g.size for g in self._pending_gaps)

    @property
    def disk_samples(self) -> int:
        with self._cond:
            return self._disk_samples

    def push(self, chunk: np.ndarray) -> str:
        """Append; returns ``"memory"``, ``"spilled"`` or ``"lost"``."""
        chunk = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1)
        with self._cond:
            if self._closed:
                raise RuntimeError("SpillBuffer closed")
            # Keep FIFO order: once on disk, keep appending to disk.
            if not self._parts and self._mem_samples + chunk.size <= self.max_memory:
                self._mem.append(chunk)
                self._mem_samples += chunk.size
                where = "memory"
            elif self._disk_samples + chunk.size <= self.max_spill and self._write_disk(chunk):
                where = "spilled"
            else:
                # Last resort (disk full / unwritable / over max_spill):
                # an equal-length silence placeholder keeps the timeline.
                # Held in RAM as a count-only marker, never on disk.
                gap = np.zeros(chunk.size, dtype=np.float32)
                if self._parts:
                    self._pending_gaps.append(gap)
                else:
                    self._mem.append(gap)
                    self._mem_samples += gap.size
                self.lost_samples += chunk.size
                where = "lost"
            self._cond.notify()
            return where

    def pop(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Next chunk in FIFO order; ``None`` on timeout or when closed+empty."""
        with self._cond:
            if not self._wait_data(timeout):
                return None
            if self._mem:
                chunk = self._mem.popleft()
                self._mem_samples -= chunk.size
                return chunk
            if self._disk_samples:
                return self._read_disk(min(self._disk_samples, 16000))
            if self._pending_gaps:
                return self._pending_gaps.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def cleanup(self) -> None:
        with self._cond:
            for part in self._parts:
                try:
                    os.unlink(part[0])
                except OSError:
                    pass
            self._parts.clear()
            self._disk_samples = 0
            self._mem.clear()
            self._mem_samples = 0
            self._pending_gaps.clear()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    # ------------------------------------------------------------------
    def _has_data(self) -> bool:
        return bool(self._mem or self._disk_samples or self._pending_gaps)

    def _wait_data(self, timeout: Optional[float]) -> bool:
        if self._has_data():
            return True
        if self._closed:
            return False
        self._cond.wait(timeout)
        return self._has_data()

    def _dir(self) -> Path:
        if self.spill_dir is not None:
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            return self.spill_dir
        if self._tmpdir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="sherpa-embed-asr-spill-")
        return Path(self._tmpdir.name)

    def _write_disk(self, chunk: np.ndarray) -> bool:
        try:
            data = chunk
            while data.size:
                if not self._parts or self._parts[-1][1] >= _PART_SAMPLES:
                    fd, name = tempfile.mkstemp(suffix=".f32", dir=self._dir())
                    os.close(fd)
                    self._parts.append([name, 0, 0])
                part = self._parts[-1]
                room = _PART_SAMPLES - part[1]
                piece, data = data[:room], data[room:]
                with open(part[0], "ab") as fh:
                    fh.write(piece.tobytes())
                part[1] += piece.size
                self._disk_samples += piece.size
                self.spilled_samples += piece.size
            return True
        except OSError as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False

    def _read_disk(self, n: int) -> Optional[np.ndarray]:
        while self._parts:
            part = self._parts[0]
            avail = part[1] - part[2]
            if avail <= 0:
                self._drop_part()
                continue
            take = min(n, avail)
            with open(part[0], "rb") as fh:
                fh.seek(part[2] * 4)
                chunk = np.frombuffer(fh.read(take * 4), dtype=np.float32).copy()
            part[2] += chunk.size
            self._disk_samples -= chunk.size
            if part[2] >= part[1]:
                # Fully consumed (push/pop share the lock, so even the
                # tail part is safe to delete; the writer opens a new one).
                self._drop_part()
            return chunk
        return None

    def _drop_part(self) -> None:
        part = self._parts.popleft()
        try:
            os.unlink(part[0])
        except OSError:
            pass

