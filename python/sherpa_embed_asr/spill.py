"""Zero-loss FIFO for PCM: RAM up to a cap, then temp files on disk.

Replaces the Phase 12 "drop and substitute silence" overflow. Audio that
the engine cannot process yet is appended to raw float32 files (5-minute
parts, ~3.84 MB/min of float32 16 kHz mono, ~922 MB for 4 h) and read back in order; a part is deleted as soon as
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
        # One FIFO of segments in push order: ["m", array] (RAM),
        # ["d", n] (n samples in the disk parts) and ["g", n] (n samples of
        # silence for audio that could not be kept: a count, no array).
        self._order: collections.deque[list] = collections.deque()
        self._gap_samples = 0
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
            return self._mem_samples + self._disk_samples + self._gap_samples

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
                self._append("m", chunk)
                where = "memory"
            elif self._disk_samples + chunk.size <= self.max_spill and self._write_disk(chunk):
                self._append("d", chunk.size)
                where = "spilled"
            else:
                # Last resort (disk full / unwritable / over max_spill): an
                # equal-length silence keeps the timeline. Only its length is
                # held; pop() hands it out as zeros, at most 1 s at a time.
                self._gap_samples += chunk.size
                self._append("g", chunk.size)
                self.lost_samples += chunk.size
                where = "lost"
            self._cond.notify()
            return where

    def pop(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """Next chunk in FIFO order; ``None`` on timeout or when closed+empty."""
        with self._cond:
            if not self._wait_data(timeout):
                return None
            seg = self._order[0]
            if seg[0] == "m":
                self._order.popleft()
                chunk = self._mem.popleft()
                self._mem_samples -= chunk.size
                return chunk
            take = min(seg[1], 16000)
            if seg[0] == "d":
                chunk = self._read_disk(take)
            else:
                chunk = np.zeros(take, dtype=np.float32)
                self._gap_samples -= take
            seg[1] -= take
            if seg[1] == 0:
                self._order.popleft()
            return chunk
            return None

    def held_chunks(self, block: int = 16000):  # noqa: ANN201
        """What is still held, in FIFO order, without consuming it (a closed
        buffer only): a copy can be written out and checked before
        ``cleanup()`` drops the original. Disk parts are read block by block."""
        with self._cond:
            if not self._closed:
                raise RuntimeError("held_chunks() needs a closed buffer")
            order = [list(seg) for seg in self._order]
            parts = [list(p) for p in self._parts]
        pi = 0
        for seg in order:
            if seg[0] == "m":
                yield seg[1]
                continue
            left = seg[1]
            while left > 0:
                take = min(left, block)
                left -= take
                if seg[0] == "g":
                    yield np.zeros(take, dtype=np.float32)
                    continue
                out = np.zeros(take, dtype=np.float32)
                got = 0
                while got < take and pi < len(parts):
                    part = parts[pi]
                    avail = part[1] - part[2]
                    if avail <= 0:
                        pi += 1
                        continue
                    k = min(take - got, avail)
                    with open(part[0], "rb") as fh:  # an error is the caller's: nothing is consumed
                        fh.seek(part[2] * 4)
                        raw = fh.read(k * 4)
                    if len(raw) != k * 4:  # truncated spill: never pass zeros off as audio
                        raise OSError(f"spill part {part[0]} is short: {len(raw)} of {k * 4} bytes")
                    out[got: got + k] = np.frombuffer(raw, dtype=np.float32)
                    part[2] += k
                    got += k
                if got < take:
                    raise OSError(f"spill parts hold {got} of {take} samples")
                yield out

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
            self._order.clear()
            self._gap_samples = 0
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    # ------------------------------------------------------------------
    def _has_data(self) -> bool:
        return bool(self._order)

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

    def _append(self, kind: str, item) -> None:  # noqa: ANN001
        if kind != "m" and self._order and self._order[-1][0] == kind:
            self._order[-1][1] += item
        else:
            self._order.append([kind, item])

    def _write_disk(self, chunk: np.ndarray) -> bool:
        """All of ``chunk`` or nothing: on a failure the parts and counters
        are as before (bytes past a part's write position are never read
        and the next write overwrites them)."""
        n_parts = len(self._parts)
        last_pos = self._parts[-1][1] if self._parts else 0
        written = 0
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
                with open(part[0], "r+b") as fh:
                    fh.seek(part[1] * 4)
                    raw = piece.tobytes()
                    if fh.write(raw) != len(raw):  # a short write is a failure
                        raise OSError(f"short write to {part[0]}")
                part[1] += piece.size
                written += piece.size
        except OSError as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            while len(self._parts) > n_parts:
                part = self._parts.pop()
                try:
                    os.unlink(part[0])
                except OSError:
                    pass
            if self._parts and n_parts:
                self._parts[-1][1] = last_pos
            return False
        self._disk_samples += written
        self.spilled_samples += written
        return True

    def _read_disk(self, n: int) -> np.ndarray:
        """Exactly ``n`` samples. A part that cannot be read in full (deleted
        or cut short from outside) gives zeros for what is missing, counted
        in ``lost_samples``, so the timeline and the counters stay true."""
        out = np.zeros(n, dtype=np.float32)
        got = 0
        while got < n and self._parts:
            part = self._parts[0]
            avail = part[1] - part[2]
            if avail <= 0:
                self._drop_part()
                continue
            take = min(n - got, avail)
            try:
                with open(part[0], "rb") as fh:
                    fh.seek(part[2] * 4)
                    raw = fh.read(take * 4)
            except OSError as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raw = b""
            have = len(raw) // 4
            out[got: got + have] = np.frombuffer(raw[: have * 4], dtype=np.float32)
            if have < take:
                self.lost_samples += take - have
                self.last_error = self.last_error or f"spill part cut short: {part[0]}"
            part[2] += take
            got += take
            if part[2] >= part[1]:
                # Fully consumed (push/pop share the lock, so even the
                # tail part is safe to delete; the writer opens a new one).
                self._drop_part()
        self._disk_samples -= got
        return out[:got]

    def _drop_part(self) -> None:
        part = self._parts.popleft()
        try:
            os.unlink(part[0])
        except OSError:
            pass

