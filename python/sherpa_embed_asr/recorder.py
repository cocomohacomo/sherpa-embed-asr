"""Crash-safe WAV recorder (suite ``AudioRecorder`` parity).

16-bit PCM mono 16 kHz. The RIFF sizes are rewritten and the file is
flushed every ``flush_seconds`` (default 2 s), so after a crash the WAV
plays up to the last flush. Refuses to overwrite an existing file (the
recording is the master copy).
"""

from __future__ import annotations

import errno
import os
import struct
import threading
import time
from pathlib import Path

import numpy as np


class AudioRecorder:
    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate: int = 16000,
        flush_seconds: float = 2.0,
    ) -> None:
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(f"{self.path}: refusing to overwrite a recording")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = int(sample_rate)
        self.flush_seconds = float(flush_seconds)
        self._fh = open(self.path, "xb")  # exclusive: never another writer's file
        self._frames = 0
        self._lock = threading.Lock()
        self._last_flush = time.monotonic()
        try:
            self._write_header()
        except BaseException:
            self._fh.close()
            try:
                self.path.unlink()  # our own empty file; nothing recorded yet
            except OSError:
                pass
            raise

    @property
    def seconds(self) -> float:
        return self._frames / float(self.sample_rate)

    def _write_header(self) -> None:
        data = self._frames * 2
        hdr = b"RIFF" + struct.pack("<I", 36 + data) + b"WAVE"
        hdr += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, self.sample_rate, self.sample_rate * 2, 2, 16)
        hdr += b"data" + struct.pack("<I", data)
        pos = self._fh.tell()
        self._fh.seek(0)
        self._write_all(hdr)
        self._fh.seek(max(pos, 44))

    def _write_all(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            n = self._fh.write(view)
            if not n:
                raise OSError("recording: short write")
            view = view[n:]

    def write(self, pcm) -> None:  # noqa: ANN001
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        data = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        with self._lock:
            if self._fh.closed:
                return
            start = self._fh.tell()
            try:
                self._write_all(data)
            except BaseException:
                # the header never counts a partly written chunk
                try:
                    self._fh.seek(start)
                    self._fh.truncate()
                except OSError:
                    pass
                raise
            self._frames += audio.size
            if time.monotonic() - self._last_flush >= self.flush_seconds:
                self._flush_locked()

    def _flush_locked(self) -> None:
        self._write_header()
        self._fh.flush()
        try:
            os.fsync(self._fh.fileno())
        except OSError as exc:
            # a file system without fsync is not an error; a failed sync is:
            # the caller (session: record_failed) learns the data is at risk
            if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
                raise
        self._last_flush = time.monotonic()

    def flush(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._flush_locked()

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                try:
                    self._flush_locked()
                finally:
                    self._fh.close()  # the handle is released even if the flush failed

    def __enter__(self) -> "AudioRecorder":
        return self

    def __exit__(self, *exc) -> None:  # noqa: ANN002
        self.close()
