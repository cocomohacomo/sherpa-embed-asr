"""Line-per-final JSONL journal + crash recovery (suite parity).

Every ``final`` event is appended as one JSON line and fsync'ed, so a
crash or power cut loses at most the utterance being decoded. After a
crash, :func:`recover_segments` keeps the journaled finals and transcribes
only the part of the recording after the last journaled speech end.
Speaker ids of the recovered tail start a new session (as in the suite).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np

_FIELDS = (
    "t0",
    "t1",
    "speech_t0",
    "speech_t1",
    "text",
    "raw_text",
    "spk_id",
    "overlapped",
    "overlap_ranges",
    "overlap_speakers",
    "backchannel",
)


class Journal:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self.failed: Optional[str] = None

    def write_final(self, event: dict) -> None:
        if self.failed is not None:
            return
        row = {k: event.get(k) for k in _FIELDS if k in event}
        try:
            with self._lock:
                self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._fh.flush()
                os.fsync(self._fh.fileno())
        except (OSError, ValueError) as exc:
            # Suite ``journal_failed``: stop journaling, keep transcribing.
            self.failed = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.close()


def read_journal(path: str | Path) -> list[dict]:
    """Parse a journal; a torn last line (crash mid-write) is ignored. A bad
    line elsewhere also ends the read: recover_segments() then transcribes
    again from the last good final, so nothing after it is lost."""
    out: list[dict] = []
    # bytes, cut at "\n" only: a write torn inside a character is not UTF-8,
    # and str.splitlines() would also cut at a U+2028 inside a text
    for raw in Path(path).read_bytes().split(b"\n"):
        raw = raw.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
        except ValueError:  # UnicodeDecodeError included
            break
        if not isinstance(row, dict):  # a torn line can still be JSON (a number)
            break
        out.append(row)
    return out


def recover_segments(
    journal_path: str | Path,
    wav_path: str | Path,
    make_engine: Callable[[], object],
    *,
    chunk: int = 1600,
) -> list[dict]:
    """Journaled finals + fresh transcription of the unjournaled tail."""
    from .audio_io import read_wav

    if int(chunk) <= 0:
        raise ValueError(f"chunk must be positive, got {chunk!r}")
    chunk = int(chunk)
    rows = read_journal(journal_path)
    resume = max((float(r.get("speech_t1") or r.get("t1") or 0.0) for r in rows), default=0.0)
    pcm, sr = read_wav(wav_path)
    if sr != 16000:
        raise ValueError(f"{wav_path}: {sr} Hz; the session recording is 16 kHz")
    start = int(resume * sr)
    tail: list[dict] = []
    if start < pcm.size:
        engine = make_engine()
        try:
            engine.on_event = lambda ev: tail.append(ev) if ev.get("type") == "final" else None  # type: ignore[attr-defined]
            audio = pcm[start:].astype(np.float32)
            for i in range(0, audio.size, chunk):
                engine.push_pcm(audio[i : i + chunk])  # type: ignore[attr-defined]
            engine.flush()  # type: ignore[attr-defined]
        finally:
            close = getattr(engine, "close", None)
            if callable(close):
                close()
        for ev in tail:
            for key in ("t0", "t1", "speech_t0", "speech_t1"):
                if key in ev and ev[key] is not None:
                    ev[key] = float(ev[key]) + resume
            ev["recovered"] = True
    return rows + [{k: ev.get(k) for k in (*_FIELDS, "recovered") if k in ev} for ev in tail]
