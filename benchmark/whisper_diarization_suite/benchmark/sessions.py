"""Saved transcripts: each finished file / realtime run with its audio, kept
in the user folder so the next start can open it again — the edited text,
the speakers as corrected, and ▶ playback of every line.

    <user folder>/sessions/<id>/session.json   lines (segments) + metadata
    <user folder>/sessions/<id>/audio.wav      16 kHz WAV (the run's playback audio)

The files are readable by the user only (userdata.write_private); the screen
deletes a session (both files) on request. ``--no-user-settings`` keeps
nothing.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

from .userdata import _private, write_private

SESSION_FILE = "session.json"
AUDIO_FILE = "audio.wav"
_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
FORMAT = 1


def _audio_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate() or 16000)
    except (OSError, wave.Error, EOFError):
        return 0.0


class SessionStore:
    """The saved transcripts under one folder (thread-safe)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    def _dir(self, sid: str) -> Path:
        if not _ID.match(str(sid or "")):
            raise ValueError("文字起こしの番号が正しくありません。")
        return self.root / sid

    def create(self, kind: str, name: str, segments: list[dict], audio: Path | None,
               extra: dict[str, Any] | None = None) -> str:
        """Save a finished run; returns its id. ``audio`` is copied (the run's
        temporary playback file goes away with the app)."""
        sid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        d = self.root / sid
        with self._lock:
            d.mkdir(parents=True, exist_ok=False)
            _private(d, 0o700)
            has_audio = False
            if audio is not None and Path(audio).is_file():
                dest = d / AUDIO_FILE
                tmp = d / (AUDIO_FILE + ".tmp")
                shutil.copyfile(audio, tmp)
                _private(tmp, 0o600)
                tmp.replace(dest)
                has_audio = True
            now = time.time()
            data = {
                "format": FORMAT,
                "id": sid,
                "kind": kind,
                "name": name,
                "created": now,
                "updated": now,
                "edited": False,
                "audio": AUDIO_FILE if has_audio else None,
                "audio_seconds": round(_audio_seconds(d / AUDIO_FILE), 2) if has_audio else 0.0,
                "segments": list(segments),
            }
            data.update(extra or {})
            self._write(d, data)
        return sid

    def _write(self, d: Path, data: dict[str, Any]) -> None:
        write_private(d / SESSION_FILE, json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8"))

    def update(self, sid: str, segments: list[dict], *, edited: bool = True, **fields: Any) -> None:
        """Replace the lines of a saved run (the user's edits)."""
        d = self._dir(sid)
        with self._lock:
            data = self._read(d)
            data["segments"] = list(segments)
            data["updated"] = time.time()
            data["edited"] = bool(data.get("edited")) or edited
            data.update(fields)
            self._write(d, data)

    def _read(self, d: Path) -> dict[str, Any]:
        try:
            data = json.loads((d / SESSION_FILE).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FileNotFoundError(f"保存した文字起こしを読めません（{d.name}）: {exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
            raise FileNotFoundError(f"保存した文字起こしの形式が正しくありません（{d.name}）")
        return data

    def load(self, sid: str) -> dict[str, Any]:
        d = self._dir(sid)
        with self._lock:
            data = self._read(d)
        audio = d / AUDIO_FILE
        data["audio_path"] = str(audio) if data.get("audio") and audio.is_file() else None
        return data

    def audio_path(self, sid: str) -> Path | None:
        p = self._dir(sid) / AUDIO_FILE
        return p if p.is_file() else None

    def list(self) -> list[dict[str, Any]]:
        """Newest first: id, kind, name, dates, length, lines, edited, audio."""
        out = []
        if not self.root.is_dir():
            return out
        for d in self.root.iterdir():
            if not d.is_dir() or not _ID.match(d.name):
                continue
            try:
                with self._lock:
                    data = self._read(d)
            except FileNotFoundError:
                continue
            segs = data.get("segments") or []
            first = next((str(s.get("text") or "") for s in segs if s.get("text")), "")
            out.append({
                "id": d.name,
                "kind": data.get("kind") or "file",
                "name": data.get("name") or d.name,
                "created": data.get("created"),
                "updated": data.get("updated"),
                "edited": bool(data.get("edited")),
                "lines": len(segs),
                "audio": bool(data.get("audio")) and (d / AUDIO_FILE).is_file(),
                "audio_seconds": data.get("audio_seconds") or 0.0,
                "preview": first[:60],
            })
        out.sort(key=lambda r: r.get("created") or 0, reverse=True)
        return out

    def delete(self, sid: str) -> None:
        d = self._dir(sid)
        with self._lock:
            if d.is_dir():
                shutil.rmtree(d)
