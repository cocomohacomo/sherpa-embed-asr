"""Where the library keeps the user's data (docs/STORAGE.md).

The same rule as the C++ library (``asr_user_dir``):

- option ``user_dir`` (native option string ``user_dir=...``), else
- ``SHERPA_EMBED_ASR_USER_DIR``, else
- Windows ``%LOCALAPPDATA%\\sherpa-embed-asr``, macOS
  ``~/Library/Application Support/sherpa-embed-asr``, others
  ``$XDG_DATA_HOME/sherpa-embed-asr`` (``~/.local/share/sherpa-embed-asr``).

A relative path given for user data (voiceprint store, settings pack, saved
session) is under this folder. POSIX: folders 0700, files 0600.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

APP_DIR_NAME = "sherpa-embed-asr"
ENV_USER_DIR = "SHERPA_EMBED_ASR_USER_DIR"


def platform_base_dir() -> Path:
    """The platform's per-user data folder (without the app folder)."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base)
        return Path.home() / "AppData" / "Local"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(xdg) if xdg else Path.home() / ".local" / "share"


def user_dir(configured: str | os.PathLike | None = None, create: bool = False) -> Path:
    """The user data folder (``configured`` > env > platform); made owner-only when ``create``."""
    text = os.fspath(configured).strip() if configured else ""
    if not text:
        text = os.environ.get(ENV_USER_DIR, "").strip()
    path = Path(text).expanduser() if text else platform_base_dir() / APP_DIR_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
        make_private(path, 0o700)
    return path


def user_path(path: str | os.PathLike, configured: str | os.PathLike | None = None) -> Path:
    """``path`` under the user data folder when relative."""
    p = Path(os.fspath(path)).expanduser()
    return p if p.is_absolute() else user_dir(configured) / p


def make_private(path: Path, mode: int) -> None:
    if os.name == "nt":
        return  # %LOCALAPPDATA% is the user's own by default
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def write_private(path: Path, data: bytes) -> None:
    """Write to a temporary file, then replace (a crash never leaves half a file); owner-only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        make_private(Path(tmp), 0o600)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
