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

from typing import Optional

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


# ---- sealed files (the library's encryption, docs/STORAGE.md) ------------

SEALED_MAGIC = b"SEASEC01"
_LIB = None


def _sealer():
    """The native library (signatures wired by native_abi), or None: not built / too old / no crypto."""
    global _LIB
    if _LIB is not None:
        return _LIB or None
    lib = None
    try:
        from .native_abi import find_library, load_library

        path = find_library()
        lib = load_library(path) if path else None
    except Exception:  # noqa: BLE001 - no native library: plain files
        lib = None
    _LIB = lib if lib is not None and hasattr(lib, "asr_file_seal") and lib.asr_seal_available() else False
    return _LIB or None


def seal_available() -> bool:
    return _sealer() is not None


def _b(text) -> bytes | None:
    return None if text is None else os.fspath(text).encode("utf-8")


def write_sealed(path: Path, data: bytes, key_dir: str | os.PathLike | None = None,
                 passphrase: str | None = None, *, allow_plain: Optional[bool] = None) -> bool:
    """Write ``data`` sealed (device key of ``key_dir``'s user folder, or the passphrase).
    Without the native library / crypto the file is written plain (owner-only) and
    False is returned, unless ``allow_plain`` is False, which raises instead. With a
    passphrase the default is to raise: encryption was asked for explicitly."""
    lib = _sealer()
    if lib is None:
        if allow_plain is None:
            allow_plain = passphrase is None
        if not allow_plain:
            raise RuntimeError(f"cannot seal {path}: the native library with crypto is not available")
        write_private(Path(path), data)
        return False
    import ctypes

    err = ctypes.create_string_buffer(512)
    buf = ctypes.create_string_buffer(bytes(data), len(data)) if data else None
    rc = lib.asr_file_seal(_b(key_dir) or b"", _b(Path(path)), buf, len(data), _b(passphrase), err, len(err))
    if rc != 0:
        raise _sealed_error(lib, rc, err.value, f"cannot write {path}")
    return True


def _sealed_error(lib, rc: int, text: bytes, fallback: str):
    from .errors import SealedFileError

    name = lib.asr_error_name(rc).decode("ascii") if hasattr(lib, "asr_error_name") else "ASR_ERR_FAILED"
    return SealedFileError(text.decode("utf-8", "replace") or fallback, rc, name)


def is_sealed(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(8) == SEALED_MAGIC
    except OSError:
        return False


def read_maybe_sealed(path: Path, key_dir: str | os.PathLike | None = None,
                      passphrase: str | None = None) -> bytes:
    """The file's bytes: opened when sealed, as it is when plain (older files)."""
    path = Path(path)
    if not is_sealed(path):
        return path.read_bytes()
    lib = _sealer()
    if lib is None:
        raise OSError(f"{path} is encrypted and this build cannot open it")
    import ctypes

    out, n = ctypes.c_void_p(), ctypes.c_int64()
    err = ctypes.create_string_buffer(512)
    rc = lib.asr_file_unseal(_b(key_dir) or b"", _b(path), _b(passphrase), ctypes.byref(out), ctypes.byref(n),
                             err, len(err))
    if rc != 0:
        raise _sealed_error(lib, rc, err.value, f"cannot open {path}")
    try:
        return ctypes.string_at(out, n.value)
    finally:
        lib.asr_buffer_free(out)
