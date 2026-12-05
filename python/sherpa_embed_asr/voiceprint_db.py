"""The voiceprint store from Python, without an engine (docs/VOICEPRINT_DB.md).

``VoiceprintDb`` wraps ``asr_voiceprint_db_*`` of the native library. The
library keeps the voiceprints (encrypted, in the user folder by default); the
app only says who to enroll, rename, switch off or delete — one person at a
time, each change written at once::

    with VoiceprintDb() as db:                  # <user folder>/voiceprints.oed
        db.enroll_file("yamada", "yamada.wav", "山田")
        for p in db.list():                     # [{"id","name","samples","seconds","status"}]
            print(p["id"], p["name"], p["seconds"])
        db.rename("yamada", "山田太郎")
        db.delete("yamada")

An engine with the same ``voiceprint_store`` sees the change on its next reset
(or ``asr_engine_voiceprint_reload``).
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any, Optional

from .errors import NativeError

_NAMES = {
    0: "ASR_OK", -1: "ASR_ERR_FAILED", -2: "ASR_ERR_INVALID_ARGUMENT", -3: "ASR_ERR_NOT_READY",
    -4: "ASR_ERR_BUSY", -5: "ASR_ERR_NOT_FOUND", -6: "ASR_ERR_IO", -7: "ASR_ERR_FORMAT",
    -8: "ASR_ERR_UNSUPPORTED", -9: "ASR_ERR_CRYPTO_UNAVAILABLE", -10: "ASR_ERR_PASSPHRASE_REQUIRED",
    -11: "ASR_ERR_ACCESS_DENIED", -12: "ASR_ERR_INTERNAL",
}


def _bind(lib: ctypes.CDLL) -> None:
    if not hasattr(lib, "asr_voiceprint_db_open"):
        raise RuntimeError("the native library is too old (no asr_voiceprint_db_open)")
    h, s, i32, buf = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, [ctypes.c_char_p, ctypes.c_int32]
    lib.asr_voiceprint_db_open.restype = h
    lib.asr_voiceprint_db_open.argtypes = [s]
    lib.asr_voiceprint_db_close.restype = None
    lib.asr_voiceprint_db_close.argtypes = [h]
    lib.asr_voiceprint_db_last_error.restype = s
    lib.asr_voiceprint_db_last_error.argtypes = [h]
    for name, args in (
        ("asr_voiceprint_db_status", [h]),
        ("asr_voiceprint_db_reload", [h]),
        ("asr_voiceprint_db_path", [h, *buf]),
        ("asr_voiceprint_db_list", [h, *buf]),
        ("asr_voiceprint_db_get", [h, s, *buf]),
        ("asr_voiceprint_db_enroll", [h, ctypes.POINTER(ctypes.c_float), ctypes.c_int64, i32, s, s]),
        ("asr_voiceprint_db_enroll_file", [h, s, s, s]),
        ("asr_voiceprint_db_delete", [h, s]),
        ("asr_voiceprint_db_remove_sample", [h, s, s]),
        ("asr_voiceprint_db_rename", [h, s, s]),
        ("asr_voiceprint_db_set_active", [h, s, i32]),
    ):
        fn = getattr(lib, name)
        fn.restype = ctypes.c_int
        fn.argtypes = args


def _b(text: Optional[str]) -> Optional[bytes]:
    return None if text is None else str(text).encode("utf-8")


class VoiceprintDb:
    """One voiceprint store file. ``options`` uses the engine's names
    (``voiceprint_store``, ``user_dir``, ``voiceprint_encrypt``, ``voiceprint_key_file``,
    ``embedding_model`` ...), as a ``"k=v;k=v"`` string or a dict. ``store`` is a
    shortcut for ``voiceprint_store`` (relative = under the user folder)."""

    def __init__(
        self,
        store: Optional[str | Path] = None,
        options: str | dict[str, Any] = "",
        *,
        root: Optional[str | Path] = None,
        library: Optional[str | Path] = None,
    ) -> None:
        from .native_abi import find_library, load_library

        root_path = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        lib_path = Path(library) if library else find_library(root_path)
        if lib_path is None:
            raise RuntimeError("native library not found (build it, or set SHERPA_EMBED_ASR_LIB)")
        lib = load_library(lib_path)
        _bind(lib)
        self._lib = lib
        parts = [f"root={root_path}"]
        if isinstance(options, dict):
            parts += [f"{k}={v}" for k, v in options.items()]
        elif options:
            parts.append(options.strip("; "))
        if store is not None:
            parts.append(f"voiceprint_store={store}")
        self._h = lib.asr_voiceprint_db_open(";".join(parts).encode("utf-8"))
        if not self._h:
            raise MemoryError("asr_voiceprint_db_open failed")
        self._buf = ctypes.create_string_buffer(1 << 16)

    # --- lifetime ---------------------------------------------------------
    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.asr_voiceprint_db_close(self._h)
        self._h = None

    def __enter__(self) -> "VoiceprintDb":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # noqa: D105
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # --- helpers ----------------------------------------------------------
    def _handle(self) -> int:
        if not getattr(self, "_h", None):
            raise RuntimeError("voiceprint db is closed")
        return self._h

    @property
    def last_error(self) -> str:
        h = getattr(self, "_h", None)
        raw = self._lib.asr_voiceprint_db_last_error(h) if h else b"closed"
        return (raw or b"").decode("utf-8", "replace")

    def _check(self, rc: int, what: str) -> int:
        if rc < 0:
            raise NativeError(f"{what}: {self.last_error}", rc, _NAMES.get(rc, "ASR_ERR_FAILED"))
        return rc

    def _text(self, fn, *args: Any) -> str:  # noqa: ANN001
        h = self._handle()
        n = self._check(fn(h, *args, self._buf, len(self._buf)), fn.__name__)
        if n >= len(self._buf):
            self._buf = ctypes.create_string_buffer(n + 1024)
            n = self._check(fn(h, *args, self._buf, len(self._buf)), fn.__name__)
        return self._buf.value.decode("utf-8")

    # --- reading ----------------------------------------------------------
    @property
    def path(self) -> str:
        """The store file (absolute)."""
        return self._text(self._lib.asr_voiceprint_db_path)

    @property
    def writable(self) -> bool:
        """False when the file exists but cannot be opened (another user / PC,
        a missing key, altered): it is shown empty and never overwritten."""
        return self._lib.asr_voiceprint_db_status(self._handle()) == 0

    def reload(self) -> None:
        self._check(self._lib.asr_voiceprint_db_reload(self._handle()), "reload")

    def list(self) -> list[dict[str, Any]]:
        """Every person: ``{"id","name","samples","seconds","status"}``."""
        return json.loads(self._text(self._lib.asr_voiceprint_db_list) or "[]")

    def get(self, speaker_id: str) -> Optional[dict[str, Any]]:
        """One person with every sample (``sample_list``), or None."""
        try:
            return json.loads(self._text(self._lib.asr_voiceprint_db_get, _b(speaker_id)))
        except NativeError as exc:
            if exc.code == -5:
                return None
            raise

    def __contains__(self, speaker_id: object) -> bool:
        return isinstance(speaker_id, str) and self.get(speaker_id) is not None

    # --- one person at a time --------------------------------------------
    def enroll(self, speaker_id: str, pcm: Any, sample_rate: int = 16000, display_name: Optional[str] = None) -> int:
        """Add mono float PCM (``[-1, 1]``) for ``speaker_id``; returns the samples added."""
        import numpy as np

        a = np.ascontiguousarray(np.asarray(pcm, dtype=np.float32).reshape(-1))
        if a.size == 0:
            raise ValueError("enroll requires pcm")
        ptr = a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        return self._check(
            self._lib.asr_voiceprint_db_enroll(self._handle(), ptr, int(a.size), int(sample_rate),
                                               _b(speaker_id), _b(display_name)),
            "enroll",
        )

    def enroll_file(self, speaker_id: str, path: str | Path, display_name: Optional[str] = None) -> int:
        """Add an audio file (WAV / FLAC / MP3 / Ogg ...) for ``speaker_id``."""
        return self._check(
            self._lib.asr_voiceprint_db_enroll_file(self._handle(), _b(str(path)), _b(speaker_id), _b(display_name)),
            "enroll_file",
        )

    def delete(self, speaker_id: str) -> None:
        self._check(self._lib.asr_voiceprint_db_delete(self._handle(), _b(speaker_id)), "delete")

    def remove_sample(self, speaker_id: str, sample_id: str) -> None:
        self._check(self._lib.asr_voiceprint_db_remove_sample(self._handle(), _b(speaker_id), _b(sample_id)),
                    "remove_sample")

    def rename(self, speaker_id: str, display_name: str) -> None:
        self._check(self._lib.asr_voiceprint_db_rename(self._handle(), _b(speaker_id), _b(display_name)), "rename")

    def set_active(self, speaker_id: str, active: bool) -> None:
        self._check(self._lib.asr_voiceprint_db_set_active(self._handle(), _b(speaker_id), 1 if active else 0),
                    "set_active")
