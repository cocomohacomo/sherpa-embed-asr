"""The C++ text core from Python (docs/HOMOPHONE.md).

``TextCore`` wraps ``asr_text_*`` of the native library: 正文化, the masked
estimate (character n-gram) and the homophone choices, without a
recognizer. It is the product's code — the same finals come out as from the
engine — and runs in microseconds per final, where the Python reference
(``seibunka.py``) takes milliseconds.

    core = TextCore(root)
    r = core.normalize("もう何度も夫婦げんかして")     # {"final", "text", "marked", "edits", "choices"}
    for c in r["choices"]:                              # [原価/喧嘩/other] → the user picks
        for u in core.choose(c["id"], "喧嘩"):          # the picked final, then the ones decided by the re-estimate
            print(u["final"], u["by"], u["text"])
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any, Optional


class TextCore:
    def __init__(self, root: Optional[Path | str] = None, options: str = "", library: Optional[Path | str] = None) -> None:
        from .native_abi import find_library, load_library

        root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        lib_path = Path(library) if library else find_library(root)
        if lib_path is None:
            raise RuntimeError("native library not found (build it, or set SHERPA_EMBED_ASR_LIB)")
        lib = load_library(lib_path)  # the shared handle (Windows: its DLL folders added first)
        if not hasattr(lib, "asr_text_create"):
            raise RuntimeError(f"{lib_path}: too old (no asr_text_create)")
        lib.asr_text_create.restype = ctypes.c_void_p
        lib.asr_text_create.argtypes = [ctypes.c_char_p]
        lib.asr_text_destroy.argtypes = [ctypes.c_void_p]
        lib.asr_text_last_error.restype = ctypes.c_char_p
        lib.asr_text_last_error.argtypes = [ctypes.c_void_p]
        buf = [ctypes.c_char_p, ctypes.c_int32]
        lib.asr_text_normalize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, *buf]
        lib.asr_text_choose.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p, *buf]
        lib.asr_text_pending.argtypes = [ctypes.c_void_p, *buf]
        lib.asr_text_final.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, *buf]
        lib.asr_text_mask_probs.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, *buf]
        lib.asr_text_reset.argtypes = [ctypes.c_void_p]
        self._lib = lib
        opts = f"root={root}" + (";" + options.strip("; ") if options else "")
        self._h = lib.asr_text_create(opts.encode("utf-8"))
        err = lib.asr_text_last_error(self._h).decode("utf-8") if self._h else "asr_text_create failed"
        if not self._h or err:
            self.close()
            raise RuntimeError(err)
        self._buf = ctypes.create_string_buffer(1 << 16)

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.asr_text_destroy(self._h)
        self._h = None

    def __enter__(self) -> "TextCore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # noqa: D105
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def _call(self, fn, *args) -> Any:  # noqa: ANN001
        n = fn(self._h, *args, self._buf, len(self._buf))
        if n >= len(self._buf):  # the result did not fit: grow, ask again where that is safe
            self._buf = ctypes.create_string_buffer(n + 1024)
            if fn in (self._lib.asr_text_pending, self._lib.asr_text_final, self._lib.asr_text_mask_probs):
                n = fn(self._h, *args, self._buf, len(self._buf))
            else:
                raise RuntimeError("result larger than 64 KiB")
        if n < 0:
            raise RuntimeError(self._lib.asr_text_last_error(self._h).decode("utf-8") or "text core call failed")
        return self._buf.value.decode("utf-8")

    def normalize(self, text: str) -> dict[str, Any]:
        """One final through 正文化 (it joins the session window and the choices)."""
        return json.loads(self._call(self._lib.asr_text_normalize, text.encode("utf-8")))

    def choose(self, choice_id: int, text: str) -> list[dict[str, Any]]:
        """The user's pick; the finals that changed (the picked one first, ``by`` = user / auto)."""
        return json.loads(self._call(self._lib.asr_text_choose, int(choice_id), text.encode("utf-8")))

    def pending(self) -> list[dict[str, Any]]:
        return json.loads(self._call(self._lib.asr_text_pending))

    def final(self, final_id: int, marked: bool = False) -> str:
        """A final's current text; ``marked``: pending points as [a/b/other]."""
        return self._call(self._lib.asr_text_final, int(final_id), 1 if marked else 0)

    def mask_probs(self, left: str, options: list[str], right: str) -> list[float]:
        """Masked estimate: P(option) for the slot between ``left`` and ``right``."""
        return json.loads(self._call(self._lib.asr_text_mask_probs, left.encode("utf-8"),
                                     "\n".join(options).encode("utf-8"), right.encode("utf-8")))

    def reset(self) -> None:
        """New meeting: forget the window, the choices and the user's picks."""
        self._lib.asr_text_reset(self._h)
