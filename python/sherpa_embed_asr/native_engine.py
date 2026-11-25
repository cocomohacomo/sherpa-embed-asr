"""The C++ engine behind the Python engine's interface (ctypes over the C ABI).

:class:`NativeStreamingAsr` takes the same :class:`AsrHarnessConfig`, has the
same methods (``init`` / ``push_pcm`` / ``flush`` / ``reset`` / ``close`` /
``relabel_speakers``) and attributes the bench app uses (``on_event``,
``config``, ``metrics``, ``provider_used``, ``fell_back_to_cpu``,
``diarizer``) and delivers the same event dicts as
:class:`~sherpa_embed_asr.pipeline.SimulateStreamingAsr`. Step 1 of making the
C++ engine the one product engine: the bench app picks it with
``ASR_ENGINE=native`` (default ``python``).

Differences from the Python engine (C ABI as of this version):

* Settings the C++ engine does not have (``config_schema.json`` entries
  without ``native`` / ``struct``) are ignored; non-default ones are listed
  in the ``engine_ready`` event (``native_ignored``).
* Run-time changes: only the partial cadence (``emit_partials`` …, applied
  on ``reset`` / ``push_pcm`` when ``config`` changed).
* ``metrics``: final / partial decode times from the events, diarization
  and punctuation wall times from ``asr_engine_stats_json``.
* ``_dictionary``: the C++ dictionary (``asr_dictionary_apply``) on the
  same file.
* ``parallel_workers`` != 1: the C++ engine makes the finals on one worker
  thread (stream order); their events reach ``on_event`` from that thread,
  ``push_pcm`` returns at once, ``drain`` / ``pending_seconds`` as in python.
* LLM interface (``llm_context``): the C++ engine writes the records
  (``asr_engine_llm_session_json``, ``ASR_EVENT_LLM_CONTEXT``); the kana
  ``reading`` is added here (``llm_context_reading`` /
  :meth:`NativeStreamingAsr.set_llm_reading_provider`), like a C# host would.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .config_schema import entries
from .metrics import RtfAccumulator

EVENT_NAMES = {
    1: "partial", 2: "final", 3: "speaker", 4: "polished", 5: "metrics",
    6: "error", 7: "turn", 8: "overlap", 9: "relabel", 10: "llm_context", 11: "correction", 12: "normalized",
}
POLISH_LEVELS = {"off": 0, "keba": 1, "a": 1, "filler": 2, "b": 2, "normalize": 3, "c": 3, "seibun": 3,
                 "summarize": 4, "summary": 4, "clean": 5, "formal": 6}
RUNTIME_KEYS = ("emit_partials", "partial_interval_sec", "partial_clock", "partial_max_duty", "partial_growth")
WINDOWS = sys.platform == "win32"
LIB_NAMES = ("sherpa_embed_asr.dll",) if WINDOWS else ("libsherpa_embed_asr.so", "libsherpa_embed_asr.dylib")


class _AsrConfig(ctypes.Structure):
    _fields_ = [
        ("model_dir", ctypes.c_char_p), ("vad_model_path", ctypes.c_char_p), ("tokens_path", ctypes.c_char_p),
        ("encoder_path", ctypes.c_char_p), ("decoder_path", ctypes.c_char_p), ("joiner_path", ctypes.c_char_p),
        ("provider", ctypes.c_char_p), ("openvino_config", ctypes.c_char_p),
        ("sample_rate", ctypes.c_int32), ("num_threads_asr", ctypes.c_int32),
        ("enable_diarization", ctypes.c_int32), ("max_speakers", ctypes.c_int32),
        ("polish_level", ctypes.c_int32), ("max_speech_sec", ctypes.c_float),
        ("rtf_warn_threshold", ctypes.c_float), ("debug", ctypes.c_int32),
    ]


class _AsrEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int32), ("text", ctypes.c_char_p), ("spk_id", ctypes.c_char_p),
        ("t0_sec", ctypes.c_double), ("t1_sec", ctypes.c_double), ("rtf", ctypes.c_double),
        ("audio_sec", ctypes.c_double), ("wall_sec", ctypes.c_double), ("rss_bytes", ctypes.c_int64),
        ("provider_used", ctypes.c_char_p), ("fell_back_to_cpu", ctypes.c_int32),
        ("turn_index", ctypes.c_int32), ("speaker_count", ctypes.c_int32),
        ("speech_t0_sec", ctypes.c_double), ("speech_t1_sec", ctypes.c_double),
        ("overlapped", ctypes.c_int32), ("backchannel", ctypes.c_int32),
        ("raw_text", ctypes.c_char_p), ("other_spk_id", ctypes.c_char_p),
        ("char_times", ctypes.POINTER(ctypes.c_double)), ("char_count", ctypes.c_int32),
        ("speaker_status", ctypes.c_char_p), ("speaker_assignment", ctypes.c_char_p),
        ("speaker_name", ctypes.c_char_p), ("speaker_confidence", ctypes.c_double),
        ("speaker_candidates", ctypes.c_char_p),
        ("t0_unix", ctypes.c_double), ("t1_unix", ctypes.c_double),
        ("correction_applied", ctypes.c_int32), ("correction_prob", ctypes.c_double),
        ("correction_options", ctypes.c_char_p),
        ("channel", ctypes.c_int32),
        ("language", ctypes.c_char_p),
    ]


_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.POINTER(_AsrEvent), ctypes.c_void_p)


def _s(b: Optional[bytes]) -> str:
    return b.decode("utf-8", "replace") if b else ""


def find_library(root: Optional[Path | str] = None) -> Optional[Path]:
    """``SHERPA_EMBED_ASR_LIB`` (file), else the library in the install root
    (``bin`` / ``lib``, distro) or a build folder (dev checkout)."""
    env = os.environ.get("SHERPA_EMBED_ASR_LIB", "").strip()
    if env:
        return Path(env) if Path(env).is_file() else None
    if root is None:
        from .install_root import discover_install_root

        root = discover_install_root()
    root = Path(root)
    for sub in ("bin", "lib", "build", "build/Release", "build/RelWithDebInfo", "build-dist/Release"):
        for name in LIB_NAMES:
            if (root / sub / name).is_file():
                return root / sub / name
    return None


def dll_dirs(path: Path) -> list[Path]:
    """Folders the library's sherpa-onnx / onnxruntime DLLs are looked up in.

    Distro: next to the library (``bin``). Dev build (``build/Release``):
    ``SHERPA_EMBED_ASR_DLL_DIRS`` (``os.pathsep`` list), ``SHERPA_ONNX_ROOT``
    (``bin`` / ``lib``) and the ``SHERPA_ONNX_ROOT`` the build was configured
    with (``CMakeCache.txt``). The ``sherpa_onnx`` wheel's ``lib`` is not
    added (unless the build was configured against it): its onnxruntime is
    a different build (docs/ENGINE.md).
    """
    path = Path(path)
    out = [path.parent, path.parent.parent / "bin"]
    env = os.environ.get("SHERPA_EMBED_ASR_DLL_DIRS", "")
    out += [Path(d) for d in env.split(os.pathsep) if d.strip()]
    roots = [os.environ.get("SHERPA_ONNX_ROOT", "")]
    for d in (path.parent, path.parent.parent):
        cache = d / "CMakeCache.txt"
        if cache.is_file():
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("SHERPA_ONNX_ROOT:"):
                    roots.append(line.split("=", 1)[1].strip())
            break
    for r in roots:
        if r:
            out += [Path(r) / "bin", Path(r) / "lib"]
    seen: list[Path] = []
    for d in out:
        if d.is_dir() and d.resolve() not in seen:
            seen.append(d.resolve())
    return seen


ENGINES = ("auto", "native", "python")


def resolve_engine(requested: Optional[str], root: Optional[Path | str] = None) -> tuple[str, str]:
    """``auto`` (default) / ``native`` / ``python`` → (``native`` | ``python``, why).

    ``auto`` is the C++ engine when its library is found (distro ``bin``,
    ``SHERPA_EMBED_ASR_LIB``, dev ``build/``), else the Python reference
    engine. ``native`` stays native (a missing library is then an error).
    """
    req = (requested or "auto").strip().lower() or "auto"
    if req == "python":
        return "python", "requested"
    if req == "native":
        return "native", "requested"
    if req != "auto":
        raise ValueError(f"engine {requested!r}: expected one of {', '.join(ENGINES)}")
    lib = find_library(root)
    if lib is not None:
        return "native", f"auto: {lib}"
    return "python", "auto: C++ library not found"


_LIB_LOCK = threading.Lock()
_LIBS: dict[str, ctypes.CDLL] = {}


def load_library(path: Path) -> ctypes.CDLL:
    key = str(Path(path).resolve())
    with _LIB_LOCK:
        if key in _LIBS:
            return _LIBS[key]
        if WINDOWS:
            for d in dll_dirs(Path(path)):
                os.add_dll_directory(str(d))
        try:
            lib = ctypes.CDLL(key)
        except OSError as exc:
            from .errors import ModelNotReadyError

            dirs = ", ".join(str(d) for d in dll_dirs(Path(path))) or "-"
            raise ModelNotReadyError(
                f"{key}: cannot load ({exc}). Its sherpa-onnx / onnxruntime DLLs are looked up in: {dirs} "
                "(set SHERPA_ONNX_ROOT or SHERPA_EMBED_ASR_DLL_DIRS)"
            ) from exc
        lib.asr_config_init_defaults.argtypes = [ctypes.POINTER(_AsrConfig)]
        lib.asr_engine_create_ex.restype = ctypes.c_void_p
        lib.asr_engine_create_ex.argtypes = [ctypes.POINTER(_AsrConfig), ctypes.c_char_p]
        if hasattr(lib, "asr_engine_is_ready"):
            lib.asr_engine_is_ready.restype = ctypes.c_int
            lib.asr_engine_is_ready.argtypes = [ctypes.c_void_p]
            lib.asr_engine_init_warnings.restype = ctypes.c_int
            lib.asr_engine_init_warnings.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
            lib.asr_event_struct_size.restype = ctypes.c_int32
            lib.asr_event_struct_size.argtypes = []
            native = int(lib.asr_event_struct_size())
            if hasattr(lib, "asr_config_struct_size"):
                lib.asr_config_struct_size.restype = ctypes.c_int32
                cfg_size = int(lib.asr_config_struct_size())
                if cfg_size != ctypes.sizeof(_AsrConfig):
                    from .errors import ModelNotReadyError

                    raise ModelNotReadyError(
                        f"{key}: AsrConfig is {cfg_size} bytes, the Python mirror {ctypes.sizeof(_AsrConfig)}"
                    )
            if native != ctypes.sizeof(_AsrEvent):
                from .errors import ModelNotReadyError

                raise ModelNotReadyError(
                    f"{key}: AsrEvent is {native} bytes, the Python mirror {ctypes.sizeof(_AsrEvent)}"
                )
        lib.asr_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.asr_engine_set_callback.argtypes = [ctypes.c_void_p, _CALLBACK, ctypes.c_void_p]
        lib.asr_engine_push_pcm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
        lib.asr_engine_push_pcm_interleaved.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
                                                        ctypes.c_int32, ctypes.c_int32]
        lib.asr_engine_push_pcm_interleaved.restype = ctypes.c_int
        for fn in ("asr_engine_flush", "asr_engine_reset", "asr_engine_relabel", "asr_engine_fell_back_to_cpu"):
            getattr(lib, fn).argtypes = [ctypes.c_void_p]
            getattr(lib, fn).restype = ctypes.c_int
        lib.asr_engine_set_options.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.asr_engine_set_options.restype = ctypes.c_int
        for fn in ("asr_engine_last_error", "asr_engine_provider_used"):
            getattr(lib, fn).argtypes = [ctypes.c_void_p]
            getattr(lib, fn).restype = ctypes.c_char_p
        lib.asr_engine_export.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_export.restype = ctypes.c_int
        lib.asr_diarization_speaker_count.argtypes = [ctypes.c_void_p]
        lib.asr_diarization_speaker_count.restype = ctypes.c_int32
        lib.asr_version.restype = ctypes.c_char_p
        lib.asr_engine_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_stats_json.restype = ctypes.c_int
        lib.asr_engine_relabel_speakers.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.asr_engine_relabel_speakers.restype = ctypes.c_int
        lib.asr_engine_reset_diarization.argtypes = [ctypes.c_void_p]
        lib.asr_engine_reset_diarization.restype = ctypes.c_int
        lib.asr_engine_transcript_clear.argtypes = [ctypes.c_void_p]
        lib.asr_engine_transcript_clear.restype = None
        lib.asr_engine_drain.argtypes = [ctypes.c_void_p]
        lib.asr_engine_drain.restype = ctypes.c_int
        lib.asr_engine_pending_sec.argtypes = [ctypes.c_void_p]
        lib.asr_engine_pending_sec.restype = ctypes.c_double
        lib.asr_engine_voiceprint_available.argtypes = [ctypes.c_void_p]
        lib.asr_engine_voiceprint_available.restype = ctypes.c_int
        lib.asr_engine_label_speaker.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_char_p, ctypes.c_char_p,
        ]
        lib.asr_engine_label_speaker.restype = ctypes.c_int
        lib.asr_engine_reject_speaker.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_char_p,
        ]
        lib.asr_engine_reject_speaker.restype = ctypes.c_int
        lib.asr_engine_unlabel_speaker.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
        ]
        lib.asr_engine_unlabel_speaker.restype = ctypes.c_int
        lib.asr_engine_voiceprint_suggest.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32,
        ]
        lib.asr_engine_voiceprint_suggest.restype = ctypes.c_int
        lib.asr_engine_voiceprint_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.asr_engine_voiceprint_save.restype = ctypes.c_int
        if hasattr(lib, "asr_engine_voiceprint_delete"):
            lib.asr_engine_voiceprint_delete.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.asr_engine_voiceprint_delete.restype = ctypes.c_int
        for name in ("asr_engine_export_settings", "asr_engine_import_settings"):
            if hasattr(lib, name):  # SEASET01 settings pack (docs/SETTINGS_PACK.md)
                getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
                getattr(lib, name).restype = ctypes.c_int
        # storage with a passphrase / saved sessions (docs/STORAGE.md)
        for name in ("asr_engine_export_settings_ex", "asr_engine_import_settings_ex",
                     "asr_engine_export_session", "asr_engine_import_session"):
            if hasattr(lib, name):
                getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p]
                getattr(lib, name).restype = ctypes.c_int
        if hasattr(lib, "asr_engine_save_session_audio"):
            lib.asr_engine_save_session_audio.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.asr_engine_save_session_audio.restype = ctypes.c_int
        if hasattr(lib, "asr_user_dir"):
            lib.asr_user_dir.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
            lib.asr_user_dir.restype = ctypes.c_int
        lib.asr_engine_voiceprint_profiles.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
        ]
        lib.asr_engine_voiceprint_profiles.restype = ctypes.c_int
        lib.asr_engine_enroll_speaker.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.asr_engine_enroll_speaker.restype = ctypes.c_int
        # realtime feedback (docs/REALTIME_FEEDBACK.md); older libraries lack them
        for fname, args in (
            ("asr_engine_merge_speakers", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]),
            ("asr_engine_move_segment", [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_char_p,
                                         ctypes.c_char_p, ctypes.c_int32]),
            ("asr_engine_rename_speaker", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]),
            ("asr_engine_speakers_json", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]),
            ("asr_engine_set_hotwords", [ctypes.c_void_p, ctypes.c_char_p]),
            ("asr_engine_hotwords_json", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]),
            ("asr_engine_edit_final", [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_char_p,
                                       ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]),
            ("asr_engine_homophones_json", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]),
            ("asr_engine_choose_homophone", [ctypes.c_void_p, ctypes.c_int64, ctypes.c_char_p]),
            # without these the 64-bit handle went through as a C int: OverflowError on
            # Windows (real-machine report 2026-11-17)
            ("asr_engine_homophone_evidence", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]),
            ("asr_engine_add_homophone_evidence", [ctypes.c_void_p, ctypes.c_char_p]),
            ("asr_engine_label_requests_json", [ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_char_p,
                                                ctypes.c_int32]),
        ):
            fn = getattr(lib, fname, None)
            if fn is not None:
                fn.argtypes = args
                fn.restype = ctypes.c_int
        lib.asr_engine_llm_session_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_llm_session_json.restype = ctypes.c_int
        lib.asr_dictionary_apply.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_dictionary_apply.restype = ctypes.c_int
        _LIBS[key] = lib
        return lib


def native_user_dir(configured: str = "", lib: Optional[ctypes.CDLL] = None) -> str:
    """The user data folder as the C++ library resolves it (sherpa_embed_asr.storage otherwise)."""
    fn = getattr(lib, "asr_user_dir", None) if lib is not None else None
    if fn is None:
        from .storage import user_dir

        return str(user_dir(configured or None))
    arg = configured.encode("utf-8") if configured else None
    n = fn(arg, None, 0)
    buf = ctypes.create_string_buffer(max(1, n + 1))
    fn(arg, buf, len(buf))
    return buf.value.decode("utf-8")


def _option_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if value is None:
        return "none"
    return str(value)


class NativeDictionary:
    """The C++ term dictionary on a file (``asr_dictionary_apply``)."""

    def __init__(self, lib: ctypes.CDLL, path: str) -> None:
        self._lib = lib
        self.path = str(path)

    def apply(self, text: str) -> str:
        raw = text.encode("utf-8")
        size = max(4096, 4 * len(raw) + 16)
        while True:
            buf = ctypes.create_string_buffer(size)
            n = self._lib.asr_dictionary_apply(self.path.encode("utf-8"), raw, buf, size)
            if n < 0:
                raise ValueError(buf.value.decode("utf-8", "replace"))
            if n < size:
                return buf.raw[:n].decode("utf-8")
            size = n + 1


class _NativeProfile:
    """Duck-type of python ``oed.profiles.Profile`` for the bench UI."""

    def __init__(self, row: dict[str, Any]) -> None:
        self.display_name = str(row.get("name") or row.get("id") or "")
        self.status = str(row.get("status") or "active")
        self._samples = int(row.get("samples") or 0)
        self._seconds = float(row.get("seconds") or 0.0)

    def active(self, _model: Any = None) -> list[Any]:
        n = max(self._samples, 0)
        if n <= 0:
            return []
        dur = self._seconds / float(n)
        return [type("S", (), {"duration": dur})() for _ in range(n)]


class _NativeStoreView:
    """Duck-type of python ``ProfileStore`` (profiles listing only)."""

    def __init__(self, profiles: dict[str, _NativeProfile]) -> None:
        self.main = None
        self.profiles = profiles


class _NativeDiarizer:
    """Stands for the C++ clusterer (the bench checks ``diarizer is not None``)."""

    def __init__(self, owner: "NativeStreamingAsr") -> None:
        self._owner = owner

    @property
    def speaker_count(self) -> int:
        h = self._owner._handle
        return int(self._owner._lib.asr_diarization_speaker_count(h)) if h else 0


class _NativeVoiceprintDiarizer(_NativeDiarizer):
    """C ABI voiceprint: same method names the bench calls on oed."""

    def label_segment(
        self,
        t0: float,
        t1: float,
        speaker_id: str,
        display_name: Optional[str] = None,
        consent_ref: Optional[str] = None,
    ) -> dict[str, Any]:
        del consent_ref
        return self._owner.label_speaker(t0, t1, speaker_id, display_name)

    def reject_segment(self, t0: float, t1: float, speaker_id: str) -> dict[str, Any]:
        return self._owner.reject_speaker(t0, t1, speaker_id)

    def unlabel_segment(self, t0: float, t1: float) -> dict[str, Any]:
        return self._owner.unlabel_speaker(t0, t1)

    def suggest_labels(self, k: int = 3) -> list[dict[str, Any]]:
        return self._owner.suggest_labels(k)

    def save_store(self, path: Optional[str] = None) -> str:
        return self._owner.save_voiceprint(path)

    def delete_profile(self, speaker_id: str) -> None:
        self._owner.delete_voiceprint(speaker_id)

    def enroll(
        self,
        store: Any,
        speaker_id: str,
        pcm: Any,
        display_name: Optional[str] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del store, kwargs
        return self._owner.enroll_speaker(pcm, speaker_id, display_name)

    @property
    def store(self) -> _NativeStoreView:
        rows = self._owner.voiceprint_profiles()
        profs = {str(r["id"]): _NativeProfile(r) for r in rows if r.get("id")}
        return _NativeStoreView(profs)


class NativeStreamingAsr:
    """C++ engine with the Python engine's interface (see the module docstring)."""

    def __init__(
        self,
        config: Any = None,
        on_event: Optional[Callable[[dict], None]] = None,
        *,
        library: Optional[Path | str] = None,
        root: Optional[Path | str] = None,
        seibunka: bool = True,
        native_options: str = "",
        correction: bool = True,
        conditioning: bool = True,
        continuous_time: bool = False,
        punct_tidy: bool = True,
    ) -> None:
        """seibunka: the C++ 正文化 stage ("normalized" events after each final,
        docs/SEIBUNKA.md); correction: the context correction ("correction"
        events, docs/LIGHT_CORRECTION.md); conditioning: the input conditioning
        (docs/AUDIO_CONDITIONING.md). All on by default like the library, off to
        mirror the Python engine exactly (it has none of them).
        continuous_time: event times on the library's session axis (they go on
        across flush / reset, docs/ENGINE.md). Off by default here: like the
        Python engine, every stream starts at 0 — the evaluation tools and the
        benchmark app (per-run recordings) count on it."""
        from .pipeline import AsrHarnessConfig

        self._seibunka = seibunka
        self._correction = correction
        self._conditioning = conditioning
        self._continuous_time = continuous_time
        self._punct_tidy = punct_tidy
        # C++-only options (k=v;...): correction_suggest, seibunka_window,
        # asr_redecode_gap_sec, ... (docs/CONFIG.md) appended after the config's
        self._native_options = native_options.strip("; ")
        self.config = config if config is not None else AsrHarnessConfig()
        self.on_event = on_event
        self.metrics = RtfAccumulator(warn_threshold=float(self.config.rtf_warn_threshold))
        self.provider_used = ""
        self.fell_back_to_cpu = False
        self.diarizer: Optional[_NativeDiarizer] = None
        self._hotwords = ""
        self._punct_model: Optional[object] = None
        self._dictionary: Optional[NativeDictionary] = None
        self._stats = {"diarization_wall_sec": 0.0, "punctuation_wall_sec": 0.0}
        self._library = library
        self._root = root
        self._lib: Optional[ctypes.CDLL] = None
        self._handle: Optional[int] = None
        self._cb = _CALLBACK(self._on_native_event)  # keep alive
        self._error: Optional[BaseException] = None
        # A final and the events C++ sends right after it (llm_context,
        # speaker, overlaps): held so the final gets its overlap ranges and
        # id like python.
        self._pending: list[dict] = []
        # Events arrive on the caller's thread (parallel_workers = 1) or the
        # C++ finalization worker's: the regrouping state is guarded.
        self._ev_lock = threading.RLock()
        self._async = int(getattr(self.config, "parallel_workers", 1)) != 1
        self._llm_reading: Optional[Callable[[str], str]] = None
        self._relabel: list[dict] = []
        self._runtime: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._owned: list[bytes] = []

    # ------------------------------------------------------------------
    def _options(self) -> tuple[_AsrConfig, str, list[str]]:
        cfg = self.config
        c = _AsrConfig()
        self._lib.asr_config_init_defaults(ctypes.byref(c))
        owned: list[bytes] = []

        def s(text: str) -> bytes:
            b = str(text).encode("utf-8")
            owned.append(b)
            return b

        struct_map = {
            "model_dir": "model_dir", "vad_model_path": "vad_model_path", "encoder": "encoder_path",
            "decoder": "decoder_path", "joiner": "joiner_path", "tokens": "tokens_path", "provider": "provider",
        }
        for key, field in struct_map.items():
            value = getattr(cfg, key, "")
            if value:
                setattr(c, field, s(value))
        c.sample_rate = int(cfg.sample_rate)
        c.num_threads_asr = int(cfg.num_threads_asr)
        c.enable_diarization = 1 if cfg.enable_diarization else 0
        c.max_speakers = int(cfg.max_speakers)
        c.polish_level = POLISH_LEVELS.get(str(cfg.polish_level or "off").lower(), 0)
        c.max_speech_sec = float(cfg.max_speech_sec)
        c.rtf_warn_threshold = float(cfg.rtf_warn_threshold)
        c.debug = 1 if cfg.debug else 0
        self._owned = owned
        opts, ignored = [], []
        defaults = {e["key"]: e.get("default") for e in entries()}
        for e in entries():
            if not e.get("python", True) or not hasattr(cfg, e["key"]):
                continue
            value = getattr(cfg, e["key"])
            if e.get("native"):
                text = _option_value(value)
                if ";" in text or "\n" in text:
                    raise ValueError(f"{e['key']}: ';' or newline in {text!r}")
                opts.append(f"{e['native']}={text}")
            elif not e.get("struct") and value != defaults.get(e["key"]):
                ignored.append(e["key"])
        if self._root is not None:
            opts.append(f"root={self._root}")
        if not getattr(self, "_seibunka", True):
            opts.append("seibunka=0")
        if not getattr(self, "_correction", True):
            opts.append("correction_suggest=0")
        if not getattr(self, "_conditioning", True):
            opts.append("audio_conditioning=0")
        opts.append(f"continuous_time={int(bool(getattr(self, '_continuous_time', False)))}")
        if not getattr(self, "_punct_tidy", True):
            opts.append("punct_tidy=0")  # the model's punctuation as the Python engine writes it
        extra = getattr(self, "_native_options", "")
        if extra:
            opts.append(extra)
        self._runtime = {k: getattr(cfg, k) for k in RUNTIME_KEYS}
        return c, ";".join(opts), ignored

    def init(self) -> None:
        """Load the library and create the engine (models load here)."""
        if self._handle is not None:
            return
        lib_path = Path(self._library) if self._library else find_library(self._root)
        if lib_path is None:
            from .errors import ModelNotReadyError

            raise ModelNotReadyError(
                "C++ engine library not found (sherpa_embed_asr.dll / libsherpa_embed_asr.so): "
                "build it (cmake) or set SHERPA_EMBED_ASR_LIB"
            )
        self._lib = load_library(lib_path)
        c, opts, ignored = self._options()
        handle = self._lib.asr_engine_create_ex(ctypes.byref(c), opts.encode("utf-8"))
        if not handle:
            raise MemoryError("asr_engine_create_ex returned NULL")
        self._handle = handle
        self._lib.asr_engine_set_callback(handle, self._cb, None)
        err = _s(self._lib.asr_engine_last_error(handle))
        self.provider_used = _s(self._lib.asr_engine_provider_used(handle))
        self.fell_back_to_cpu = bool(self._lib.asr_engine_fell_back_to_cpu(handle))
        self.metrics.provider_used = self.provider_used
        self.metrics.fell_back_to_cpu = self.fell_back_to_cpu
        is_ready = getattr(self._lib, "asr_engine_is_ready", None)  # libraries since the R1 refactor
        ready = bool(is_ready(handle)) if is_ready is not None else bool(self.provider_used)
        if not ready:  # Init failed (models missing …): no engine
            self.close()
            from .errors import ModelNotReadyError

            raise ModelNotReadyError(err or "C++ engine failed to initialize")
        init_warnings = getattr(self._lib, "asr_engine_init_warnings", None)
        if init_warnings is not None:
            n = int(init_warnings(handle, None, 0))
            buf = ctypes.create_string_buffer(max(1, n + 1))
            init_warnings(handle, buf, len(buf))
            warn_text = buf.value.decode("utf-8", "replace")
        else:
            warn_text = err.split("|")[-1] if err else ""
        warnings = [w.strip() for w in warn_text.split(";") if ":" in w]
        for w in warnings:  # init warnings (callback was not set yet)
            code, _, msg = w.partition(": ")
            self._emit({"type": "metrics", "text": code.strip(), "warning": msg.strip()})
        if self.config.enable_diarization:
            vp = int(self._lib.asr_engine_voiceprint_available(handle))
            self.diarizer = _NativeVoiceprintDiarizer(self) if vp else _NativeDiarizer(self)
        codes = {w.partition(":")[0].strip() for w in warnings}
        if (self.config.punctuation or "off").lower() == "model" and "punct_model_missing" not in codes:
            self._punct_model = object()  # loaded (the bench only checks for None)
        self._hotwords = self._display_hotwords(codes)
        if self.config.dictionary_path and "dictionary_failed" not in codes:
            self._dictionary = NativeDictionary(self._lib, self.config.dictionary_path)
        self._emit(
            {
                "type": "metrics",
                "text": "engine_ready",
                "engine": "native",
                "version": _s(self._lib.asr_version()),
                "provider_used": self.provider_used,
                "fell_back_to_cpu": self.fell_back_to_cpu,
                "diarization": self.diarizer is not None,
                "native_ignored": ignored,
            }
        )
        if self.config.llm_context:
            from .llm_context import default_reading_provider

            if (self.config.llm_context_reading or "off").lower() == "auto":
                self._llm_reading = default_reading_provider()
            self._emit(self.llm_session())

    def llm_session(self) -> dict:
        """The ``llm_session`` record (C++ ``asr_engine_llm_session_json``)."""
        text = self._read_text(self._lib.asr_engine_llm_session_json)
        if text is None:
            raise RuntimeError("asr_engine_llm_session_json failed")
        return json.loads(text)

    def set_llm_reading_provider(self, provider: Optional[Callable[[str], str]]) -> None:
        """Kana reading for llm_context (``str -> str``, None = off)."""
        self._llm_reading = provider

    def _display_hotwords(self, codes: set[str]) -> str:
        """The hotword lines the C++ engine builds (same rules as python;
        parity-tested), for the bench's dictionary line."""
        cfg = self.config
        if not cfg.dictionary_path or "dictionary_failed" in codes or float(cfg.hotwords_score) <= 0:
            return ""
        try:
            from .pipeline.text import hotword_phrase, load_token_chars
            from .textpost import TermDictionary

            d = TermDictionary.load(cfg.dictionary_path)
            vocab = load_token_chars(cfg.tokens)
            lines = []
            for term in d.terms:
                upper = "".join(chr(ord(ch) - 32) if "a" <= ch <= "z" else ch for ch in term)
                for t in (term, upper):
                    if vocab and all(ch in vocab for ch in t if not ch.isspace()):
                        lines.append(f"{hotword_phrase(t)} :{d.hotword_score(term, float(cfg.hotwords_score)):.3g}")
                        break
            return "\n".join(lines)
        except Exception:  # noqa: BLE001 — display only
            return ""

    # ------------------------------------------------------------------
    def _read_text(self, fn, *args) -> Optional[str]:  # noqa: ANN001
        """A C ABI ``(…, out, out_len) -> full length`` text. Retried until the
        whole text fitted: with parallel_workers != 1 the worker can make it
        longer between the size query and the copy (a cut JSON otherwise)."""
        size = 256
        while True:
            buf = ctypes.create_string_buffer(size)
            n = fn(self._handle, *args, buf, size)
            if n < 0:
                return None
            if n < size:
                return buf.raw[:n].decode("utf-8")
            size = n + 64

    def _stats_due(self) -> bool:
        """Stage times from the engine at most every 0.5 s while audio is pushed:
        the stats JSON is built and parsed per call (4.5 % of the push thread
        when it ran on every 100 ms chunk). flush / drain / reset / close sync."""
        return time.perf_counter() - getattr(self, "_stats_at", 0.0) >= 0.5

    def _sync_stats(self) -> None:
        """Stage wall times since the last call → metrics (clear_run safe)."""
        text = self._read_text(self._lib.asr_engine_stats_json)
        if not text:
            return
        now = json.loads(text)
        for key, add in (("diarization_wall_sec", self.metrics.add_diarization_wall),
                         ("punctuation_wall_sec", self.metrics.add_punctuation_wall)):
            delta = float(now.get(key, 0.0)) - self._stats[key]
            if delta > 0:
                add(delta)
            self._stats[key] = float(now.get(key, 0.0))

    def _check(self, rc: int, what: str, sync: bool = True) -> None:
        if self._handle is not None and sync:
            self._sync_stats()
            self._stats_at = time.perf_counter()
        err, self._error = self._error, None
        if err is not None:
            raise err
        if rc != 0:
            raise RuntimeError(f"{what}: {_s(self._lib.asr_engine_last_error(self._handle))}")

    def _apply_runtime_options(self) -> None:
        now = {k: getattr(self.config, k) for k in RUNTIME_KEYS}
        if now == self._runtime:
            return
        text = ";".join(f"{k}={_option_value(v)}" for k, v in now.items())
        self._check(self._lib.asr_engine_set_options(self._handle, text.encode("utf-8")), "set_options")
        self._runtime = now

    def push_pcm(self, samples) -> None:  # noqa: ANN001
        if self._handle is None:
            raise RuntimeError("NativeStreamingAsr.init() must be called before push_pcm()")
        pcm = np.ascontiguousarray(np.asarray(samples, dtype=np.float32).reshape(-1))
        if pcm.size == 0:
            return
        with self._lock:
            self._apply_runtime_options()
            rc = self._lib.asr_engine_push_pcm(
                self._handle, pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(pcm.size)
            )
            if not self._async:  # async: the worker may be inside a final's events
                self._flush_pending()
            self._check(rc, "push_pcm", sync=self._stats_due())

    def push_pcm_channels(self, samples) -> None:  # noqa: ANN001
        """Several time-aligned channels: array (frames, channels) as from a WAV
        or a sound card (docs/MULTICHANNEL_PLAN.md). Native option input_mode
        decides: "mix" (default) = their mean, like push_pcm; "separate" = one
        microphone per speaker: each channel is transcribed on its own, finals
        carry speaker = the channel's speaker id and "channel"."""
        if self._handle is None:
            raise RuntimeError("NativeStreamingAsr.init() must be called before push_pcm_channels()")
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim == 1:
            return self.push_pcm(x)
        x = np.ascontiguousarray(x)
        if x.shape[0] == 0:
            return None
        self._multi = True
        with self._lock:
            self._apply_runtime_options()
            rc = self._lib.asr_engine_push_pcm_interleaved(
                self._handle, x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(x.shape[0]), int(x.shape[1])
            )
            if not self._async:
                self._flush_pending()
            self._check(rc, "push_pcm_channels", sync=self._stats_due())
        return None

    def input_status(self) -> dict:
        """Multichannel input: channels, the mode in use ("" while input_mode=auto
        is still listening) and what auto decided on (level gap dB, coherence)."""
        text = self._read_text(self._lib.asr_engine_stats_json) if getattr(self, "_handle", None) else None
        st = json.loads(text) if text else {}
        return {"channels": int(st.get("input_channels", 1)), "mode": st.get("input_mode_used", ""),
                "level_diff_db": float(st.get("input_level_diff_db", 0.0)), "coherence": float(st.get("input_coherence", 0.0)),
                "lag_ms": float(st.get("input_lag_ms", 0.0))}

    def text_status(self) -> dict:
        """The text worker (正文化 / correction): active stages and finals still queued."""
        text = self._read_text(self._lib.asr_engine_stats_json) if getattr(self, "_handle", None) else None
        st = json.loads(text) if text else {}
        return {"seibunka": bool(st.get("seibunka_active", 0)), "correction": bool(st.get("correction_active", 0)),
                "seibunka_scorer": st.get("seibunka_scorer", ""),
                "correction_scorer": st.get("correction_scorer", ""), "session_terms": int(st.get("session_terms", 0)),
                "pending": int(st.get("correction_pending", 0)), "normalized": int(st.get("seibunka_normalized", 0)),
                "cpu_sec": float(st.get("correction_cpu_sec", 0.0))}

    def wait_text(self, timeout: float = 60.0) -> bool:
        """Block until the text worker has handled every final so far (False on timeout)."""
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            if self.text_status()["pending"] == 0:
                return True
            time.sleep(0.05)
        return self.text_status()["pending"] == 0

    def flush(self) -> None:
        if self._handle is None:
            return
        with self._lock:
            rc = self._lib.asr_engine_flush(self._handle)
            self._flush_pending()
            self._check(rc, "flush")

    def drain(self) -> None:
        """Wait until every queued final has been emitted (parallel_workers != 1)."""
        if self._handle is None:
            return
        with self._lock:
            rc = self._lib.asr_engine_drain(self._handle)
            self._flush_pending()
            self._check(rc, "drain")

    @property
    def pending_seconds(self) -> float:
        """Audio finalized by VAD but not yet emitted (worker queue)."""
        if self._handle is None:
            return 0.0
        return float(self._lib.asr_engine_pending_sec(self._handle))

    def reset(self) -> None:
        if self._handle is None:
            return
        with self._lock:
            self._flush_pending()
            self._apply_runtime_options()
            rc = self._lib.asr_engine_reset(self._handle)
            # the native reset drains the queued finals: the last of them is
            # held here (overlap events may follow) and must go out now, to the
            # handler of this stream, not with the next stream's first event
            self._flush_pending()
            self._check(rc, "reset")

    def clear_transcript(self) -> None:
        """Forget the session transcript (export) without touching the speakers."""
        if self._handle is None:
            return
        with self._lock:
            self._flush_pending()
            self._lib.asr_engine_transcript_clear(self._handle)
            self._check(0, "clear_transcript", sync=False)

    def reset_diarization(self) -> None:
        """New meeting: speakers restart at spk_0, transcript / turns cleared."""
        if self._handle is None:
            return
        with self._lock:
            rc = self._lib.asr_engine_reset_diarization(self._handle)
            self._flush_pending()
            self._relabel = []
            self._relabel_batch = []
            self._check(rc, "reset_diarization")

    def label_speaker(
        self,
        t0: float,
        t1: float,
        speaker_id: str,
        display_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Name the piece overlapping ``[t0, t1]`` (C ABI ``asr_engine_label_speaker``)."""
        if self._handle is None:
            raise RuntimeError("engine is closed")
        name = (display_name or "").encode("utf-8")
        with self._lock:
            before = len(self._relabel)
            n = self._lib.asr_engine_label_speaker(
                self._handle, float(t0), float(t1), str(speaker_id).encode("utf-8"),
                name if display_name else None,
            )
            self._check(-1 if n < 0 else 0, "label_speaker")
            rows = self._relabel[before:]
        return {"relabel": [(r["t0"], r["t1"], r["from"], r["to"]) for r in rows], "warning": None}

    def reject_speaker(self, t0: float, t1: float, speaker_id: str) -> dict[str, Any]:
        if self._handle is None:
            raise RuntimeError("engine is closed")
        with self._lock:
            before = len(self._relabel)
            n = self._lib.asr_engine_reject_speaker(
                self._handle, float(t0), float(t1), str(speaker_id).encode("utf-8"),
            )
            self._check(-1 if n < 0 else 0, "reject_speaker")
            rows = self._relabel[before:]
        return {"relabel": [(r["t0"], r["t1"], r["from"], r["to"]) for r in rows], "warning": None}

    def unlabel_speaker(self, t0: float, t1: float) -> dict[str, Any]:
        if self._handle is None:
            raise RuntimeError("engine is closed")
        with self._lock:
            before = len(self._relabel)
            n = self._lib.asr_engine_unlabel_speaker(self._handle, float(t0), float(t1))
            self._check(-1 if n < 0 else 0, "unlabel_speaker")
            rows = self._relabel[before:]
        return {"relabel": [(r["t0"], r["t1"], r["from"], r["to"]) for r in rows], "warning": None}

    # ---- realtime feedback (docs/REALTIME_FEEDBACK.md) ----------------------
    def _user_edit(self, what: str, call) -> list[dict]:  # noqa: ANN001
        if self._handle is None:
            raise RuntimeError("engine is closed")
        if getattr(self._lib, what, None) is None:
            raise RuntimeError(f"{what}: the native library is too old")
        with self._lock:
            before = len(self._relabel)
            n = call()
            self._check(-1 if n < 0 else 0, what)
            return self._relabel[before:]

    def merge_speakers(self, from_id: str, into_id: str) -> list[dict]:
        """One person was split in two: every piece of ``from_id`` becomes ``into_id``.
        Returns the relabel rows of the "user" batch (also emitted as an event)."""
        return self._user_edit("asr_engine_merge_speakers", lambda: self._lib.asr_engine_merge_speakers(
            self._handle, str(from_id).encode("utf-8"), str(into_id).encode("utf-8")))

    def label_requests(self, k: int = 1, min_sec: float = 2.0) -> list[dict[str, Any]]:
        """diarization_deferred: the pieces worth asking "who is this?" about,
        [{t0, t1, why, candidates: [{speaker, score}]}]. Answer with
        ``move_segment(t0, t1, person or None)``."""
        fn = getattr(self._lib, "asr_engine_label_requests_json", None)
        if self._handle is None or fn is None:
            return []
        text = self._read_text(fn, int(k), float(min_sec))
        try:
            return list(json.loads(text)) if text else []
        except json.JSONDecodeError:
            return []

    def move_segment(self, t0: float, t1: float, speaker_id: Optional[str] = None) -> str:
        """The piece overlapping ``[t0, t1]`` is ``speaker_id``'s (None = a new speaker).
        Returns the id it now has."""
        out = ctypes.create_string_buffer(256)
        self._user_edit("asr_engine_move_segment", lambda: self._lib.asr_engine_move_segment(
            self._handle, float(t0), float(t1), speaker_id.encode("utf-8") if speaker_id else None, out, 256))
        return out.value.decode("utf-8")

    def rename_speaker(self, speaker_id: str, display_name: str) -> None:
        """Display name of a speaker ("" clears); events carry it from now on."""
        self._user_edit("asr_engine_rename_speaker", lambda: self._lib.asr_engine_rename_speaker(
            self._handle, str(speaker_id).encode("utf-8"), str(display_name or "").encode("utf-8")))

    def speakers(self) -> list[dict[str, Any]]:
        """[{id, name, seconds, pieces, first, last}] by speaking time."""
        if self._handle is None or getattr(self._lib, "asr_engine_speakers_json", None) is None:
            return []
        text = self._read_text(self._lib.asr_engine_speakers_json)
        try:
            return list(json.loads(text)) if text else []
        except json.JSONDecodeError:
            return []

    def set_hotwords(self, terms: list[str] | str) -> int:
        """Hotwords for the rest of the session (replaces the previous list).
        Returns how many the model can spell; see hotwords() for the others."""
        if self._handle is None:
            raise RuntimeError("engine is closed")
        if getattr(self._lib, "asr_engine_set_hotwords", None) is None:
            raise RuntimeError("asr_engine_set_hotwords: the native library is too old")
        text = terms if isinstance(terms, str) else "\n".join(str(t) for t in terms)
        with self._lock:
            n = self._lib.asr_engine_set_hotwords(self._handle, text.encode("utf-8"))
            self._check(-1 if n < 0 else 0, "set_hotwords")
        return int(n)

    def edit_final(self, t0: float, t1: float, text: str, learn_hotwords: bool = True) -> list[str]:
        """The user corrected the final overlapping ``[t0, t1]`` (its speech span):
        the session transcript takes ``text``; with ``learn_hotwords`` the words
        the edit introduced become live hotwords. Returns the terms added."""
        if self._handle is None:
            raise RuntimeError("engine is closed")
        if getattr(self._lib, "asr_engine_edit_final", None) is None:
            raise RuntimeError("asr_engine_edit_final: the native library is too old")
        out = ctypes.create_string_buffer(4096)
        with self._lock:
            n = self._lib.asr_engine_edit_final(self._handle, float(t0), float(t1), str(text).encode("utf-8"),
                                                1 if learn_hotwords else 0, out, len(out))
            self._check(-1 if n < 0 else 0, "edit_final")
        try:
            return [str(t) for t in json.loads(out.value.decode("utf-8") or "[]")]
        except json.JSONDecodeError:
            return []

    def homophones(self) -> list[dict[str, Any]]:
        """Pending same-reading choices: [{id, final, at, len, reading, current,
        options: [{text, p}]}] — ``final`` is the ``id`` of the "normalized" event."""
        if self._handle is None or getattr(self._lib, "asr_engine_homophones_json", None) is None:
            return []
        text = self._read_text(self._lib.asr_engine_homophones_json)
        try:
            return list(json.loads(text)) if text else []
        except json.JSONDecodeError:
            return []

    def homophone_evidence(self) -> str:
        """The user's homophone picks ("reading\\tspelling\\tnats" lines) to keep
        for a later session (``add_homophone_evidence``)."""
        if self._handle is None or getattr(self._lib, "asr_engine_homophone_evidence", None) is None:
            return ""
        return self._read_text(self._lib.asr_engine_homophone_evidence) or ""

    def add_homophone_evidence(self, lines: str) -> int:
        """Give back picks saved from an earlier session. Returns the lines taken."""
        if self._handle is None:
            raise RuntimeError("engine is closed")
        fn = getattr(self._lib, "asr_engine_add_homophone_evidence", None)
        if fn is None:
            raise RuntimeError("asr_engine_add_homophone_evidence: the native library is too old")
        with self._lock:
            n = fn(self._handle, str(lines).encode("utf-8"))
        self._check(-1 if n < 0 else 0, "add_homophone_evidence")
        return int(n)

    def choose_homophone(self, choice_id: int, text: str) -> int:
        """The user's pick for a pending choice (an option's text or any other
        text). The finals that change — the picked one and the ones the
        re-estimate decides — arrive as "normalized" events. Returns their number."""
        if self._handle is None:
            raise RuntimeError("engine is closed")
        if getattr(self._lib, "asr_engine_choose_homophone", None) is None:
            raise RuntimeError("asr_engine_choose_homophone: the native library is too old")
        with self._lock:
            n = self._lib.asr_engine_choose_homophone(self._handle, int(choice_id), str(text).encode("utf-8"))
            self._check(-1 if n < 0 else 0, "choose_homophone")
        return int(n)

    def hotwords(self) -> dict[str, Any]:
        """{terms, rejected, active, pending, dictionary}."""
        if self._handle is None or getattr(self._lib, "asr_engine_hotwords_json", None) is None:
            return {}
        text = self._read_text(self._lib.asr_engine_hotwords_json)
        try:
            return dict(json.loads(text)) if text else {}
        except json.JSONDecodeError:
            return {}

    def suggest_labels(self, k: int = 3) -> list[dict[str, Any]]:
        if self._handle is None:
            return []
        text = self._read_text(self._lib.asr_engine_voiceprint_suggest, int(k))
        if not text:
            return []
        try:
            rows = json.loads(text)
        except json.JSONDecodeError:
            return []
        return list(rows) if isinstance(rows, list) else []

    def enroll_speaker(
        self,
        pcm: Any,
        speaker_id: str,
        display_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """Pre-enroll from mono PCM (C ABI ``asr_engine_enroll_speaker``)."""
        if self._handle is None:
            raise RuntimeError("engine is closed")
        samples = np.ascontiguousarray(
            np.asarray(pcm, dtype=np.float32).reshape(-1)
        )
        if samples.size == 0:
            raise RuntimeError("enroll requires pcm")
        name = (display_name or "").encode("utf-8")
        with self._lock:
            n = self._lib.asr_engine_enroll_speaker(
                self._handle,
                samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(samples.size),
                str(speaker_id).encode("utf-8"),
                name if display_name else None,
            )
            self._check(-1 if n < 0 else 0, "enroll_speaker")
        return {
            "samples": int(n),
            "speaker_id": str(speaker_id),
            "display_name": display_name or speaker_id,
        }

    def save_voiceprint(self, path: Optional[str] = None) -> str:
        if self._handle is None:
            raise RuntimeError("engine is closed")
        dest = (path or "").encode("utf-8")
        self._check(
            self._lib.asr_engine_voiceprint_save(self._handle, dest if path else None),
            "voiceprint_save",
        )
        return path or str(getattr(self.config, "voiceprint_store", "") or "")

    def delete_voiceprint(self, speaker_id: str) -> None:
        """Erase one enrolled speaker from the store and rewrite the (encrypted) file."""
        if self._handle is None:
            raise RuntimeError("engine is closed")
        if getattr(self._lib, "asr_engine_voiceprint_delete", None) is None:
            raise RuntimeError("asr_engine_voiceprint_delete: the native library is too old")
        self._check(self._lib.asr_engine_voiceprint_delete(self._handle, str(speaker_id).encode("utf-8")),
                    "voiceprint_delete")

    # ---- storage (docs/STORAGE.md) -------------------------------------
    # A relative path is under the user data folder (option user_dir, env
    # SHERPA_EMBED_ASR_USER_DIR, else the platform's). A passphrase seals the
    # file so that it opens anywhere with it; without one, files that are
    # sealed open only for this user on this machine.

    def export_settings(self, path: str | os.PathLike, flags: int = 0, passphrase: str | None = None) -> None:
        """Write the SEASET01 settings pack (dictionary, live terms, homophone picks,
        speaker names, voiceprints, options; ``flags`` 0 = all; docs/SETTINGS_PACK.md).
        Sealed when it holds voiceprints or ``passphrase`` is given."""
        self._storage("asr_engine_export_settings", path, flags, passphrase)

    def import_settings(self, path: str | os.PathLike, flags: int = 0, passphrase: str | None = None) -> None:
        """Apply a SEASET01 settings pack to this engine (everything is validated first)."""
        self._storage("asr_engine_import_settings", path, flags, passphrase)

    def export_session(self, path: str | os.PathLike, flags: int = 0, passphrase: str | None = None) -> None:
        """Save the transcription so far (SEASES01: transcript, speakers with their voice
        features, recorded audio with ``session_audio``, text settings); always sealed."""
        self._storage("asr_engine_export_session", path, flags, passphrase)

    def import_session(self, path: str | os.PathLike, flags: int = 0, passphrase: str | None = None) -> None:
        """Replace this engine's session with a saved one (no stream open); the next audio continues it."""
        self._storage("asr_engine_import_session", path, flags, passphrase)

    def save_session_audio(self, path: str | os.PathLike) -> None:
        """The recorded session audio (``session_audio``) as one 16 kHz mono WAV."""
        fn = self._storage_fn("asr_engine_save_session_audio")
        self._check(fn(self._handle, os.fspath(path).encode("utf-8")), "save_session_audio")

    def user_dir(self) -> str:
        """The user data folder this engine resolves relative paths under."""
        configured = ""
        for part in getattr(self, "_native_options", "").split(";"):
            key, _, value = part.partition("=")
            if key.strip() == "user_dir":
                configured = value.strip()
        return native_user_dir(configured, getattr(self, "_lib", None))

    def _storage_fn(self, name: str):
        if self._handle is None:
            raise RuntimeError("engine is closed")
        fn = getattr(self._lib, name, None)
        if fn is None:
            raise RuntimeError(f"{name}: the native library is too old")
        return fn

    def _storage(self, name: str, path: str | os.PathLike, flags: int, passphrase: str | None) -> None:
        # the library takes UTF-8 paths on every platform (FsPath)
        dest = os.fspath(path).encode("utf-8")
        if name.endswith("_settings") and passphrase is None and not hasattr(self._lib, name + "_ex"):
            fn = self._storage_fn(name)  # an older library: no passphrase
            self._check(fn(self._handle, dest, int(flags)), name.replace("asr_engine_", ""))
            return
        fn = self._storage_fn(name + "_ex" if name.endswith("_settings") else name)
        secret = None if passphrase is None else str(passphrase).encode("utf-8")
        self._check(fn(self._handle, dest, int(flags), secret), name.replace("asr_engine_", ""))

    def voiceprint_profiles(self) -> list[dict[str, Any]]:
        if self._handle is None:
            return []
        text = self._read_text(self._lib.asr_engine_voiceprint_profiles)
        if not text:
            return []
        try:
            rows = json.loads(text)
        except json.JSONDecodeError:
            return []
        return list(rows) if isinstance(rows, list) else []

    def relabel_speakers(self, num_speakers: int = 0) -> list[dict]:
        if self._handle is None:
            return []
        with self._lock:
            before = len(self._relabel)
            n = self._lib.asr_engine_relabel_speakers(self._handle, int(num_speakers or 0))  # events, -1 = error
            self._check(-1 if n < 0 else 0, "relabel")
            return self._relabel[before:]

    def export(self, fmt: str = "json") -> str:
        """Transcript of the session (json / srt / vtt / txt; C++ transcript)."""
        text = self._read_text(self._lib.asr_engine_export, fmt.encode())
        if text is None:
            raise ValueError(f"export: unknown format {fmt!r}")
        return text

    def close(self) -> None:
        """Destroy the engine; queued finals are still emitted first
        (parallel_workers != 1). At interpreter exit (``__del__``) the
        callback is cleared first: the worker thread could not take the GIL
        any more, and destroy waits for it."""
        with self._lock:
            if self._handle is not None:
                # Drop the callback first so destroy does not wait on a
                # worker that needs the GIL / host lock (file hang + 終了).
                try:
                    self._lib.asr_engine_set_callback(
                        self._handle, _CALLBACK(), None
                    )
                except Exception:  # noqa: BLE001
                    pass
                self._lib.asr_engine_destroy(self._handle)
                self._handle = None
            self.diarizer = None

    def __del__(self) -> None:  # noqa: D105
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    def _emit(self, ev: dict) -> None:
        cb = self.on_event
        if cb is not None:
            cb(ev)

    def _flush_pending(self) -> None:
        with self._ev_lock:
            pending, self._pending = self._pending, []
            for ev in pending:
                self._emit(ev)

    def _on_native_event(self, ptr, _user) -> None:  # noqa: ANN001
        try:
            with self._ev_lock:
                self._handle_event(ptr.contents)
        except BaseException as exc:  # noqa: BLE001 — never unwind into C
            if self._error is None:
                self._error = exc

    def _handle_event(self, e: _AsrEvent) -> None:
        kind = EVENT_NAMES.get(int(e.type), "unknown")
        if kind == "overlap" and self._pending:
            f = self._pending[0]
            f["overlap_ranges"].append([e.t0_sec, e.t1_sec])
            f["overlap_speakers"].append(_s(e.spk_id) or None)
        elif kind not in ("llm_context", "speaker"):
            self._flush_pending()
        dia = self.diarizer is not None
        if kind == "final":
            raw = _s(e.raw_text)
            sample = self.metrics.add(audio_sec=e.audio_sec, wall_sec=e.wall_sec, text=_s(e.text), is_final=True)
            ev = {
                "type": "final", "text": _s(e.text), "raw_text": raw, "t0": e.t0_sec, "t1": e.t1_sec,
                "t0_unix": e.t0_unix, "t1_unix": e.t1_unix,
                "speech_t0": e.speech_t0_sec, "speech_t1": e.speech_t1_sec, "rtf": sample.rtf,
                "audio_sec": e.audio_sec, "wall_sec": e.wall_sec, "provider_used": self.provider_used,
                "chars": self._chars(raw, e),
            }
            if e.language and _s(e.language) != "ja":  # another language's model decoded it (docs/MULTILINGUAL.md)
                ev["language"] = _s(e.language)
            if getattr(self, "_multi", False):
                ev["channel"] = int(e.channel)
                if not dia and _s(e.spk_id):  # input_mode=separate: the speaker is the channel
                    ev.update(speaker=_s(e.spk_id), spk_id=_s(e.spk_id))
                    if _s(e.speaker_name):  # a name the user gave (rename_speaker)
                        ev["speaker_name"] = _s(e.speaker_name)
            if dia:
                spk = _s(e.spk_id) or None
                ev.update(speaker=spk, spk_id=spk, overlapped=bool(e.overlapped), overlap_ranges=[],
                          overlap_speakers=[], backchannel=bool(e.backchannel))
                if _s(e.speaker_name):  # a voiceprint name or one the user gave (rename_speaker)
                    ev["speaker_name"] = _s(e.speaker_name)
                status = _s(e.speaker_status)
                if status:
                    ev["speaker_status"] = status
                    ev["speaker_assignment"] = _s(e.speaker_assignment) or None
                    ev["speaker_name"] = _s(e.speaker_name) or None
                    ev["speaker_confidence"] = float(e.speaker_confidence)
                    cands = _s(e.speaker_candidates)
                    if cands:
                        try:
                            ev["speaker_candidates"] = json.loads(cands)
                        except json.JSONDecodeError:
                            ev["speaker_candidates"] = cands
            if dia or self.config.llm_context:
                self._pending = [ev]  # llm_context / speaker / overlap events follow
            else:
                self._emit(ev)
        elif kind == "correction":
            # option correction_suggest (C++ only, docs/LFM_CORRECTION.md):
            # applied = decided by the library, else a suggestion for the user
            opts = _s(e.correction_options)
            self._emit({"type": "correction", "id": int(e.turn_index), "text": _s(e.text),
                        "original": _s(e.raw_text), "applied": bool(e.correction_applied),
                        "prob": float(e.correction_prob), "options": json.loads(opts) if opts else [],
                        "t0_unix": e.t0_unix, "t1_unix": e.t1_unix})
        elif kind == "normalized":
            # 正文化 of a final (C++ only, docs/SEIBUNKA.md)
            edits = _s(e.correction_options)
            self._emit({"type": "normalized", "id": int(e.turn_index), "text": _s(e.text),
                        "original": _s(e.raw_text), "edits": json.loads(edits) if edits else {},
                        # homophone choices of this final: [原価/喧嘩/other] (docs/HOMOPHONE.md)
                        "choices": (json.loads(edits) if edits else {}).get("choices", []),
                        "t0_unix": e.t0_unix, "t1_unix": e.t1_unix})
        elif kind == "llm_context":
            rec = json.loads(_s(e.text))
            if rec.get("type") == "llm_update":  # schema /2: a later change to an earlier final
                self._emit(rec)
                return
            if self._llm_reading is not None and rec.get("raw_text"):
                try:
                    rec["reading"] = self._llm_reading(rec["raw_text"])
                except Exception:  # noqa: BLE001 — optional enrichment
                    rec["reading"] = None
            if self._pending and self._pending[0]["type"] == "final":
                self._pending[0]["id"] = rec["id"]
                self._pending.append(rec)
            else:
                self._emit(rec)
        elif kind == "partial":
            sample = self.metrics.add(audio_sec=e.audio_sec, wall_sec=e.wall_sec, text=_s(e.text), is_final=False)
            self.metrics.partial_wall_sec += float(e.wall_sec)
            self.metrics.partial_calls += 1
            pe = {"type": "partial", "text": _s(e.text), "t0": e.t0_sec, "t1": e.t1_sec,
                  "t0_unix": e.t0_unix, "t1_unix": e.t1_unix, "rtf": sample.rtf,
                  "audio_sec": e.audio_sec, "wall_sec": e.wall_sec, "provider_used": self.provider_used}
            if e.language and _s(e.language) != "ja":  # following the last final's language
                pe["language"] = _s(e.language)
            if getattr(self, "_multi", False):
                pe["channel"] = int(e.channel)
                if _s(e.spk_id):
                    pe["speaker"] = _s(e.spk_id)
            self._emit(pe)
        elif kind == "speaker":
            spk = _s(e.spk_id) or None
            sev = {"type": "speaker", "spk_id": spk, "speaker": spk, "text": _s(e.text), "t0": e.t0_sec,
                   "t1": e.t1_sec, "speaker_count": int(e.speaker_count), "overlapped": bool(e.overlapped),
                   "backchannel": bool(e.backchannel)}
            if self._pending:
                self._pending.append(sev)
            else:
                self._emit(sev)
        elif kind == "overlap":
            spk = _s(e.spk_id) or None
            oev = {"type": "overlap", "spk_id": spk, "speaker": spk, "primary": _s(e.other_spk_id) or None,
                   "t0": e.t0_sec, "t1": e.t1_sec, "backchannel": bool(e.backchannel)}
            if self._pending:
                self._pending.append(oev)
            else:
                self._emit(oev)
        elif kind == "turn":
            spk = _s(e.spk_id) or None
            turn = {"start": e.t0_sec, "end": e.t1_sec, "text": _s(e.raw_text), "speaker": spk,
                    "overlapped": bool(e.overlapped), "backchannel": bool(e.backchannel)}
            self._emit({"type": "turn", "kind": _s(e.text), "index": int(e.turn_index), "turn": turn,
                        "spk_id": spk, "t0": e.t0_sec, "t1": e.t1_sec, "text": turn["text"],
                        "backchannel": turn["backchannel"]})
        elif kind == "relabel":
            seg = {"t0": e.t0_sec, "t1": e.t1_sec, "from": _s(e.other_spk_id), "to": _s(e.spk_id)}
            name = _s(getattr(e, "speaker_name", None))
            if name:
                seg["name"] = name
            batch = self._relabel_batch = getattr(self, "_relabel_batch", [])
            batch.append(seg)
            if int(e.turn_index) >= int(e.speaker_count) - 1:
                self._relabel_batch = []
                self._relabel.extend(batch)
                # kind: "live" (automatic, during the meeting), "final" (end),
                # "user" (merge / move / rename by the user)
                self._emit({"type": "speaker_relabel", "segments": batch,
                            "changed": sum(1 for x in batch if x["from"] != x["to"]),
                            "final": _s(e.text) == "final", "kind": _s(e.text) or "live",
                            "names": {x["to"]: x["name"] for x in batch if x.get("name")}})
        elif kind == "metrics":
            ev = {"type": "metrics", "text": _s(e.text)}
            if e.raw_text:
                ev["warning"] = _s(e.raw_text)
            ev.update(rtf=e.rtf, audio_sec=e.audio_sec, wall_sec=e.wall_sec)
            if ev["text"] != "engine_ready":  # emitted by init() with more fields
                self._emit(ev)
        elif kind == "polished":
            self._emit({"type": "polished", "text": _s(e.text), "t0": e.t0_sec, "t1": e.t1_sec})
        elif kind == "error":
            self._emit({"type": "metrics", "text": "native_error", "warning": _s(e.text)})

    @staticmethod
    def _chars(raw: str, e: _AsrEvent) -> list[dict]:
        n = int(e.char_count)
        if n <= 0 or not e.char_times:
            return []
        from .punct_model import _STRIP

        chars = [c for c in raw if c not in _STRIP and not c.isspace()]
        if len(chars) != n:
            return []
        return [{"c": c, "t": float(e.char_times[i])} for i, c in enumerate(chars)]
