"""The C ABI from Python: the structs, finding and loading the library, and
the ctypes signatures of every ``asr_*`` call (include/sherpa_embed_asr/asr_c_api.h).

:mod:`sherpa_embed_asr.native_engine` (the engine wrapper) and
:mod:`sherpa_embed_asr.storage` (sealed files) use the library loaded here;
one CDLL per path, wired once.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Optional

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
        ("lost_head_sec", ctypes.c_double),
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


_VC_RUNTIME = ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def _vc_runtime_present(path: Path) -> bool:
    """The VC++ runtime onnxruntime.dll links against: next to the library or installed."""
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for d in [Path(path).parent, system32]:
        if all((d / name).is_file() for name in _VC_RUNTIME):
            return True
    return False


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
# os.add_dll_directory returns a handle whose lifetime controls the Windows
# DLL search path. Retain each handle for as long as this module is loaded.
_DLL_DIR_HANDLES: dict[str, dict[str, object]] = {}


def load_library(path: Path) -> ctypes.CDLL:
    key = str(Path(path).resolve())
    with _LIB_LOCK:
        if key in _LIBS:
            return _LIBS[key]
        if WINDOWS:
            # First onnxruntime.dll in the process wins. The C++ library's
            # search path includes SHERPA_ONNX_ROOT, whose ORT may be older
            # (API 1 and 24) than the sherpa-onnx wheel (API 28). Pin the
            # wheel before add_dll_directory / LoadLibrary.
            try:
                from .dll_guard import ensure_native_isolation

                ensure_native_isolation()
            except Exception:  # noqa: BLE001 — a missing wheel must not block the C++ library
                pass
            handles = _DLL_DIR_HANDLES.setdefault(key, {})
            for d in dll_dirs(Path(path)):
                directory = str(d)
                if directory not in handles:
                    # Keep the handle alive: dropping it removes the directory
                    # from the process DLL search path, even while loading.
                    handles[directory] = os.add_dll_directory(directory)
        try:
            lib = ctypes.CDLL(key)
        except OSError as exc:
            from .errors import ModelNotReadyError

            dirs = ", ".join(str(d) for d in dll_dirs(Path(path))) or "-"
            hint = ""
            if WINDOWS and not _vc_runtime_present(Path(path)):
                hint = (" The Microsoft Visual C++ Redistributable (x64) that onnxruntime.dll needs is missing:"
                        " install it from https://aka.ms/vs/17/release/vc_redist.x64.exe")
            raise ModelNotReadyError(
                f"{key}: cannot load ({exc}). Its sherpa-onnx / onnxruntime DLLs are looked up in: {dirs} "
                f"(set SHERPA_ONNX_ROOT or SHERPA_EMBED_ASR_DLL_DIRS).{hint}"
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
        if hasattr(lib, "asr_engine_voiceprint_reload"):
            lib.asr_engine_voiceprint_reload.argtypes = [ctypes.c_void_p]
            lib.asr_engine_voiceprint_reload.restype = ctypes.c_int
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
        if hasattr(lib, "asr_audio_decode_file"):  # audio files (audio_io.decode_audio)
            outs = [ctypes.POINTER(ctypes.POINTER(ctypes.c_float)), ctypes.POINTER(ctypes.c_int64),
                    ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.c_char_p, ctypes.c_int32,
                    ctypes.c_char_p, ctypes.c_int32]
            lib.asr_audio_decode_file.argtypes = [ctypes.c_char_p] + outs
            lib.asr_audio_decode_file.restype = ctypes.c_int
            lib.asr_audio_decode_memory.argtypes = [ctypes.c_void_p, ctypes.c_int64] + outs
            lib.asr_audio_decode_memory.restype = ctypes.c_int
            lib.asr_buffer_free.argtypes = [ctypes.c_void_p]
            lib.asr_buffer_free.restype = None
        if hasattr(lib, "asr_audio_reader_open"):  # audio files block by block (audio_io.AudioReader)
            i32p, i64p = ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64)
            lib.asr_audio_reader_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), i32p, i32p, i64p,
                                                  ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]
            lib.asr_audio_reader_open.restype = ctypes.c_int
            lib.asr_audio_reader_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, i64p,
                                                  ctypes.c_char_p, ctypes.c_int32]
            lib.asr_audio_reader_read.restype = ctypes.c_int
            lib.asr_audio_reader_status.argtypes = [ctypes.c_void_p, i32p, i64p, i64p]
            lib.asr_audio_reader_status.restype = ctypes.c_int
            lib.asr_audio_reader_close.argtypes = [ctypes.c_void_p]
            lib.asr_audio_reader_close.restype = None
        if hasattr(lib, "asr_engine_last_error_code"):  # AsrErrorCode (asr_c_api.h)
            lib.asr_engine_last_error_code.argtypes = [ctypes.c_void_p]
            lib.asr_engine_last_error_code.restype = ctypes.c_int32
            lib.asr_error_name.argtypes = [ctypes.c_int32]
            lib.asr_error_name.restype = ctypes.c_char_p
        if hasattr(lib, "asr_file_seal"):  # sealed host files (docs/STORAGE.md)
            lib.asr_seal_available.restype = ctypes.c_int
            lib.asr_file_seal.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64,
                                          ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
            lib.asr_file_seal.restype = ctypes.c_int
            lib.asr_file_unseal.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                                            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64),
                                            ctypes.c_char_p, ctypes.c_int32]
            lib.asr_file_unseal.restype = ctypes.c_int
            lib.asr_buffer_free.argtypes = [ctypes.c_void_p]
            lib.asr_buffer_free.restype = None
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
