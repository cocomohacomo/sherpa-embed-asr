"""Pin the sherpa-onnx wheel's onnxruntime before pytest imports tests.

Windows keeps the first ``onnxruntime.dll`` in the process. Test modules
load the C++ library, whose dependency search finds the older ORT next to
``SHERPA_ONNX_ROOT`` (API 1 and 24). A later ``import sherpa_onnx`` (the
wheel needs API 28) then fails inside ``VoiceActivityDetector``.

Loaded by file path so ``sherpa_embed_asr/__init__.py`` does not run during
collection. ``unittest discover`` does not load this file; ``load_library``
pins before it adds ``SHERPA_ONNX_ROOT`` to the DLL search path.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_GUARD = Path(__file__).resolve().parents[1] / "sherpa_embed_asr" / "dll_guard.py"
_spec = importlib.util.spec_from_file_location("_sea_dll_guard_conftest", _GUARD)
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _mod.ensure_native_isolation()
