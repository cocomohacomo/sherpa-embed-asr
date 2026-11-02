"""Pin this repo's suite embed; drop editable whisper-suite from the path.

``D:\\DX\\whisper-suite\\src`` is often on the developer PYTHONPATH / .pth.
Without isolation, ``import whisper_diarization_suite`` resolves to Suite's
Whisper UI (WDS branding, OpenVINO GPU checks) instead of sherpa-embed-asr.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_BENCH = _ROOT / "benchmark"
_PY = _ROOT / "python"

sys.path[:] = [
    p for p in sys.path if "whisper-suite" not in p.replace("\\", "/")
]
for _p in (_BENCH, _PY, _ROOT):
    text = str(_p)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)

for _name in list(sys.modules):
    if _name == "whisper_diarization_suite" or _name.startswith(
        "whisper_diarization_suite."
    ):
        _mod = sys.modules.get(_name)
        _origin = getattr(_mod, "__file__", "") or ""
        if "whisper-suite" in _origin.replace("\\", "/"):
            del sys.modules[_name]

os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))
