"""Install-root detection for distro folders."""

from __future__ import annotations

import os
from pathlib import Path


def install_root() -> Path:
    env = os.environ.get("SHERPA_EMBED_ASR_ROOT") or os.environ.get("WDS_INSTALL_ROOT")
    if env:
        return Path(env).resolve()
    # benchmark/whisper_diarization_suite/paths.py → repo or distro root
    here = Path(__file__).resolve()
    # .../benchmark/whisper_diarization_suite/paths.py
    cand = here.parents[2]
    if (cand / "configs").is_dir() or (cand / "models").is_dir():
        return cand
    return Path.cwd()
