"""Vendored pyannote community-1 ONNX diarization (suite algorithm port).

Requires opt-in model fetch (``ASR_FETCH_COMMUNITY1=1``). License: CC BY 4.0
for models; inference code ported from whisper-diarization-suite (MIT).
"""

from __future__ import annotations

from .batch import (
    Community1BatchResult,
    diarize_pcm_community1,
    diarize_wav_community1,
)
from .labeler import Community1OnlineLabeler
from .models import (
    Community1ModelError,
    default_model_dir,
    fetch_community1_models,
    models_ready,
)
from .streaming import Community1Config, PyannoteStreamingDiarizer, SpeakerTurn

__all__ = [
    "Community1BatchResult",
    "Community1Config",
    "Community1ModelError",
    "Community1OnlineLabeler",
    "PyannoteStreamingDiarizer",
    "SpeakerTurn",
    "default_model_dir",
    "diarize_pcm_community1",
    "diarize_wav_community1",
    "fetch_community1_models",
    "models_ready",
]
