"""Silero VAD + JA Zipformer simulate-streaming (Python measurement path).

The engine is split by concern; this package re-exports the public names
(and the private ones tests use) so ``from sherpa_embed_asr.pipeline
import …`` keeps working:

* :mod:`.config`  — :class:`AsrHarnessConfig`, provider strings, diarizer choice
* :mod:`.ring`    — :class:`PcmRing` (absolute-time PCM ring)
* :mod:`.engine`  — :class:`SimulateStreamingAsr` (VAD, partials, flush)
* :mod:`.decode`  — recognizer calls (lead pad, short-noise filter)
* :mod:`.stages`  — utterance job stages (diarize → decode → emit)
* :mod:`.jobs`    — job records + the parallel finalizer back-end
* :mod:`.commit`  — early / turn / sentence commits (latency)
* :mod:`.text`    — dictionary, hotwords, punctuation, numerals
"""

from __future__ import annotations

from .config import (
    AsrHarnessConfig,
    _coerce,
    build_diarizer,
    provider_base,
    resolve_provider_string,
)
from .engine import EventCallback, SimulateStreamingAsr
from .jobs import _JobPiece, _ParallelFinalizer, _UtteranceJob
from .ring import PcmRing
from .text import _char_stamps, load_token_chars

__all__ = [
    "AsrHarnessConfig",
    "EventCallback",
    "PcmRing",
    "SimulateStreamingAsr",
    "build_diarizer",
    "load_token_chars",
    "provider_base",
    "resolve_provider_string",
]
