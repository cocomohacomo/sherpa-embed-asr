"""sherpa-embed-asr for Python.

Start here (docs/PYTHON_API.md)::

    from sherpa_embed_asr import Transcriber
    with Transcriber(diarization=True) as asr:
        print(asr.transcribe("meeting.wav").to_text())

:class:`Transcriber` / :func:`transcribe` are the simple API; the rest
(``NativeStreamingAsr``, the evaluation harness …) is the lower level."""

from .api import Event, Resampler, Segment, Transcriber, Transcript, load_audio, transcribe

from .cer import EditOps, character_error_ops, character_error_rate, normalize_for_cer
from .diarization import DiarizationConfig, OnlineSpeakerClusterer, SpeakerPiece
from .events import (
    MergedTurn,
    SpeakerTurnMerger,
    TranscriptSegment,
    TurnEvent,
    TurnOptions,
    merge_speaker_turns,
)
from .metrics import RtfAccumulator, rss_bytes
from .pipeline import AsrHarnessConfig, PcmRing, SimulateStreamingAsr, build_diarizer

from .errors import SherpaEmbedAsrError, Diagnostic, ModelNotReadyError
from .journal import Journal, recover_segments
from .install_root import discover_install_root, validate_bundle
from .live import LiveTranscriber
from .recorder import AudioRecorder
from .session import PushResult, SessionStatus, StreamingSession
from .textpost import TermDictionary, punctuate_rule
from .voiceprint_db import VoiceprintDb
from .transcript import TranscriptStore

__version__ = "0.20.0"  # = the library (CMakeLists.txt, pyproject.toml)

__all__ = [
    "Transcriber",
    "Transcript",
    "Segment",
    "Event",
    "Resampler",
    "load_audio",
    "transcribe",
    "SimulateStreamingAsr",
    "AsrHarnessConfig",
    "RtfAccumulator",
    "rss_bytes",
    "normalize_for_cer",
    "character_error_rate",
    "character_error_ops",
    "EditOps",
    "OnlineSpeakerClusterer",
    "DiarizationConfig",
    "SpeakerPiece",
    "PcmRing",
    "build_diarizer",
    "TurnEvent",
    "TranscriptSegment",
    "SpeakerTurnMerger",
    "MergedTurn",
    "TurnOptions",
    "merge_speaker_turns",
    "StreamingSession",
    "LiveTranscriber",
    "discover_install_root",
    "validate_bundle",
    "AudioRecorder",
    "Journal",
    "recover_segments",
    "SherpaEmbedAsrError",
    "ModelNotReadyError",
    "Diagnostic",
    "TermDictionary",
    "TranscriptStore",
    "punctuate_rule",
    "PushResult",
    "SessionStatus",
    "VoiceprintDb",
    "__version__",
]
