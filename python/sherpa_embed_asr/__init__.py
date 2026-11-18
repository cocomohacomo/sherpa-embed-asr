"""Python measurement harness for sherpa-embed-asr (not the product API)."""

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
from .transcript import TranscriptStore

__version__ = "0.15.0"

__all__ = [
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
    "__version__",
]
