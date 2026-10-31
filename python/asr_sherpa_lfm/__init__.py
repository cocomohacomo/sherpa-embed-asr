"""Python measurement harness for asr-sherpa-lfm (not the product API)."""

from .cer import EditOps, character_error_ops, character_error_rate, normalize_for_cer
from .diarization import DiarizationConfig, OnlineSpeakerClusterer, SpeakerPiece
from .events import SpeakerTurnMerger, TranscriptSegment, TurnEvent
from .metrics import RtfAccumulator, rss_bytes
from .pipeline import AsrHarnessConfig, PcmRing, SimulateStreamingAsr, build_diarizer

__version__ = "0.5.0"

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
    "__version__",
]
