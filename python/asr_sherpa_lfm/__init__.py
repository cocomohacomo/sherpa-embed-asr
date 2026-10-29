"""Python measurement harness for asr-sherpa-lfm (not the product API)."""

from .cer import EditOps, character_error_ops, character_error_rate, normalize_for_cer
from .diarization import DiarizationConfig, OnlineSpeakerClusterer
from .events import SpeakerTurnMerger, TranscriptSegment, TurnEvent
from .metrics import RtfAccumulator, rss_bytes
from .pipeline import AsrHarnessConfig, SimulateStreamingAsr

__version__ = "0.2.0-phase2"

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
    "TurnEvent",
    "TranscriptSegment",
    "SpeakerTurnMerger",
    "__version__",
]
