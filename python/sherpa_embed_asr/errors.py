"""Exception hierarchy + diagnostics (suite ``SuiteError`` / ``Diagnostic``).

Every library error derives from :class:`SherpaEmbedAsrError`; ``retryable`` says
whether retrying can help (capture glitches yes, missing models no).
Each also subclasses the builtin it replaces, so existing ``except
FileNotFoundError`` / ``RuntimeError`` handlers keep working.

Non-fatal problems are :class:`Diagnostic` records (``code``, ``message``,
``source``) collected on the engine and delivered to ``on_diagnostic``;
they are also emitted as ``{"type": "metrics", "text": code, ...}``
events (unchanged wire format).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time


class SherpaEmbedAsrError(Exception):
    retryable: bool = False


class ModelNotReadyError(SherpaEmbedAsrError, FileNotFoundError):
    """Model file or dependency missing / unreadable (setup problem)."""


class ModelLoadError(SherpaEmbedAsrError, RuntimeError):
    """Model present but its runtime session could not be created."""


class AudioFormatError(SherpaEmbedAsrError, ValueError):
    """Input audio is not 16-bit / mono-convertible / right rate."""


class InferenceError(SherpaEmbedAsrError, RuntimeError):
    """Model loaded but inference failed."""


class SessionStateError(SherpaEmbedAsrError, RuntimeError):
    """API misuse (e.g. starting a running session)."""


class CaptureError(SherpaEmbedAsrError, OSError):
    """Audio device could not be opened / was lost."""

    retryable = True


# Known diagnostic codes (non-fatal; transcription continues).
DIAGNOSTIC_CODES = {
    "asr_decode_failed": "ASR decode raised; piece emitted with empty text",
    "diarization_failed": "speaker assignment failed; speaker=None",
    "segmentation_missing": "segmentation model missing; overlap/aizuchi off",
    "community1_disabled": "community-1 refused (ORT DLL clash) → embedding",
    "community1_models_missing": "community-1 ONNX missing → embedding",
    "dictionary_failed": "term dictionary unreadable; raw text kept",
    "relabel_failed": "session speaker re-labeling failed; live labels kept",
    "audio_lost": "spill impossible; silence placeholder inserted",
    "load_shedding": "backlog high; partial decodes paused",
    "load_restored": "backlog drained; partial decodes resumed",
    "journal_failed": "journal unwritable; journaling stopped",
    "record_failed": "recording unwritable; recording stopped",
    "session_failed": "worker raised; see StreamingSession.stop()",
    "capture_disconnected": "audio device lost; reconnecting",
    "capture_reconnected": "audio device restored",
    "callback_failed": "user callback raised; ignored",
}


@dataclass
class Diagnostic:
    code: str
    message: str
    source: str = "engine"
    time: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "source": self.source, "time": self.time}
