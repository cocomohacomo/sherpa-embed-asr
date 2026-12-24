"""Phase 7: diarization ON attaches speaker labels on file finals."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_BENCH = _ROOT / "benchmark"
_PY = _ROOT / "python"
sys.path[:] = [
    p
    for p in sys.path
    if "whisper-suite" not in p.replace("\\", "/")
]
for _p in (_BENCH, _PY, _ROOT):
    text = str(_p)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)

os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

_WAV = _ROOT / "testdata" / "fixtures" / "multi_spk_synth_16k.wav"
_FALLBACK = _ROOT / "testdata" / "fixtures" / "ja_synth_5s.wav"


@pytest.mark.skipif(
    not (_WAV.is_file() or _FALLBACK.is_file()),
    reason="fixture wav missing",
)
def test_file_path_emits_speaker_when_diarization_on() -> None:
    try:
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

        ensure_native_isolation()
    except Exception:  # noqa: BLE001
        pass

    from zipformer_pipeline import ZipformerRealtimePipeline

    wav = _WAV if _WAV.is_file() else _FALLBACK
    pipe = ZipformerRealtimePipeline(
        device="CPU", root=_ROOT, enable_diarization=True
    )
    pipe.start_warmup().result(timeout=180)
    assert pipe.ready
    assert pipe.streaming_engine is not None
    assert pipe.streaming_engine.diarizer is not None

    result = pipe.transcribe_file(wav)
    assert result.segments, "expected at least one final segment"
    labeled = [s for s in result.segments if s.speaker]
    assert labeled, "diarization ON must set TranscriptSegment.speaker"
    for seg in labeled:
        assert str(seg.speaker).startswith("spk_"), seg.speaker


@pytest.mark.skipif(not _FALLBACK.is_file(), reason="fixture wav missing")
def test_default_off_keeps_asr_only() -> None:
    try:
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

        ensure_native_isolation()
    except Exception:  # noqa: BLE001
        pass

    from zipformer_pipeline import ZipformerRealtimePipeline

    # Explicit OFF — ignore ambient ASR_ENABLE_DIARIZATION if set in shell.
    pipe = ZipformerRealtimePipeline(
        device="CPU", root=_ROOT, enable_diarization=False
    )
    pipe.start_warmup().result(timeout=180)
    assert pipe.ready
    assert pipe.streaming_engine is not None
    assert pipe.streaming_engine.diarizer is None
    result = pipe.transcribe_file(_FALLBACK)
    assert result.text.strip(), "ASR-only path must still produce text"
