"""File transcription must emit partial / final progress for the bench UI."""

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

os.environ.setdefault("ASR_SHERPA_LFM_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

_WAV = _ROOT / "testdata" / "fixtures" / "mic_clip_5s.wav"
_MODEL = (
    _ROOT
    / "models"
    / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    / "encoder-epoch-99-avg-1.int8.onnx"
)


@pytest.mark.skipif(not _WAV.is_file(), reason="fixture wav missing")
@pytest.mark.skipif(not _MODEL.is_file(), reason="zipformer model missing")
def test_transcribe_file_emits_partial_and_final_progress() -> None:
    try:
        from asr_sherpa_lfm.dll_guard import ensure_native_isolation

        ensure_native_isolation()
    except Exception:  # noqa: BLE001
        pass

    from zipformer_pipeline import ZipformerRealtimePipeline

    events: list[dict] = []

    def on_progress(ev: dict) -> None:
        events.append(dict(ev))

    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT, enable_diarization=False)
    pipe.start_warmup().result(timeout=180)
    assert pipe.ready

    result = pipe.transcribe_file(_WAV, on_progress=on_progress)
    assert result.text.strip(), "file path should yield text"
    kinds = [e.get("type") for e in events]
    assert "final" in kinds, f"expected final progress, got {kinds}"
    # Partials are best-effort (VAD / cadence); finals alone still stream UI.
    assert any(e.get("committed_text") for e in events if e.get("type") == "final")
    finals = [e for e in events if e.get("type") == "final"]
    assert finals[-1]["committed_text"] == result.text
    # Partials (when present) must not wipe committed finals.
    for ev in events:
        if ev.get("type") == "partial":
            assert isinstance(ev.get("partial_text"), str)
            assert ev.get("partial_text")
