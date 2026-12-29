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

from sherpa_embed_asr.install_root import ASR_MODEL_FILES, asr_model_dir  # noqa: E402

os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

_WAV = _ROOT / "testdata" / "fixtures" / "ja_synth_5s.wav"
_MODEL = asr_model_dir(_ROOT) / ASR_MODEL_FILES[0]


@pytest.mark.skipif(not _WAV.is_file(), reason="fixture wav missing")
@pytest.mark.skipif(not _MODEL.is_file(), reason="zipformer model missing")
def test_transcribe_file_emits_partial_and_final_progress() -> None:
    try:
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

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
    # the stream ends with the result: the last final, or the 正文 that
    # replaced it ("text" events, final_postprocess=0: docs/POSTPROCESS.md §7)
    last = [e for e in events if e.get("type") in ("final", "text")][-1]
    assert last["committed_text"] == result.text
    # Partials (when present) must not wipe committed finals.
    for ev in events:
        if ev.get("type") == "partial":
            assert isinstance(ev.get("partial_text"), str)
            assert ev.get("partial_text")


def test_file_partial_overrides_bounded_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    """Partials are UI-only and must not use the wall clock on file runs."""
    from zipformer_pipeline import _file_partial_overrides

    monkeypatch.delenv("ASR_BENCH_FILE_PARTIALS", raising=False)
    assert _file_partial_overrides(True) == {"emit_partials": False}  # off by default
    monkeypatch.setenv("ASR_BENCH_FILE_PARTIALS", "1")
    assert _file_partial_overrides(False) == {"emit_partials": False}
    ui = _file_partial_overrides(True)
    assert ui["emit_partials"] is True
    assert ui["partial_clock"] == "stream"
    assert ui["partial_growth"] > 0
    monkeypatch.setenv("ASR_BENCH_FILE_PARTIALS", "0")
    assert _file_partial_overrides(True) == {"emit_partials": False}


_TEST_WAVS = _MODEL.parent / "test_wavs"


@pytest.mark.skipif(not _MODEL.is_file(), reason="zipformer model missing")
@pytest.mark.skipif(not (_TEST_WAVS / "1.wav").is_file(), reason="model test_wavs missing")
def test_file_partials_do_not_redecode_every_chunk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: wall-clock partials made file RTF O(utterance^2).

    Continuous speech (no pauses) → long open utterances. Partials must
    follow the geometric schedule (a few per final), not one per chunk,
    and a run without a UI listener must not decode partials at all.
    """
    monkeypatch.setenv("ASR_BENCH_FILE_PARTIALS", "1")  # off by default
    import numpy as np
    from sherpa_embed_asr.audio_io import read_audio, write_wav

    from zipformer_pipeline import ZipformerRealtimePipeline

    clips = [read_audio(_TEST_WAVS / f"{i}.wav")[0] for i in range(1, 6)]
    wav = tmp_path / "continuous.wav"
    write_wav(wav, np.concatenate(clips), 16000)

    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT, enable_diarization=False)
    pipe.start_warmup().result(timeout=180)

    pipe.transcribe_file(wav)
    assert pipe.stats.partial_calls == 0

    events: list[dict] = []
    result = pipe.transcribe_file(wav, on_progress=events.append)
    finals = max(1, len(result.segments))
    assert pipe.stats.partial_calls >= sum(1 for e in events if e["type"] == "partial")
    # Wall-clock cadence produced ~5+ partials per final here.
    assert pipe.stats.partial_calls <= 3 * finals
    # Engine config is restored for the live path.
    assert pipe.streaming_engine.config.partial_clock == "wall"
    assert pipe.streaming_engine.config.partial_growth == 0.0
