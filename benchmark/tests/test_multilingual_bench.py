"""Bench wiring of language profiles and speaker questions (docs/MULTILINGUAL.md,
docs/SPEAKER_HOTWORD_PLAN.md S2/S3)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT / "python"))


def test_native_text_options_languages_and_ask(tmp_path, monkeypatch) -> None:
    import zipformer_pipeline as zp

    (tmp_path / "models" / "sherpa-onnx-zipformer-en-2023-06-26").mkdir(parents=True)
    (tmp_path / "models" / "sherpa-onnx-zipformer-en-2023-06-26" / "tokens.txt").write_text("x 0\n")
    (tmp_path / "models" / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01").mkdir()
    (tmp_path / "models" / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01" / "tokens.txt").write_text("x 0\n")
    assert zp.other_language_models(tmp_path) == [("en", "models/sherpa-onnx-zipformer-en-2023-06-26")]
    monkeypatch.setattr(zp, "other_language_models", lambda root=None: [("en", "models/en")])
    opts = zp.resolve_text_options({"other_languages": True, "speaker_ask": True})
    s = zp.native_text_options(opts)
    assert "asr_languages=en:models/en" in s and "diarization_deferred=1" in s
    off = zp.native_text_options(zp.resolve_text_options({}))
    assert "asr_languages" not in off and "diarization_deferred" not in off


def test_turns_split_on_language_and_space_words() -> None:
    from whisper_diarization_suite.turns import SpeakerTurnMerger, TurnOptions
    from whisper_diarization_suite.types import TranscriptSegment

    m = SpeakerTurnMerger(TurnOptions())
    m.add(TranscriptSegment(start=0, end=2, text="こんにちは。", speaker="spk_0"))
    m.add(TranscriptSegment(start=2.2, end=4, text="Good morning.", speaker="spk_0", language="en"))
    m.add(TranscriptSegment(start=4.1, end=6, text="How are you?", speaker="spk_0", language="en"))
    m.add(TranscriptSegment(start=6.2, end=8, text="元気です。", speaker="spk_0"))
    assert [t.language for t in m.turns] == ["", "en", ""]
    assert m.turns[1].text == "Good morning. How are you?"


def test_segment_language_from_event() -> None:
    import zipformer_pipeline as zp

    seg = zp.segment_from_final_event({"type": "final", "text": "Hello.", "t0": 0, "t1": 1, "language": "en"})
    assert seg.language == "en"
    assert zp.segment_from_final_event({"type": "final", "text": "はい", "t0": 0, "t1": 1}).language == ""


def test_live_partial_is_kept_until_its_final() -> None:
    import zipformer_pipeline as zp

    pipe = zp.ZipformerRealtimePipeline.__new__(zp.ZipformerRealtimePipeline)
    import threading

    pipe._live_lock = threading.Lock()
    pipe._live_partial = None
    pipe._live_finals = []
    pipe._live_by_unix = {}
    pipe._live_track = []
    pipe._live_names = zp._SpeakerNames()
    pipe._on_live_event({"type": "partial", "text": "Good mor", "t0": 1.0, "t1": 2.0, "language": "en"})
    assert pipe.live_partial() == {"text": "Good mor", "t0": 1.0, "t1": 2.0, "language": "en"}
    pipe._on_live_event({"type": "final", "text": "Good morning.", "t0": 1.0, "t1": 2.5, "language": "en"})
    assert pipe.live_partial() is None
    assert [s.text for s in pipe.drain_live_finals()] == ["Good morning."]


def test_wav_file_stream_plays_the_file(tmp_path) -> None:
    import wave

    import numpy as np
    from whisper_diarization_suite.audio.capture import WavFileStream

    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.ones(4000) * 1000).astype(np.int16).tobytes())
    frames = list(WavFileStream(str(p), speed=50).frames(None))
    assert sum(f.size for f in frames) == 4000
