"""Bench path: diarization labels + punctuation text + stage timings."""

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
_JA = (
    _ROOT
    / "models"
    / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    / "test_wavs"
    / "1.wav"
)
_MIC = _ROOT / "testdata" / "fixtures" / "mic_clip_5s.wav"


def _isolation() -> None:
    try:
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

        ensure_native_isolation()
    except Exception:  # noqa: BLE001
        pass


@pytest.mark.skipif(not _JA.is_file(), reason="JA test wav missing")
def test_file_path_applies_punctuation_and_reports_polish_stage() -> None:
    _isolation()
    from zipformer_pipeline import ZipformerRealtimePipeline

    pipe = ZipformerRealtimePipeline(
        device="CPU", root=_ROOT, enable_diarization=False
    )
    pipe.start_warmup().result(timeout=180)
    assert pipe.streaming_engine is not None
    # the default package punctuates by rule (configs/asr_default.json: permissive
    # profile, no model file); a configured model must have loaded
    if str(getattr(pipe.streaming_engine.config, "punctuation", "") or "").lower() == "model":
        assert pipe.streaming_engine._punct_model is not None  # noqa: SLF001

    result = pipe.transcribe_file(_JA)
    assert result.segments
    joined = "".join(s.text for s in result.segments)
    assert any(mark in joined for mark in ("。", "、", "？")), joined
    assert pipe.stats.polish > 0.0, pipe.stats


@pytest.mark.skipif(
    not (_WAV.is_file() or _MIC.is_file()),
    reason="fixture wav missing",
)
def test_diarization_on_reports_diarize_stage_and_speakers() -> None:
    _isolation()
    from zipformer_pipeline import ZipformerRealtimePipeline

    wav = _WAV if _WAV.is_file() else _MIC
    pipe = ZipformerRealtimePipeline(
        device="CPU", root=_ROOT, enable_diarization=True
    )
    pipe.start_warmup().result(timeout=180)
    assert pipe.streaming_engine is not None
    assert pipe.streaming_engine.diarizer is not None

    result = pipe.transcribe_file(wav)
    assert result.segments
    assert any(s.speaker for s in result.segments), [
        (s.speaker, s.text) for s in result.segments
    ]
    assert pipe.stats.diarize > 0.0, pipe.stats
    assert pipe.stats.polish > 0.0, pipe.stats


def test_asr_bench_defaults_diarization_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bench matches library: diarization OFF unless --diarization / env=1."""
    import asr_bench

    seen: dict[str, object] = {}

    class _Host:
        def __init__(  # noqa: ANN001
            self,
            pipeline_factory,
            idle_stop_seconds=60.0,
            diarization=None,
            voiceprint=None,
            der_profile=None,
            **_kw,
        ):
            seen["factory"] = pipeline_factory
            seen["idle"] = idle_stop_seconds
            seen["host_diarization"] = diarization
            seen["host_voiceprint"] = voiceprint
            seen["host_der_profile"] = der_profile
            pipe = pipeline_factory("CPU")
            seen["enable"] = pipe.enable_diarization

    monkeypatch.delenv("ASR_ENABLE_DIARIZATION", raising=False)
    monkeypatch.setattr(
        "whisper_diarization_suite.benchmark.engine.EngineHost",
        _Host,
    )

    def _console(**kwargs):  # noqa: ANN003
        return 0

    # Patch both the module attribute and the name asr_bench will import.
    import whisper_diarization_suite.benchmark.console as _console_mod

    monkeypatch.setattr(_console_mod, "run_console", _console)

    rc = asr_bench.main(["--console"])
    assert rc == 0
    assert seen.get("enable") is False
    assert seen.get("host_diarization") is False  # the screen toggle starts OFF

    seen.clear()
    rc = asr_bench.main(["--console", "--diarization"])
    assert rc == 0
    assert seen.get("enable") is True
    assert os.environ.get("ASR_ENABLE_DIARIZATION") == "1"

    seen.clear()
    monkeypatch.setenv("ASR_ENABLE_DIARIZATION", "1")
    rc = asr_bench.main(["--console", "--no-diarization"])
    assert rc == 0
    assert seen.get("enable") is False
    assert os.environ.get("ASR_ENABLE_DIARIZATION") == "0"

    seen.clear()
    monkeypatch.delenv("ASR_VOICEPRINT", raising=False)
    monkeypatch.delenv("ASR_DER_PROFILE", raising=False)
    rc = asr_bench.main(["--console", "--voiceprint"])
    assert rc == 0
    assert seen.get("host_voiceprint") is True
    assert seen.get("host_diarization") is True
    assert seen.get("enable") is True
    os.environ.pop("ASR_VOICEPRINT", None)
    os.environ.pop("ASR_DER_PROFILE", None)


def test_asr_bench_web_defaults_diarization_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Browser bench turns speaker labels and voiceprint ON by default."""
    import asr_bench

    seen: dict[str, object] = {}

    class _Host:
        def __init__(  # noqa: ANN001
            self,
            pipeline_factory,
            idle_stop_seconds=60.0,
            diarization=None,
            voiceprint=None,
            der_profile=None,
            **_kw,
        ):
            seen["factory"] = pipeline_factory
            seen["idle"] = idle_stop_seconds
            seen["host_diarization"] = diarization
            seen["host_voiceprint"] = voiceprint
            seen["host_der_profile"] = der_profile
            pipe = pipeline_factory("CPU")
            seen["enable"] = pipe.enable_diarization

    monkeypatch.delenv("ASR_ENABLE_DIARIZATION", raising=False)
    monkeypatch.delenv("ASR_VOICEPRINT", raising=False)
    monkeypatch.delenv("ASR_DER_PROFILE", raising=False)
    monkeypatch.setattr(
        "whisper_diarization_suite.benchmark.engine.EngineHost",
        _Host,
    )
    monkeypatch.setattr(
        "whisper_diarization_suite.benchmark.serve",
        lambda **kwargs: 0,  # noqa: ARG005
    )

    rc = asr_bench.main(["--web", "--no-browser"])
    assert rc == 0
    assert seen.get("host_diarization") is True
    assert seen.get("host_voiceprint") is True
    assert seen.get("enable") is True

    seen.clear()
    monkeypatch.delenv("ASR_VOICEPRINT", raising=False)
    rc = asr_bench.main(["--web", "--no-browser", "--no-diarization"])
    assert rc == 0
    assert seen.get("host_diarization") is False
    assert seen.get("host_voiceprint") is False
    assert seen.get("enable") is False