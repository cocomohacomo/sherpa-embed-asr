"""Phase 20 bench UI: voiceprint / DER profile host API and page hooks."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "benchmark", _ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))

from test_benchmark import _FakePipeline, _host, _ready  # noqa: E402
from whisper_diarization_suite.benchmark.page import PAGE  # noqa: E402
from whisper_diarization_suite.types import TranscriptSegment  # noqa: E402
from zipformer_pipeline import resolve_harness_config_path  # noqa: E402


class _VoiceprintPipeline(_FakePipeline):
    """Fake Zipformer pipeline that records Phase 20 flags and labels."""

    def __init__(
        self,
        device: str = "CPU",
        *,
        enable_diarization: bool | None = None,
        enable_voiceprint: bool | None = None,
        der_profile: bool | None = None,
    ) -> None:
        super().__init__(device)
        self.enable_diarization = enable_diarization
        self.enable_voiceprint = enable_voiceprint
        self.der_profile = der_profile
        self.engine_kind = "python"
        self._profiles: list[dict[str, Any]] = []
        self._labeled: list[tuple[float, float, str]] = []

    def voiceprint_state(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enable_voiceprint),
            "available": True,
            "profiles": list(self._profiles),
            "suggestions": [],
            "store": "memory",
        }

    def label_speaker(
        self,
        t0: float,
        t1: float,
        speaker_id: str,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        name = display_name or speaker_id
        self._labeled.append((t0, t1, speaker_id))
        self._profiles.append(
            {"id": speaker_id, "name": name, "samples": 1, "seconds": t1 - t0}
        )
        state = self.voiceprint_state()
        state.update(ok=True, relabel=1, warning=None)
        return state

    def reject_speaker(
        self, t0: float, t1: float, speaker_id: str
    ) -> dict[str, Any]:
        state = self.voiceprint_state()
        state.update(ok=True, relabel=1, rejected=speaker_id)
        return state

    def enroll_speaker(
        self,
        pcm: Any,
        speaker_id: str,
        display_name: str | None = None,
        sample_rate: int = 16000,
    ) -> dict[str, Any]:
        name = display_name or speaker_id
        n = int(getattr(pcm, "size", 0) or len(pcm) or 0)
        self._profiles.append(
            {
                "id": speaker_id,
                "name": name,
                "samples": 1,
                "seconds": round(n / float(sample_rate or 16000), 1),
            }
        )
        state = self.voiceprint_state()
        state.update(
            ok=True,
            enrolled=speaker_id,
            samples=1,
            seconds=round(n / float(sample_rate or 16000), 1),
        )
        return state

    def enroll_file(
        self,
        path: Any,
        speaker_id: str,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        del path
        return self.enroll_speaker([0.0] * 16000, speaker_id, display_name)

    def file_segments(self) -> list[TranscriptSegment] | None:
        if not self._profiles:
            return None
        name = self._profiles[-1]["name"]
        return [
            TranscriptSegment(
                0.0,
                1.0,
                "はい",
                speaker=name,
                speaker_status="identified",
                speaker_name=name,
                speaker_enrolled=True,
            )
        ]


class _VoiceprintFactory:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def __call__(
        self,
        device: str,
        enable_diarization: bool | None = None,
        enable_voiceprint: bool | None = None,
        der_profile: bool | None = None,
    ) -> _VoiceprintPipeline:
        self.calls.append(
            (device, enable_diarization, enable_voiceprint, der_profile)
        )
        return _VoiceprintPipeline(
            device,
            enable_diarization=enable_diarization,
            enable_voiceprint=enable_voiceprint,
            der_profile=der_profile,
        )


def test_page_has_phase20_controls() -> None:
    assert 'id="engine-vp"' in PAGE
    assert 'id="engine-der"' in PAGE
    assert 'id="voiceprint-panel"' in PAGE
    assert 'id="engine-now-table"' in PAGE
    assert "/api/voiceprint/label" in PAGE
    assert "/api/voiceprint/reject" in PAGE
    assert "/api/voiceprint/enroll" in PAGE
    assert "この人ではない" in PAGE
    assert "マイクで 20 秒登録" in PAGE
    assert "ファイルから事前登録" in PAGE
    assert "処理中に発話をクリック" in PAGE
    assert "会議向け閾値" in PAGE
    assert "声紋識別" in PAGE
    assert 'engine_kind !== "native"' not in PAGE
    assert "声紋で確定" in PAGE
    assert "engine-now-table" in PAGE
    assert 'class="columns"' in PAGE
    assert 'id="file-vp-slot"' in PAGE
    assert 'id="live-vp-slot"' in PAGE
    assert 'id="tab-voiceprint"' in PAGE
    assert "function controlFlags(" in PAGE
    assert 'id="vp-enroll-cancel"' in PAGE
    assert PAGE.count("文字起こし結果を削除") == 2
    assert "保留にする" in PAGE
    assert "別の人にする" in PAGE
    assert "voiceprintHold" in PAGE
    assert "fileCleared" in PAGE
    assert "liveCleared" in PAGE
    assert "alert(" not in PAGE
    assert 'id="quit-yes"' in PAGE
    assert "keepalive: true" in PAGE
    assert "function requestQuit(" in PAGE


def test_der_profile_picks_phase20_json() -> None:
    der = resolve_harness_config_path(
        _ROOT, enable_diarization=True, der_profile=True
    )
    assert der.name == "asr_diarization_der.json"
    plain = resolve_harness_config_path(
        _ROOT, enable_diarization=True, der_profile=False
    )
    assert plain.name == "asr_diarization.json"


def test_host_toggles_voiceprint_and_der(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "zipformer_pipeline.voiceprint_available",
        lambda: {"ok": True, "reason": None},
    )
    factory = _VoiceprintFactory()
    from test_benchmark import _wait

    host = _ready(_host(pipeline_factory=factory, diarization=True))
    assert host.state()["engine"]["voiceprint_switchable"] is True
    assert host.set_der_profile(True)["der_profile"] is True
    _wait(lambda: host.state()["engine"]["ready"])
    assert factory.calls[-1][3] is True
    assert host.set_voiceprint(True)["voiceprint"] is True
    _wait(lambda: host.state()["engine"]["ready"])
    assert factory.calls[-1][2] is True
    assert factory.calls[-1][1] is True  # diarization forced on
    labeled = host.label_speaker(1.0, 2.5, "田中")
    assert labeled["ok"] is True
    assert labeled["profiles"][0]["name"] == "田中"
    host.close()


def test_host_switches_voiceprint_from_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "zipformer_pipeline.voiceprint_available",
        lambda: {"ok": True, "reason": None},
    )

    class _Native(_VoiceprintPipeline):
        def __init__(self, device: str = "CPU", **kwargs: Any) -> None:
            super().__init__(device, **kwargs)
            self.engine_kind = "native"

    def factory(device: str, **kwargs: Any) -> _Native:
        return _Native(device, **kwargs)

    host = _ready(_host(pipeline_factory=factory, diarization=True))
    from test_benchmark import _wait

    assert host.state()["engine"]["engine_kind"] == "native"
    assert host.set_voiceprint(True)["voiceprint"] is True
    _wait(lambda: host.state()["engine"]["ready"])
    assert host.state()["engine"]["voiceprint"] is True
    assert host.state()["engine"]["engine_kind"] == "native"
    host.close()


def test_default_factory_exposes_phase20_kwargs() -> None:
    from whisper_diarization_suite.benchmark.engine import (
        _accepts,
        default_pipeline_factory,
    )

    assert _accepts(default_pipeline_factory, "enable_voiceprint")
    assert _accepts(default_pipeline_factory, "der_profile")
    assert _accepts(default_pipeline_factory, "enable_diarization")


def test_identification_counts_and_turn_merge() -> None:
    from whisper_diarization_suite.turns import TurnOptions, merge_speaker_turns
    from whisper_diarization_suite.types import identification_counts

    segs = [
        TranscriptSegment(0.0, 1.0, "あ", speaker="spk_0", speaker_status="unknown"),
        TranscriptSegment(
            1.1,
            2.0,
            "い",
            speaker="spk_0",
            speaker_status="identified",
            speaker_name="田中",
            speaker_enrolled=True,
        ),
        TranscriptSegment(3.0, 4.0, "う", speaker="spk_1"),
    ]
    counts = identification_counts(segs)
    assert counts["speakers"] == 2
    assert counts["identified_segments"] == 1
    assert counts["identified_speakers"] == 1
    turns = merge_speaker_turns(segs, TurnOptions(max_gap_seconds=3.0))
    assert len(turns) == 2
    assert turns[0].speaker_status == "identified"
    assert turns[0].speaker_enrolled is True
    assert turns[0].speaker_name == "田中"


def test_host_enrolls_and_labels_during_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "zipformer_pipeline.voiceprint_available",
        lambda: {"ok": True, "reason": None},
    )
    from test_benchmark import _wait, _wav

    factory = _VoiceprintFactory()
    host = _ready(_host(pipeline_factory=factory, diarization=True))
    host.set_voiceprint(True)
    _wait(lambda: host.state()["engine"]["ready"])
    wav = _wav(tmp_path / "enroll.wav", seconds=1.0)
    enrolled = host.enroll_file(wav, "田中", "田中")
    assert enrolled["ok"] is True
    assert enrolled["enrolled"] == "田中"
    mic = host.enroll_from_mic("佐藤", seconds=0.6)
    assert mic["ok"] is True
    assert mic["enrolled"] == "佐藤"
    pipe = host._pipeline
    assert pipe is not None
    pipe._file_progress_delay = 0.8  # type: ignore[attr-defined]
    running = _wav(tmp_path / "talk.wav", seconds=3.0)
    host.start_file(running, "talk.wav", remove=False)
    _wait(lambda: host.state().get("busy") == "file")
    labeled = host.label_speaker(0.0, 1.0, "田中", "田中")
    assert labeled["ok"] is True
    _wait(lambda: (host.state().get("file") or {}).get("state") != "running")
    host.close()


def test_engine_text_lists_phase20_flags() -> None:
    from whisper_diarization_suite.benchmark.console import engine_text

    line = engine_text(
        {
            "ready": True,
            "asr_device": "CPU",
            "load_seconds": 1.2,
            "engine_kind": "python",
            "diarization": True,
            "der_profile": True,
            "voiceprint": True,
        }
    )
    assert "話者分離 ON" in line
    assert "会議向け閾値 ON" in line
    assert "声紋 ON" in line
    assert "Python" in line
