"""File jobs: pause / resume / stop / cancel, and a fresh speaker space per file."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "benchmark", _ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))

from test_benchmark import _FakePipeline, _host, _ready, _wait, _wav  # noqa: E402
from whisper_diarization_suite.types import (  # noqa: E402
    FileCancelled,
    FileControl,
    TranscriptResult,
    TranscriptSegment,
    compact_speakers,
)

_MEETING = _ROOT / "testdata" / "fixtures" / "ja_meeting_synth_16k.wav"
_MODELS = (_ROOT / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/tokens.txt").is_file()


class _ControlledPipeline(_FakePipeline):
    """Fake pipeline that feeds 0.1 s per tick and honours FileControl."""

    def transcribe_file(self, path: Path, *, on_progress: Any = None, control: FileControl | None = None):  # type: ignore[override]
        total, fed = 60.0, 0.0
        while fed < total:
            if control is not None:
                while control.paused:
                    control.wait(0.05)
                if control.ended:
                    break
            time.sleep(0.01)
            fed += 0.1
            if on_progress is not None:
                on_progress({"type": "position", "position": fed, "duration": total})
        if control is not None and control.cancelled:
            raise FileCancelled("キャンセルしました")
        seg = TranscriptSegment(0.0, fed, "途中まで", speaker="spk_0")
        return TranscriptResult(segments=[seg], audio_seconds=fed, processing_seconds=0.1, text=seg.text,
                                stopped=fed < total, total_audio_seconds=total)


def _controlled_host():  # noqa: ANN202
    return _ready(_host(pipeline_factory=lambda device: _ControlledPipeline(device)))


def test_compact_speakers_numbers_in_order_of_first_text() -> None:
    segs = [TranscriptSegment(0, 1, "a", "spk_3"), TranscriptSegment(1, 2, "b", "spk_7"),
            TranscriptSegment(2, 3, "c", "spk_3"), TranscriptSegment(3, 4, "d", None)]
    assert [s.speaker for s in compact_speakers(segs)] == ["spk_0", "spk_1", "spk_0", None]


def test_compact_speakers_keeps_enrolled_names() -> None:
    segs = [
        TranscriptSegment(0, 1, "a", "田中"),
        TranscriptSegment(1, 2, "b", "spk_9"),
        TranscriptSegment(2, 3, "c", "田中"),
    ]
    assert [s.speaker for s in compact_speakers(segs)] == ["田中", "spk_0", "田中"]


def test_file_control_flags() -> None:
    c = FileControl()
    assert not c.paused and c.wait(0)
    c.pause()
    assert c.paused
    assert c.wait(0.01) is True  # timed out while paused, not ended
    c.resume()
    assert not c.paused
    c.stop()
    assert c.ended and not c.paused and c.wait(0) is False
    c.pause()  # no pause after stop
    assert not c.paused


def test_host_pause_resume_stop_keeps_the_part_done(tmp_path: Path) -> None:
    host = _controlled_host()
    try:
        host.start_file(_wav(host.temp_dir / "a.wav"), "a.wav")
        _wait(lambda: (host.state()["file"] or {}).get("position_seconds", 0) >= 1.0)
        assert host.state()["file"]["controllable"] is True
        host.pause_file()
        st = _wait(lambda: host.state()["file"] if host.state()["file"]["paused"] else None)
        before = st["position_seconds"]
        time.sleep(0.3)
        assert host.state()["file"]["position_seconds"] == pytest.approx(before, abs=0.11)
        host.resume_file()
        _wait(lambda: host.state()["file"]["position_seconds"] > before + 0.5)
        host.stop_file()
        result = _wait(lambda: (host.state()["file"] or {}).get("result"))
        assert result["stopped"] is True
        assert 1.0 <= result["audio_seconds"] < 60.0
        assert result["total_audio_seconds"] == 60.0
        assert host.state()["file"]["state"] == "done"
    finally:
        host.close()


def test_host_cancel_keeps_nothing_and_frees_the_engine(tmp_path: Path) -> None:
    host = _controlled_host()
    try:
        host.start_file(_wav(host.temp_dir / "b.wav"), "b.wav")
        _wait(lambda: (host.state()["file"] or {}).get("position_seconds", 0) >= 0.5)
        host.pause_file()  # cancel also works while paused
        host.cancel_file()
        st = _wait(lambda: host.state()["file"] if host.state()["file"]["state"] != "running" else None)
        assert st["state"] == "cancelled"
        assert "result" not in st
        assert host.state()["busy"] is None
        with pytest.raises(Exception, match="していません"):
            host.stop_file()
        host.start_file(_wav(host.temp_dir / "c.wav"), "c.wav")  # next job runs
        _wait(lambda: (host.state()["file"] or {}).get("result"))
    finally:
        host.close()


def test_pipeline_without_control_refuses_politely() -> None:
    host = _ready(_host())
    try:
        host.start_file(_wav(host.temp_dir / "d.wav", seconds=3.0), "d.wav")
        job = host.state()["file"]
        if job["state"] == "running":
            assert job["controllable"] is False
            with pytest.raises(Exception, match="対応していません"):
                host.pause_file()
        _wait(lambda: (host.state()["file"] or {}).get("result"))
    finally:
        host.close()


# --- the real pipeline ------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline():  # noqa: ANN201
    if not (_MODELS and _MEETING.is_file()):
        pytest.skip("models or fixture missing")
    from zipformer_pipeline import ZipformerRealtimePipeline

    pipe = ZipformerRealtimePipeline("CPU", root=_ROOT, enable_diarization=True)
    pipe.start_warmup().result()
    yield pipe
    pipe.close()


def _run(pipe, act_at: float | None = None, action: str = "", **kw):  # noqa: ANN001, ANN202
    control = FileControl()
    seen: list[float] = []

    def progress(ev: dict) -> None:
        if ev.get("duration") is not None:
            seen.append(float(ev.get("position") or 0.0))
        if act_at is not None and seen and seen[-1] >= act_at and not control.ended:
            getattr(control, action)()

    result = pipe.transcribe_file(_MEETING, on_progress=progress, control=control, **kw)
    return result, seen


def test_real_stop_keeps_what_was_processed(pipeline) -> None:  # noqa: ANN001
    full, _ = _run(pipeline)
    assert not full.stopped and full.audio_seconds == pytest.approx(full.total_audio_seconds, abs=0.1)
    part, seen = _run(pipeline, act_at=10.0, action="stop")
    assert part.stopped
    assert 10.0 <= part.audio_seconds < full.audio_seconds
    # only what was fed before the stop; the count of pieces may differ (the short
    # "何？" is merged away or not, see the next test)
    assert part.segments and max(s.end for s in part.segments) <= part.audio_seconds + 0.5
    assert any("停止" in w for w in part.warnings)


def test_real_cancel_then_next_file_starts_a_new_meeting(pipeline) -> None:  # noqa: ANN001
    first, _ = _run(pipeline)
    with pytest.raises(FileCancelled):
        _run(pipeline, act_at=5.0, action="cancel")
    again, _ = _run(pipeline)
    # The main sentence again. Not the same cut: in a file run the partials (whose
    # sentence ends cut utterances) follow the wall clock and are skipped while
    # finals wait, so a busy machine can write the clip's 5 characters as
    # "何？" + "うん。今月。" or as "うん、今月。" (the short "何？" merged away).
    text = "".join(s.text for s in again.segments)
    assert "今月" in text and "今月" in "".join(s.text for s in first.segments), text
    speakers = [s.speaker for s in again.segments if s.speaker]
    if speakers:
        assert speakers[0] == "spk_0"
        nums = sorted({int(s.split("_")[1]) for s in speakers})
        assert nums == list(range(len(nums)))  # no gaps


def test_real_pause_holds_the_feed(pipeline) -> None:  # noqa: ANN001
    control = FileControl()
    positions: list[float] = []

    def progress(ev: dict) -> None:
        if ev.get("duration") is not None:
            positions.append(float(ev.get("position") or 0.0))
            if positions[-1] >= 5.0 and not getattr(control, "_did", False):
                control._did = True  # type: ignore[attr-defined]
                control.pause()

    out: dict = {}
    th = threading.Thread(target=lambda: out.setdefault("r", pipeline.transcribe_file(_MEETING, on_progress=progress, control=control)))
    th.start()
    _wait(lambda: control.paused)
    time.sleep(0.4)
    held = positions[-1]
    time.sleep(0.4)
    assert positions[-1] == held and th.is_alive()
    control.resume()
    th.join(120)
    assert not th.is_alive()
    assert not out["r"].stopped and np.isclose(out["r"].audio_seconds, out["r"].total_audio_seconds, atol=0.1)


# --- re-labeling with a speaker count ------------------------------------------------


class _RelabelPipeline(_ControlledPipeline):
    def relabel_file(self, num_speakers: int = 0):  # noqa: ANN201
        n = num_speakers or 3
        return [TranscriptSegment(float(i), i + 1.0, f"t{i}", f"spk_{i % n}") for i in range(6)]


def test_host_relabel_updates_the_result() -> None:
    host = _ready(_host(pipeline_factory=lambda device: _RelabelPipeline(device)))
    try:
        with pytest.raises(Exception, match="ありません"):
            host.relabel_file(2)
        host.start_file(_wav(host.temp_dir / "e.wav"), "e.wav")
        _wait(lambda: (host.state()["file"] or {}).get("result"))
        run = host.relabel_file(2)
        assert run["speakers"] == 2 and run["num_speakers"] == 2
        assert host.state()["file"]["result"]["speakers"] == 2
        assert {t["speaker"] for t in run["turns"]} == {"spk_0", "spk_1"}
        with pytest.raises(ValueError):
            host.relabel_file(-1)
    finally:
        host.close()


def test_real_relabel_to_a_speaker_count(pipeline) -> None:  # noqa: ANN001
    result, _ = _run(pipeline)
    auto = {s.speaker for s in result.segments if s.speaker}
    for n in (1, 2):
        segs = pipeline.relabel_file(n)
        got = {s.speaker for s in segs if s.speaker}
        assert 1 <= len(got) <= n
        assert [s.text for s in segs] == [s.text for s in result.segments]
    assert {s.speaker for s in pipeline.relabel_file(0) if s.speaker}  # automatic again
    assert auto


def test_live_relabel_rewrites_shown_labels() -> None:
    from zipformer_pipeline import _SpeakerNames, _apply_live_relabel

    names = _SpeakerNames()
    a = TranscriptSegment(0.0, 2.0, "a", names("spk_0"))
    b = TranscriptSegment(2.0, 4.0, "b", names("spk_3"))
    track = [(a, "spk_0", 0.0, 2.0), (b, "spk_3", 2.0, 4.0)]
    assert [a.speaker, b.speaker] == ["spk_0", "spk_1"]
    # periodic re-labeling: the piece emitted as spk_3 belongs to spk_0
    seg = [{"t0": 0.0, "t1": 2.0, "from": "spk_0", "to": "spk_0"}, {"t0": 2.0, "t1": 4.0, "from": "spk_3", "to": "spk_0"}]
    assert _apply_live_relabel(track, seg, names) is True
    assert [a.speaker, b.speaker] == ["spk_0", "spk_0"]
    assert _apply_live_relabel(track, seg, names) is False  # nothing new


# --- diarization on / off after start -------------------------------------------------


class _DiarFactory:
    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, device: str, enable_diarization: bool | None = None):  # noqa: ANN204
        self.calls.append(enable_diarization)
        return _FakePipeline(device)


def test_host_switches_diarization_and_reloads() -> None:
    factory = _DiarFactory()
    host = _ready(_host(pipeline_factory=factory, diarization=False))
    try:
        st = host.state()["engine"]
        assert st["diarization"] is False and st["diarization_switchable"] is True
        assert factory.calls == [False]
        assert host.set_diarization(True) == {"ok": True, "diarization": True}
        _wait(lambda: host.state()["engine"]["ready"])
        assert factory.calls == [False, True]
        assert host.state()["engine"]["diarization"] is True
        host.start_file(_wav(host.temp_dir / "f.wav", seconds=3.0), "f.wav")
        if host.state()["file"]["state"] == "running":
            with pytest.raises(Exception):
                host.set_diarization(False)  # not while transcribing
        _wait(lambda: (host.state()["file"] or {}).get("result"))
    finally:
        host.close()


def test_factory_without_the_switch_is_reported() -> None:
    host = _ready(_host())
    try:
        assert host.state()["engine"]["diarization_switchable"] is False
        with pytest.raises(Exception, match="対応していません"):
            host.set_diarization(True)
    finally:
        host.close()
