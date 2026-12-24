"""Saved transcripts: a finished run is kept with its audio; edits are saved;
the next start opens it again (text, speakers, ▶)."""

from __future__ import annotations

import io
import json
import os
import stat
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from whisper_diarization_suite.benchmark.engine import BusyError, EngineHost
from whisper_diarization_suite.benchmark.sessions import SessionStore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_playback import _Pipe  # noqa: E402


def _clip_frames(data: bytes) -> int:
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes()


def _seg(t0: float, t1: float, text: str, spk: str = "spk_0") -> dict:
    return {"start": t0, "end": t1, "text": text, "speaker": spk, "engine_speaker": spk,
            "speech_t0": t0, "speech_t1": t1}


def test_store_round_trip_and_private_files(tmp_path: Path) -> None:
    audio = tmp_path / "a.wav"
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(32000, "<i2").tobytes())
    store = SessionStore(tmp_path / "sessions")
    sid = store.create("file", "会議.wav", [_seg(0.0, 1.0, "こんにちは")], audio)
    rows = store.list()
    assert rows[0]["id"] == sid and rows[0]["lines"] == 1 and rows[0]["audio"]
    assert rows[0]["audio_seconds"] == 2.0 and not rows[0]["edited"]
    store.update(sid, [_seg(0.0, 1.0, "こんばんは")])
    data = store.load(sid)
    assert data["segments"][0]["text"] == "こんばんは" and data["edited"]
    assert Path(data["audio_path"]).is_file()
    if os.name == "posix":
        for name in ("session.json", "audio.wav"):
            mode = stat.S_IMODE((tmp_path / "sessions" / sid / name).stat().st_mode)
            assert mode & 0o077 == 0, (name, oct(mode))
    with pytest.raises(ValueError):
        store.load("../../etc")
    store.delete(sid)
    assert store.list() == []


def test_store_seals_text_and_audio_and_reads_old_plain(tmp_path: Path) -> None:
    """With the native library the transcript and its audio are sealed (docs/STORAGE.md);
    a session saved plain by an older version still opens and is sealed on its next save."""
    from sherpa_embed_asr.storage import is_sealed, seal_available

    if not seal_available():
        pytest.skip("native library with encryption not available")
    audio = tmp_path / "a.wav"
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.arange(16000) % 200).astype("<i2").tobytes())
    store = SessionStore(tmp_path / "sessions")
    sid = store.create("file", "会議.wav", [_seg(0.0, 1.0, "機密の議題")], audio)
    d = tmp_path / "sessions" / sid
    assert is_sealed(d / "session.json") and is_sealed(d / "audio.wav")
    assert "機密".encode("utf-8") not in (d / "session.json").read_bytes()
    assert store.list()[0]["preview"] == "機密の議題"
    play = store.open_audio(sid, tmp_path / "tmp" / "play.wav")
    assert play.read_bytes() == audio.read_bytes()
    # an older, plain session
    (d / "session.json").write_text(json.dumps({"segments": [_seg(0.0, 1.0, "古い")], "audio": None}),
                                    encoding="utf-8")
    assert store.load(sid)["segments"][0]["text"] == "古い"
    store.update(sid, [_seg(0.0, 1.0, "新しい")])
    assert is_sealed(d / "session.json") and store.load(sid)["segments"][0]["text"] == "新しい"


def _ready_host(tmp_path: Path, **kw) -> EngineHost:
    host = EngineHost(pipeline_factory=_Pipe, system_info=dict, sessions=SessionStore(tmp_path / "sessions"), **kw)
    host.load("CPU")
    deadline = time.monotonic() + 5
    while not host.state()["engine"]["ready"] and time.monotonic() < deadline:
        time.sleep(0.02)
    return host


def _run_file(host: EngineHost, tmp_path: Path) -> None:
    from sherpa_embed_asr.audio_io import write_wav

    src = tmp_path / "upload.wav"
    write_wav(src, np.sin(np.arange(32000) / 10.0).astype(np.float32) * 0.3, 16000)
    host.start_file(src, "会議A.wav")
    deadline = time.monotonic() + 5
    while host.state()["file"]["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.02)


def test_finished_file_is_saved_and_opens_after_a_restart(tmp_path: Path) -> None:
    host = _ready_host(tmp_path)
    try:
        _run_file(host, tmp_path)
        listed = host.sessions()["sessions"]
        assert len(listed) == 1 and listed[0]["name"] == "会議A.wav" and listed[0]["audio"]
        sid = listed[0]["id"]
        assert host.state()["file"]["result"]["session_id"] == sid
    finally:
        host.close()

    # the next start: a new host on the same folder
    host = _ready_host(tmp_path)
    try:
        assert [x["id"] for x in host.sessions()["sessions"]] == [sid]
        with pytest.raises(BusyError):
            host.audio_clip("file", 0.5, 1.0)  # nothing shown yet
        host.open_session(sid)
        st = host.state()["file"]
        assert st["state"] == "done" and st["result"]["reopened"]
        assert [s["text"] for s in st["segments"]] == ["あ"]
        assert _clip_frames(host.audio_clip("file", 0.5, 1.0)) > 0.5 * 16000  # ▶ plays the saved audio

        # edits on the reopened transcript: the host changes them and saves
        r = host.edit_final(0.5, 1.0, "ああ、そうか", target="file")
        assert r["reopened"] and r["file"]["segments"][0]["text"] == "ああ、そうか"
        assert r["file"]["segments"][0]["raw_text"] == "あ" and r["file"]["segments"][0]["edited"]
        host.flush_sessions()
        saved = SessionStore(tmp_path / "sessions").load(sid)  # sealed on disk: through the store
        assert saved["segments"][0]["text"] == "ああ、そうか" and saved["edited"]
    finally:
        host.close()

    # and once more: the edit is there
    host = _ready_host(tmp_path)
    try:
        host.open_session(sid)
        assert host.state()["file"]["segments"][0]["text"] == "ああ、そうか"
        host.delete_session(sid)
        assert host.sessions()["sessions"] == []
        with pytest.raises(BusyError):
            host.audio_clip("file", 0.5, 1.0)  # the audio went with it
    finally:
        host.close()


class _SlowStore(SessionStore):
    """``create`` waits for ``go`` (a slow disk / a long recording to seal)."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.saving, self.go = threading.Event(), threading.Event()

    def create(self, *args, **kw) -> str:
        self.saving.set()
        assert self.go.wait(10)
        return super().create(*args, **kw)


def _until(condition) -> None:  # noqa: ANN001
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timeout"
        time.sleep(0.01)


def test_file_is_done_only_when_it_is_saved(tmp_path: Path) -> None:
    """"done" came before the save: the list was still empty, a correction made
    in between was not saved, and a run started in between took over the saved one."""
    from sherpa_embed_asr.audio_io import write_wav
    from whisper_diarization_suite.types import TranscriptSegment

    store = _SlowStore(tmp_path / "sessions")
    host = EngineHost(pipeline_factory=_Pipe, system_info=dict, sessions=store)
    try:
        host.load("CPU")
        _until(lambda: host.state()["engine"]["ready"])
        src = tmp_path / "upload.wav"
        write_wav(src, np.zeros(32000, np.float32), 16000)
        host.start_file(src, "会議A.wav")
        assert store.saving.wait(10)
        st = host.state()["file"]
        assert st["state"] == "running" and "result" not in st
        assert [s["text"] for s in st["segments"]] == ["あ"]  # the text itself is already there
        with pytest.raises(BusyError):
            host.start_file(tmp_path / "next.wav", "会議B.wav")
        # a correction while it is being saved
        host._pipeline.file_segments = lambda: [TranscriptSegment(start=0.5, end=1.0, text="ああ", speaker=None)]
        with host._lock:
            host._refresh_file_from_pipeline(host._pipeline)
        store.go.set()
        _until(lambda: host.state()["file"]["state"] == "done")
        sid = host.state()["file"]["result"]["session_id"]
        assert [x["id"] for x in host.sessions()["sessions"]] == [sid]
        host.flush_sessions()
        assert store.load(sid)["segments"][0]["text"] == "ああ"
    finally:
        store.go.set()
        host.close()


def test_live_is_done_only_when_it_is_saved(tmp_path: Path) -> None:
    from tests.test_benchmark import _FakeStream, _host, _ready, _wait

    store = _SlowStore(tmp_path / "sessions")
    host = _ready(_host(live_stream_factory=lambda device: _FakeStream(seconds=3.0), sessions=store))
    try:
        host.start_live()
        _wait(lambda: host.live_state(0, 0).get("segments"))
        host.stop_live()
        assert store.saving.wait(20)
        assert host.live_state(0, 0)["state"] == "stopping"
        store.go.set()
        _wait(lambda: host.live_state(0, 0)["state"] in ("done", "failed"))
        assert len(host.sessions()["sessions"]) == 1
    finally:
        store.go.set()
        host.close()


def test_speaker_changes_on_a_reopened_transcript(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    sid = store.create("live", "リアルタイム", [_seg(0, 1, "一"), _seg(1, 2, "二", "spk_1"), _seg(2, 3, "三")], None)
    host = _ready_host(tmp_path)
    try:
        host.open_session(sid)
        host.rename_speaker("spk_0", "田中", target="file")
        segs = host.state()["file"]["segments"]
        assert [s["speaker"] for s in segs] == ["田中", "spk_1", "田中"]
        host.move_segment(1.0, 2.0, "spk_0", target="file")
        segs = host.state()["file"]["segments"]
        assert segs[1]["speaker"] == "田中" and segs[1]["engine_speaker"] == "spk_0"
        host.move_segment(2.0, 3.0, None, target="file")  # a new person
        assert host.state()["file"]["segments"][2]["engine_speaker"] == "spk_1"
        with pytest.raises(BusyError):
            host.audio_clip("file", 0.0, 1.0)  # saved without audio
        host.flush_sessions()
        assert store.load(sid)["segments"][1]["speaker"] == "田中"
    finally:
        host.close()


def test_without_a_store_nothing_is_kept(tmp_path: Path) -> None:
    host = EngineHost(pipeline_factory=_Pipe, system_info=dict)
    try:
        assert host.sessions() == {"available": False, "sessions": []}
        with pytest.raises(BusyError):
            host.open_session("20260101-000000-abcdef")
    finally:
        host.close()


def test_live_run_is_saved_with_its_recording(tmp_path: Path) -> None:
    from tests.test_benchmark import _FakeStream, _host, _ready, _wait

    host = _ready(_host(live_stream_factory=lambda device: _FakeStream(seconds=3.0),
                        sessions=SessionStore(tmp_path / "sessions")))
    try:
        host.start_live()
        _wait(lambda: host.live_state(0, 0).get("segments"))
        host.stop_live()
        _wait(lambda: host.live_state(0, 0)["state"] in ("done", "failed"))
        rows = host.sessions()["sessions"]  # there as soon as it is done
        assert rows[0]["kind"] == "live" and rows[0]["lines"] >= 1 and rows[0]["audio"]
        assert rows[0]["audio_seconds"] > 1.0
    finally:
        host.close()
