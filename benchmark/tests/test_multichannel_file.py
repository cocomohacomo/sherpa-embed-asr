"""Bench: multichannel files (docs/MULTICHANNEL_PLAN.md stage 4) — one
microphone per speaker is transcribed per channel (speakers by voice, the
channel without diarization), a stereo recording of one place is mixed as before."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "benchmark", _ROOT / "python", _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sherpa_embed_asr.audio_io import read_audio, write_wav  # noqa: E402
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402
os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

_WAVS = asr_model_dir(_ROOT) / "test_wavs"


def _two_mics(sr_out: int = 16000) -> np.ndarray:
    a, sr = read_audio(_WAVS / "1.wav")
    b, _ = read_audio(_WAVS / "5.wav")
    b0 = sr + len(a) // 3
    n = b0 + len(b) + sr
    own_a = np.zeros(n, np.float32)
    own_b = np.zeros(n, np.float32)
    own_a[sr: sr + len(a)] = a
    own_b[b0: b0 + len(b)] = b
    rng = np.random.default_rng(0)
    g = 10 ** (-12 / 20)
    ch0 = own_a + g * np.roll(own_b, 48) + rng.standard_normal(n).astype(np.float32) * 3e-4
    ch1 = own_b + g * np.roll(own_a, 48) + rng.standard_normal(n).astype(np.float32) * 3e-4
    return np.stack([ch0, ch1], axis=1)


def test_channels_loader(tmp_path: Path) -> None:
    from zipformer_pipeline import load_audio_channels_16k

    x = np.zeros((48000, 2), np.float32)
    x[:, 0] = 0.1
    path = tmp_path / "two.wav"
    write_wav(path, x, 48000)
    pcm, meta = load_audio_channels_16k(path)
    assert pcm.ndim == 2 and pcm.shape[1] == 2 and abs(pcm.shape[0] - 16000) < 16
    assert meta["source_channels"] == 2 and meta["resampled"]
    mono = tmp_path / "one.wav"
    write_wav(mono, x[:, 0], 16000)
    assert load_audio_channels_16k(mono)[0].ndim == 1


@pytest.mark.skipif(not (_WAVS / "1.wav").is_file(), reason="model missing")
def test_file_with_one_microphone_per_speaker(tmp_path: Path) -> None:
    from zipformer_pipeline import ZipformerRealtimePipeline, engine_kind

    if engine_kind(_ROOT) != "native":
        pytest.skip("native engine required")
    path = tmp_path / "meeting.wav"
    write_wav(path, _two_mics(), 16000)
    pipe = ZipformerRealtimePipeline(device="CPU", root=_ROOT, enable_diarization=True,
                                     text_options={"input_mode": "auto"})
    pipe.start_warmup().result(timeout=180)
    res = pipe.transcribe_file(path)
    # by voice in both channels, channel 0 (the host's microphone) too
    speakers = {s.speaker for s in res.segments}
    assert len(speakers) == 2 and not any(s.startswith("ch_") for s in speakers), speakers
    assert any("話者ごとのマイク" in w and "声で判定" in w for w in res.warnings), res.warnings
    by = {k: "".join(s.text for s in res.segments if s.speaker == k) for k in speakers}
    assert any("看板" in b and "傘" in b and "気象" not in b for b in by.values()), by
    # a stereo recording of one place: mixed, speakers from diarization as before
    mono = _two_mics().mean(axis=1)
    path2 = tmp_path / "stereo.wav"
    write_wav(path2, np.stack([mono, 0.8 * mono], axis=1), 16000)
    res2 = pipe.transcribe_file(path2)
    assert not any(s.speaker and s.speaker.startswith("ch_") for s in res2.segments)
    assert any("混合" in w for w in res2.warnings), res2.warnings


def test_requirements_sherpa_wheel_only_without_the_native_engine() -> None:
    """Distribution (C++ engine): no sherpa-onnx wheel needed (docs/DOWNSIZING.md)."""
    from whisper_diarization_suite.benchmark.requirements import _packages

    pk = {"numpy": "1.26"}
    assert _packages({"packages": pk, "native_engine": True}).status == "ok"
    assert _packages({"packages": pk, "native_engine": False}).status == "fail"
    assert _packages({"packages": pk}).status == "fail"


def test_windowless_exit_when_unattended_and_reuse() -> None:
    """ベンチマーク起動.cmd (pythonw, no console): the app ends when no page has
    asked for a while and nothing runs; a second start reuses the first."""
    import threading
    import time

    from whisper_diarization_suite.benchmark import server as srv

    class _Engine:
        def __init__(self) -> None:
            self.seen = time.monotonic()
            self.running = True

        def busy(self) -> bool:
            return self.running

        def last_seen(self) -> float:
            return self.seen

        def closed_at(self):  # noqa: ANN202
            return None

    class _Server:
        stopped = threading.Event()

        def stop_soon(self) -> None:
            self.stopped.set()

    eng, s = _Engine(), _Server()
    eng.seen -= 10
    t = threading.Thread(target=srv._watch_pages, args=(eng, s, 0.4), daemon=True)
    t.start()
    time.sleep(0.5)
    assert not s.stopped.is_set()  # still transcribing
    eng.running = False
    assert s.stopped.wait(2.0)
    assert srv._running_instance(1) is None  # nothing there


def test_closing_the_browser_ends_the_app_unless_a_page_comes_back() -> None:
    """✗ / closing the browser (/api/bye): ends like 「終了」; a reload (a new
    request within the grace) keeps it running."""
    import threading
    import time

    from whisper_diarization_suite.benchmark import server as srv

    class _Engine:
        def __init__(self) -> None:
            self.seen = time.monotonic()
            self.closed = None

        def busy(self) -> bool:
            return True  # even while transcribing: the user closed the window

        def last_seen(self) -> float:
            return self.seen

        def closed_at(self):  # noqa: ANN202
            return self.closed

        def page_reopened(self) -> None:
            self.closed = None

    class _Server:
        def __init__(self) -> None:
            self.stopped = threading.Event()

        def stop_soon(self) -> None:
            self.stopped.set()

    # reload: the page asks again within the grace -> keeps running
    eng, s = _Engine(), _Server()
    threading.Thread(target=srv._watch_pages, args=(eng, s, 0.0, 0.6), daemon=True).start()
    eng.closed = time.monotonic()
    time.sleep(0.2)
    eng.seen = time.monotonic()
    time.sleep(1.0)
    assert not s.stopped.is_set() and eng.closed is None
    # closed for good -> ends
    eng.closed = time.monotonic()
    assert s.stopped.wait(2.0)
