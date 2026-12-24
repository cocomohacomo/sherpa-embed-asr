"""A speaker only text-less pieces created is retracted (no phantom ids).

Labels come before decoding (labeling also cuts the pieces), so noise that
embeds as a new voice registered a speaker that never said anything: a gap
in the numbering (spk_0, spk_2), an inflated speaker_count and noise in the
session history. The engine now undoes such a speaker when the job's text is
known, before any of its events.
"""

from __future__ import annotations

import copy
import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer, SegmentAnalysis
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
SR = 16000
WAVS = asr_model_dir(REPO) / "test_wavs"


def _unit(seed: int, dim: int = 16) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _label(c: OnlineSpeakerClusterer, emb: np.ndarray, t0: float, sec: float = 2.0) -> str:
    n = int(sec * SR)
    a = SegmentAnalysis(np.zeros(n, np.float32), SR, [(0, n)], [emb], [], None, None)
    return c.label_analyzed(a, t0)[0].speaker


def _state(c: OnlineSpeakerClusterer) -> dict:
    return {
        "protos": [(p.spk_id, p.centroid.tolist(), p.weight, p.last_end) for p in c._prototypes],
        "history": [(h[0], h[1], h[2].tolist(), h[3], h[4], h[5]) for h in c._history],
        "micro": [m.tolist() for m in c._micro],
        "mu": (None if c._mu_sum is None else c._mu_sum.tolist(), c._mu_w, c._mu_n),
        "next_id": c._next_id,
        "last": (c._last_spk, c._last_end),
    }


def _rounded(x):  # noqa: ANN001, ANN202
    if isinstance(x, float):
        return round(x, 9)
    if isinstance(x, (list, tuple)):
        return [_rounded(v) for v in x]
    return x


def _close(a: dict, b: dict) -> bool:
    """Equal up to float rounding ((sum + e) - e is not bit-identical to sum)."""
    return _rounded(list(a.items())) == _rounded(list(b.items()))


class RetractTests(unittest.TestCase):
    def _clusterer(self) -> OnlineSpeakerClusterer:
        c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, change_detection=False, trim_silence_db=0, min_new_speaker_sec=0.6, expected_speakers=0, relabel_absorb_share=0.0))
        for k in range(4):  # one established voice, long pieces (micro-cluster + session mean)
            self.assertEqual(_label(c, _unit(1), 2.5 * k), "spk_0")
        return c

    def test_retract_restores_the_state(self) -> None:
        c = self._clusterer()
        before = copy.deepcopy(_state(c))
        spk = _label(c, _unit(99), 20.0)  # noise: a new voice
        self.assertEqual(spk, "spk_1")
        (created,) = c.created_speakers()
        self.assertEqual(c.retract(*created), {})
        self.assertTrue(_close(_state(c), before))
        self.assertEqual(_label(c, -_unit(1), 30.0), "spk_1")  # next (opposite) voice: no gap

    def test_refused_when_used_since(self) -> None:
        c = self._clusterer()
        _label(c, _unit(99), 20.0)
        (created,) = c.created_speakers()
        self.assertEqual(_label(c, _unit(99), 23.0), "spk_1")  # the same "noise" again
        self.assertIsNone(c.retract(*created))
        self.assertEqual(c.speaker_count, 2)

    def test_refused_when_a_newer_id_is_not_movable(self) -> None:
        c = self._clusterer()
        _label(c, _unit(98), 20.0)
        first = c.created_speakers()[0]
        _label(c, _unit(97), 23.0)
        self.assertIsNone(c.retract(*first))  # spk_2 exists and may not move: no gap

    def test_newer_ids_of_the_same_job_move_down(self) -> None:
        c = self._clusterer()
        n = int(2 * SR)
        a = SegmentAnalysis(np.zeros(2 * n, np.float32), SR, [(0, n), (n, 2 * n)], [_unit(98), -_unit(1)], [], None, None)
        self.assertEqual([p.speaker for p in c.label_analyzed(a, 20.0)], ["spk_1", "spk_2"])
        (noise, uses), voice = c.created_speakers()
        self.assertEqual(c.retract(noise, uses, dict([voice])), {"spk_2": "spk_1"})
        self.assertEqual([p.spk_id for p in c._prototypes], ["spk_0", "spk_1"])
        self.assertEqual({h[3] for h in c._history}, {"spk_0", "spk_1"})
        self.assertEqual(c._last_spk, "spk_1")
        self.assertEqual(_label(c, -_unit(1), 30.0), "spk_1")  # the voice keeps its (new) id

    def test_deferred_soft_cap_keeps_real_voices_apart(self) -> None:
        c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, change_detection=False, trim_silence_db=0, soft_cap=2, min_new_speaker_sec=0.6, expected_speakers=0, relabel_absorb_share=0.0))
        c.defer_soft_cap = True
        _label(c, _unit(1), 0.0)
        _label(c, -_unit(1), 3.0)
        c.enforce_soft_cap()
        _label(c, _unit(99), 6.0)  # noise: a third prototype over the cap, not merged yet
        self.assertEqual(c.speaker_count, 3)
        (created,) = c.created_speakers()
        self.assertEqual(c.retract(*created), {})
        c.enforce_soft_cap()
        self.assertEqual([p.spk_id for p in c._prototypes], ["spk_0", "spk_1"])  # nothing merged

    def test_refused_after_relabel_rebuild(self) -> None:
        c = self._clusterer()
        _label(c, _unit(99), 20.0)
        (created,) = c.created_speakers()
        c._apply_relabel([(h[0], h[1], h[3], h[3]) for h in c._history])
        self.assertIsNone(c.retract(*created))


def _burst_wav(path: Path) -> None:
    """Speaker A, reversed speech (a 'voice' that decodes to nothing), speaker B."""
    from sherpa_embed_asr.audio_io import read_wav_mono

    a1, a2, a4 = (read_wav_mono(WAVS / f"{k}.wav") for k in (1, 2, 4))
    sil = np.zeros(SR, np.float32)
    pcm = np.concatenate([a1, sil, a4[8000:32000][::-1], sil, a2])
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


@unittest.skipUnless(
    (WAVS / "1.wav").is_file()
    and (REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx").is_file()
    and importlib.util.find_spec("sherpa_onnx") is not None,
    "ASR / embedding models not fetched",
)
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.wav = Path(cls.tmp.name) / "burst.wav"
        _burst_wav(cls.wav)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _speakers(self) -> list[str]:
        from test_native_abi import _rows_python

        return [r[4] for r in _rows_python(self.wav) if r[0] == "final"]

    def test_no_gap_in_the_numbering(self) -> None:
        self.assertEqual(sorted(set(self._speakers())), ["spk_0", "spk_1"])

    def test_without_retraction_the_noise_still_takes_no_id(self) -> None:
        """The 1.5 s noise piece is below min_new_speaker_sec (2 s,
        docs/DIAR_OVERCOUNT.md): it never opens a speaker, retraction or
        not (the retraction itself: RetractTests)."""
        from sherpa_embed_asr.pipeline.stages import JobStagesMixin

        real = JobStagesMixin._retract_textless_speakers
        JobStagesMixin._retract_textless_speakers = lambda self, job: None
        try:
            self.assertEqual(sorted(set(self._speakers())), ["spk_0", "spk_1"])
        finally:
            JobStagesMixin._retract_textless_speakers = real

    def test_native_matches_python(self) -> None:
        from native_build import binary, has_sherpa
        from test_native_abi import _rows_native, _rows_python

        if binary("asr_events_jsonl") is None or not has_sherpa():
            self.skipTest("native ASR build missing")
        # Also covers the short-text filter length (「アウェー」 = 3 like python).
        self.assertEqual(_rows_native(self.wav), _rows_python(self.wav))


if __name__ == "__main__":
    unittest.main()
