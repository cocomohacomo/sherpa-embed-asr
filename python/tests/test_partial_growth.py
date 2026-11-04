"""Partial cadence: geometric growth bounds re-decode work (file RTF)."""

from __future__ import annotations

import unittest

import numpy as np

from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

SR = 16000


class _Recognizer:
    def __init__(self) -> None:
        self.decoded: list[int] = []

    class _S:
        def __init__(self, owner: "_Recognizer") -> None:
            self.owner = owner
            self.result = type("R", (), {"text": "", "tokens": [], "timestamps": []})()

        def accept_waveform(self, sr: int, a: np.ndarray) -> None:
            self.owner.decoded.append(a.size)
            self.result.text = "あ"

    def create_stream(self, *_):  # noqa: ANN002
        return self._S(self)

    def decode_stream(self, s) -> None:  # noqa: ANN001
        pass


class _AlwaysSpeechVad:
    """Speech from the first window, never closes (one long utterance)."""

    def accept_waveform(self, a) -> None:  # noqa: ANN001
        pass

    def is_speech_detected(self) -> bool:
        return True

    def empty(self) -> bool:
        return True

    def flush(self) -> None:
        """The engine cuts at max_speech_sec; this fake never emits segments."""

    def reset(self) -> None:
        pass


def _run(growth: float) -> tuple[int, int, SimulateStreamingAsr]:
    cfg = AsrHarnessConfig(
        enable_diarization=False,
        punctuation="off",
        emit_partials=True,
        partial_clock="stream",
        partial_interval_sec=0.2,
        partial_growth=growth,
        early_commit_sec=0.0,
        turn_commit=False,
    )
    eng = SimulateStreamingAsr(cfg, on_event=lambda ev: None)
    rec = _Recognizer()
    eng._recognizer = rec
    eng._vad = _AlwaysSpeechVad()
    audio = np.full(20 * SR, 0.01, dtype=np.float32)
    for i in range(0, audio.size, 1600):
        eng.push_pcm(audio[i : i + 1600])
    return eng.metrics.partial_calls, sum(rec.decoded), eng


class PartialGrowthTests(unittest.TestCase):
    def test_fixed_cadence_is_quadratic(self) -> None:
        calls, decoded, _ = _run(0.0)
        self.assertGreaterEqual(calls, 90)  # one per 0.2 s of 20 s
        self.assertGreater(decoded, 8 * 20 * SR)

    def test_growth_bounds_partial_work(self) -> None:
        calls, decoded, eng = _run(1.0)
        self.assertLessEqual(calls, 8)  # 0.2, 0.4, … 12.8 s
        # ≤ (1 + 1/growth) x the utterance (final decode) length.
        self.assertLessEqual(decoded, 2 * 20 * SR)
        self.assertGreater(calls, 0)
        eng.metrics.clear_run()
        self.assertEqual(eng.metrics.partial_calls, 0)

    def test_growth_from_json_default_off(self) -> None:
        self.assertEqual(AsrHarnessConfig().partial_growth, 0.0)


if __name__ == "__main__":
    unittest.main()
