"""Early commit finds pauses in noise (early_commit_quiet_rel)."""

from __future__ import annotations

import unittest

import numpy as np

from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

SR = 16000


class _Recognizer:
    class _S:
        def __init__(self) -> None:
            self.result = type("R", (), {"text": "", "tokens": [], "timestamps": []})()

        def accept_waveform(self, sr: int, a: np.ndarray) -> None:
            self.result.text = "あ"

    def create_stream(self, *_):  # noqa: ANN002
        return self._S()

    def decode_stream(self, s) -> None:  # noqa: ANN001
        pass


class _AlwaysSpeechVad:
    """Noise keeps Silero "in speech": one open utterance, no VAD close."""

    def accept_waveform(self, a) -> None:  # noqa: ANN001
        pass

    def is_speech_detected(self) -> bool:
        return True

    def empty(self) -> bool:
        return True

    def reset(self) -> None:
        pass


def _noisy_with_pause(pause_at: float, total: float) -> np.ndarray:
    """Loud 'speech' over a noise floor; a 0.4 s pause only ~15 dB down."""
    rng = np.random.default_rng(0)
    t = np.arange(int(total * SR)) / SR
    speech = 0.3 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    gate = np.ones_like(t)
    gate[(t >= pause_at) & (t < pause_at + 0.4)] = 0.0
    noise = 0.03 * rng.standard_normal(t.size)  # ~SNR 15-20 dB
    return (speech * gate + noise).astype(np.float32)


def _first_cut(rel: float) -> tuple[float, float] | None:
    """(cut time, stream position when the cut happened) of the first commit."""
    cfg = AsrHarnessConfig(
        enable_diarization=False,
        punctuation="off",
        emit_partials=False,
        turn_commit=False,
        early_commit_sec=8.0,
        early_commit_quiet_rel=rel,
    )
    eng = SimulateStreamingAsr(cfg, on_event=lambda ev: None)
    eng._recognizer = _Recognizer()
    eng._vad = _AlwaysSpeechVad()
    audio = _noisy_with_pause(5.0, 13.0)
    for i in range(0, audio.size, 1600):
        eng.push_pcm(audio[i : i + 1600])
        if eng._committed:
            return eng._committed / SR, eng._ring.end / SR
    return None


class EarlyCommitNoiseTests(unittest.TestCase):
    def test_default_is_adaptive(self) -> None:
        self.assertAlmostEqual(AsrHarnessConfig().early_commit_quiet_rel, 0.5)

    def test_adaptive_cuts_at_the_noisy_pause_without_waiting(self) -> None:
        got = _first_cut(0.5)
        self.assertIsNotNone(got)
        cut, at = got
        self.assertGreaterEqual(cut, 5.0)
        self.assertLessEqual(cut, 5.4)
        # Accepted as a real pause as soon as the utterance reaches 8 s.
        self.assertLess(at, 8.5)

    def test_fixed_db_waits_for_the_forced_cut(self) -> None:
        # 35 dB below p90 never happens in noise: no pause is accepted and
        # the commit waits for the forced 1.5 x 8 s (the open utterance —
        # and its final decode — grows to 12 s).
        got = _first_cut(0.0)
        self.assertIsNotNone(got)
        _cut, at = got
        self.assertGreaterEqual(at, 12.0)


if __name__ == "__main__":
    unittest.main()
