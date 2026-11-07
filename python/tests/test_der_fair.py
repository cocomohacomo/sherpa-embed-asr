"""Fair DER (speech-trimmed reference) used by the Phase 20 gate."""

from __future__ import annotations

import unittest

import numpy as np

from sherpa_embed_asr.der_fair import score_fair, trim_reference


class FairDerTests(unittest.TestCase):
    def test_trim_drops_quiet_edges(self) -> None:
        sr = 16000
        # 1 s tone in the middle of a 3 s ref turn → trimmed ≈ 1 s.
        pcm = np.zeros(3 * sr, np.float32)
        t = np.linspace(0, 1, sr, endpoint=False)
        pcm[sr : 2 * sr] = 0.2 * np.sin(2 * np.pi * 220 * t)
        ref = [(0.0, 3.0, "A")]
        trimmed = trim_reference(ref, pcm, sr=sr)
        self.assertEqual(len(trimmed), 1)
        a, b, spk = trimmed[0]
        self.assertEqual(spk, "A")
        self.assertGreater(a, 0.5)
        self.assertLess(b, 2.5)
        self.assertAlmostEqual(b - a, 1.0, delta=0.15)

    def test_fair_score_ignores_silence_miss(self) -> None:
        sr = 16000
        pcm = np.zeros(3 * sr, np.float32)
        t = np.linspace(0, 1, sr, endpoint=False)
        pcm[sr : 2 * sr] = 0.2 * np.sin(2 * np.pi * 220 * t)
        ref = [(0.0, 3.0, "A")]
        hyp = [(1.0, 2.0, "spk_0")]
        classic_miss = 2.0  # silence padded turns would miss ~2 s without trim
        fair = score_fair(ref, hyp, pcm, sr=sr, collar=0.0)
        self.assertLess(fair.missed, classic_miss * 0.25)
        self.assertLess(fair.der, 0.2)


if __name__ == "__main__":
    unittest.main()
