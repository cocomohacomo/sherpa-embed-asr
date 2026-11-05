"""der.score_diarization collar: boundary frames are not scored."""

from __future__ import annotations

import unittest

from sherpa_embed_asr.der import score_diarization


class CollarTests(unittest.TestCase):
    def test_boundary_shift_is_forgiven(self) -> None:
        ref = [(0.0, 5.0, "A"), (5.0, 10.0, "B")]
        hyp = [(0.0, 5.2, "x"), (5.2, 10.0, "y")]  # change 0.2 s late
        plain = score_diarization(ref, hyp)
        self.assertGreater(plain.confusion, 0.1)
        self.assertAlmostEqual(score_diarization(ref, hyp, collar=0.25).confusion, 0.0, places=6)

    def test_wrong_speaker_still_counts(self) -> None:
        ref = [(0.0, 5.0, "A"), (5.0, 10.0, "B")]
        hyp = [(0.0, 10.0, "x")]
        self.assertGreater(score_diarization(ref, hyp, collar=0.25).confusion, 4.0)


if __name__ == "__main__":
    unittest.main()
