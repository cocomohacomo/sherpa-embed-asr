"""Unit tests for suite-mirrored DER scoring."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sherpa_embed_asr.der import (
    parse_rttm,
    score_diarization,
    score_regions,
    turns_to_rttm,
)
from sherpa_embed_asr.der_eval import parse_reference_json
from sherpa_embed_asr.metrics import RtfAccumulator


class DerScoreTests(unittest.TestCase):
    def test_identical_zero_der(self) -> None:
        ref = [(0.0, 1.0, "A"), (1.0, 2.0, "B")]
        hyp = [(0.0, 1.0, "spk_0"), (1.0, 2.0, "spk_1")]
        score = score_diarization(ref, hyp)
        self.assertAlmostEqual(score.der, 0.0, places=5)
        self.assertEqual(score.reference_speakers, 2)
        self.assertEqual(score.hypothesis_speakers, 2)

    def test_full_miss(self) -> None:
        ref = [(0.0, 1.0, "A")]
        hyp: list[tuple[float, float, str]] = []
        score = score_diarization(ref, hyp)
        self.assertAlmostEqual(score.der, 1.0, places=5)
        self.assertAlmostEqual(score.missed, 1.0, places=5)

    def test_confusion(self) -> None:
        # Same timeline, but hyp swaps labels across a cut — mapping
        # can still recover a perfect 1:1 if each hyp id maps once.
        ref = [(0.0, 1.0, "A"), (1.0, 2.0, "B")]
        hyp = [(0.0, 1.0, "x"), (1.0, 2.0, "x")]
        score = score_diarization(ref, hyp)
        self.assertGreater(score.der, 0.0)
        self.assertEqual(score.hypothesis_speakers, 1)

    def test_regions_and_rttm_roundtrip(self) -> None:
        ref = [(0.0, 1.0, "A"), (0.5, 1.5, "B")]
        hyp = [(0.0, 1.0, "s0"), (0.5, 1.5, "s1")]
        regions = score_regions(ref, hyp)
        self.assertIn("der", regions.all.to_dict())
        self.assertGreaterEqual(regions.detection.reference_seconds, 0.0)
        text = turns_to_rttm(ref, file_id="demo")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.rttm"
            path.write_text(text, encoding="utf-8")
            parsed = parse_rttm(path)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][2], "A")

    def test_reference_json_and_combined_rtf(self) -> None:
        payload = {
            "turns": [
                {"start": 0.0, "end": 1.0, "speaker": "A"},
                {"start": 1.0, "end": 2.0, "speaker": "B"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.json"
            path.write_text(
                __import__("json").dumps(payload), encoding="utf-8"
            )
            turns = parse_reference_json(path)
        self.assertEqual(len(turns), 2)
        acc = RtfAccumulator()
        acc.add(audio_sec=2.0, wall_sec=0.4)
        acc.add_diarization_wall(0.1)
        self.assertAlmostEqual(acc.rtf, 0.2, places=5)
        self.assertAlmostEqual(acc.rtf_combined, 0.25, places=5)
        self.assertTrue(acc.summary()["passes_combined_rtf_lt_1"])


if __name__ == "__main__":
    unittest.main()

