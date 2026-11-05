"""Unit tests for suite-mirrored CER normalizer / EditOps."""

from __future__ import annotations

import unittest

from sherpa_embed_asr.cer import (
    character_error_ops,
    character_error_rate,
    is_pure_backchannel_text,
    normalize_for_cer,
)


class CerNormalizeTests(unittest.TestCase):
    def test_nfkc_and_punct(self) -> None:
        self.assertEqual(
            normalize_for_cer("こんにちは、世界！"),
            "こんにちは世界",
        )
        self.assertEqual(
            normalize_for_cer("ＡＢＣ 123"),
            "ABC123",
        )

    def test_identical(self) -> None:
        ops = character_error_ops("今日は良い天気です", "今日は良い天気です")
        self.assertEqual(ops.cer, 0.0)
        self.assertEqual(ops.distance, 0)

    def test_substitution(self) -> None:
        # 泣→鳴 is one sub after normalize
        ops = character_error_ops("泣きながら", "鳴きながら")
        self.assertEqual(ops.sub, 1)
        self.assertAlmostEqual(ops.cer, 1.0 / 5.0)

    def test_empty_ref(self) -> None:
        self.assertEqual(character_error_rate("", ""), 0.0)
        self.assertEqual(character_error_rate("", "あ"), 1.0)

    def test_backchannel(self) -> None:
        self.assertTrue(is_pure_backchannel_text("うんうん"))
        self.assertFalse(is_pure_backchannel_text("うん、そうですね今日は"))


class DiarizationSoftCapTests(unittest.TestCase):
    def test_unbounded_exceeds_suite_three(self) -> None:
        import numpy as np

        from sherpa_embed_asr.diarization import (
            DiarizationConfig,
            OnlineSpeakerClusterer,
        )

        cfg = DiarizationConfig(
            enabled=True,
            max_speakers=0,
            soft_cap=16,
            similarity_threshold=0.99,  # force new speakers
            # this test is about the count, not the over-count guards
            min_new_speaker_sec=0.6, expected_speakers=0,
        )
        clusterer = OnlineSpeakerClusterer(cfg)
        rng = np.random.default_rng(0)
        ids = set()
        for i in range(8):
            # Distinct tones → distinct fingerprints.
            t = np.linspace(0, 1, 16000, dtype=np.float32)
            pcm = np.sin(2 * np.pi * (200 + i * 150) * t).astype(np.float32)
            pcm += 0.01 * rng.standard_normal(pcm.shape).astype(np.float32)
            spk = clusterer.assign(pcm, float(i), float(i) + 1.0)
            ids.add(spk)
        self.assertGreater(len(ids), 3, "must exceed suite hard cap of 3")
        self.assertLessEqual(clusterer.speaker_count, 16)


if __name__ == "__main__":
    unittest.main()
