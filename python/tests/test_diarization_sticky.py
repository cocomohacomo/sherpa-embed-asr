"""Phase 8: sticky gap reuse and threshold wiring."""

from __future__ import annotations

import unittest

import numpy as np

from sherpa_embed_asr.diarization import (
    DiarizationConfig,
    OnlineSpeakerClusterer,
    _l2_normalize,
)


class StickyGapTests(unittest.TestCase):
    def _clusterer(self, **kwargs: float | int) -> OnlineSpeakerClusterer:
        defaults = dict(
            enabled=True,
            similarity_threshold=0.55,
            sticky_similarity=0.35,
            speaker_gap_seconds=2.0,
            soft_cap=32,
            min_new_speaker_sec=0.6,  # short synthetic pieces: no over-count guards
            expected_speakers=0,
        )
        defaults.update(kwargs)
        return OnlineSpeakerClusterer(DiarizationConfig(**defaults))  # type: ignore[arg-type]

    def _feed(
        self,
        clusterer: OnlineSpeakerClusterer,
        vec: np.ndarray,
        t0: float,
        t1: float,
    ) -> str:
        unit = _l2_normalize(np.asarray(vec, dtype=np.float32))

        def _embed(_pcm, _sr=16000):  # noqa: ANN001
            return unit

        clusterer._embedder = _embed
        # assign() ignores pcm when embedder is set; pass dummy.
        return clusterer.assign(np.zeros(1600, dtype=np.float32), t0, t1)

    def test_a_voice_known_from_one_word_takes_the_next_long_piece(self) -> None:
        """unsettled_similarity: below the usual threshold, only while the
        speaker has less than min_new_speaker_sec of speech."""
        base, near, far = np.eye(8, dtype=np.float32)[:3]
        near, far = base * 0.45 + near * 0.893, base * 0.2 + far * 0.98  # cosines 0.45, 0.2
        kw = dict(min_new_speaker_sec=2.0, unsettled_similarity=0.4)
        for first_sec, piece, want in (
            (0.6, near, "spk_0"),  # the opening word, then the same voice
            (0.6, far, "spk_1"),  # ... then another voice
            (3.0, near, "spk_1"),  # a settled speaker: the usual threshold
        ):
            with self.subTest(first_sec=first_sec, want=want):
                c = self._clusterer(**kw)
                self._feed(c, base, 0.0, first_sec)
                self.assertEqual(self._feed(c, piece, first_sec + 0.6, first_sec + 4.0), want)
        c = self._clusterer(**{**kw, "unsettled_similarity": 0.0})  # off
        self._feed(c, base, 0.0, 0.6)
        self.assertEqual(self._feed(c, near, 1.2, 4.6), "spk_1")

    def test_sticky_reuses_last_within_gap(self) -> None:
        """Near-match below main threshold still sticks within gap."""
        clusterer = self._clusterer(
            similarity_threshold=0.80,
            sticky_similarity=0.40,
            speaker_gap_seconds=2.0,
        )
        base = np.zeros(8, dtype=np.float32)
        base[0] = 1.0
        near = np.zeros(8, dtype=np.float32)
        near[0] = 0.70
        near[1] = 0.71  # cosine to base ≈ 0.70 / sqrt(0.7^2+0.71^2) ≈ 0.70
        spk0 = self._feed(clusterer, base, 0.0, 0.5)
        spk1 = self._feed(clusterer, near, 0.8, 1.3)
        self.assertEqual(spk0, spk1)
        self.assertEqual(clusterer.speaker_count, 1)

    def test_new_speaker_after_gap_when_dissimilar(self) -> None:
        clusterer = self._clusterer(
            similarity_threshold=0.55,
            sticky_similarity=0.40,
            speaker_gap_seconds=0.3,
        )
        a = np.zeros(8, dtype=np.float32)
        a[0] = 1.0
        b = np.zeros(8, dtype=np.float32)
        b[1] = 1.0  # orthogonal → sim 0
        # Phase 11: ≥ min_new_speaker_sec (1.0 s) may open a new speaker.
        spk_a = self._feed(clusterer, a, 0.0, 1.2)
        spk_b = self._feed(clusterer, b, 2.0, 3.2)
        self.assertNotEqual(spk_a, spk_b)
        self.assertEqual(clusterer.speaker_count, 2)

    def test_short_dissimilar_piece_goes_to_nearest(self) -> None:
        """Sub-second blips cannot open a speaker (noisy embedding)."""
        clusterer = self._clusterer(speaker_gap_seconds=0.3)
        a = np.zeros(8, dtype=np.float32)
        a[0] = 1.0
        b = np.zeros(8, dtype=np.float32)
        b[1] = 1.0
        spk_a = self._feed(clusterer, a, 0.0, 1.2)
        spk_b = self._feed(clusterer, b, 2.0, 2.5)
        self.assertEqual(spk_a, spk_b)
        self.assertEqual(clusterer.speaker_count, 1)

    def test_config_defaults(self) -> None:
        # Component = product default (config_schema.json; CAM++ calibration
        # 0.45 / 0.30 since Phase 14, Phase 8 ERes2Net used 0.35 / 0.20).
        cfg = DiarizationConfig()
        self.assertEqual((cfg.similarity_threshold, cfg.sticky_similarity), (0.45, 0.30))
        self.assertLessEqual(cfg.sticky_similarity, cfg.similarity_threshold)
        self.assertGreaterEqual(cfg.speaker_gap_seconds, 2.0)


if __name__ == "__main__":
    unittest.main()
