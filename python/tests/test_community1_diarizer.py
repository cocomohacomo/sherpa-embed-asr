"""Unit tests for vendored community-1 diarization (no huge ONNX required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from sherpa_embed_asr.community1.activity import speaker_spans
from sherpa_embed_asr.community1.batch import Community1BatchResult
from sherpa_embed_asr.community1.features import flat_mono_f32, log_mel_fbank
from sherpa_embed_asr.community1.labeler import Community1OnlineLabeler, _to_spk
from sherpa_embed_asr.community1.models import (
    missing_files,
    models_ready,
)
from sherpa_embed_asr.community1.streaming import Community1Config
from sherpa_embed_asr.pipeline import AsrHarnessConfig


class Community1UnitTests(unittest.TestCase):
    def test_to_spk_mapping(self) -> None:
        self.assertEqual(_to_spk("SPEAKER_00"), "spk_0")
        self.assertEqual(_to_spk("SPEAKER_02"), "spk_2")
        self.assertEqual(_to_spk("spk_1"), "spk_1")

    def test_models_missing_in_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(models_ready(tmp))
            self.assertIn(
                "segmentation-community-1.onnx",
                missing_files(tmp),
            )

    def test_config_caps_speakers(self) -> None:
        cfg = Community1Config(max_speakers=99)
        self.assertEqual(cfg.max_speakers, 3)

    def test_flat_mono_and_fbank(self) -> None:
        pcm = np.random.randn(16000).astype(np.float32) * 0.01
        flat = flat_mono_f32(pcm, 16000)
        self.assertEqual(flat.dtype, np.float32)
        feats = log_mel_fbank(flat, 16000)
        self.assertEqual(feats.shape[1], 80)

    def test_speaker_spans_shape(self) -> None:
        # Fake powerset logits: prefer class 1 (speaker 0 only).
        logits = np.zeros((20, 7), dtype=np.float32)
        logits[:, 1] = 5.0
        spans = speaker_spans(logits, duration=2.0)
        self.assertIn(0, spans)

    def test_batch_result_dict(self) -> None:
        res = Community1BatchResult(
            turns=[(0.0, 1.0, "spk_0")],
            elapsed_sec=0.5,
            audio_sec=2.0,
            slice_seconds=0.0,
            model_dir="x",
            similarity_threshold=0.2,
            speaker_embedding="encoder_mean",
        )
        self.assertAlmostEqual(res.rtf, 0.25)
        self.assertEqual(res.to_dict()["backend"], "community1")

    def test_labeler_falls_back_without_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lab = Community1OnlineLabeler(model_dir=tmp)
            self.assertEqual(lab.backend_name, "embedding_fallback")
            spk = lab.assign(np.zeros(1600, dtype=np.float32), 0.0, 0.1)
            self.assertTrue(str(spk).startswith("spk_"))

    def test_asr_config_default_backend(self) -> None:
        cfg = AsrHarnessConfig()
        self.assertEqual(cfg.diarization_backend, "embedding")
        self.assertAlmostEqual(cfg.diarization_similarity, 0.45)

    def test_asr_diarization_json(self) -> None:
        root = Path(__file__).resolve().parents[2]
        path = root / "configs" / "asr_diarization.json"
        if not path.is_file():
            self.skipTest("config missing")
        cfg = AsrHarnessConfig.from_json(path)
        self.assertTrue(cfg.enable_diarization)
        self.assertEqual(cfg.diarization_backend, "embedding")

    def test_env_backend_opt_in(self) -> None:
        import os
        from unittest import mock

        cfg = AsrHarnessConfig()
        with mock.patch.dict(
            os.environ, {"ASR_DIARIZATION_BACKEND": "community1"}
        ):
            resolved = cfg.resolve(Path("."))
        self.assertEqual(resolved.diarization_backend, "community1")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASR_DIARIZATION_BACKEND", None)
            resolved2 = cfg.resolve(Path("."))
        self.assertEqual(resolved2.diarization_backend, "embedding")


class Community1ModelIntegration(unittest.TestCase):
    """Runs only when models/diarization ONNX is present."""

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[2]
        cls.model_dir = root / "models" / "diarization"
        cls.ready = models_ready(cls.model_dir)

    def test_short_pcm_diarize(self) -> None:
        if not self.ready:
            self.skipTest("community-1 models not fetched")
        from sherpa_embed_asr.native_runtime import ort_coexistence

        compat = ort_coexistence()
        if not compat["ok"]:  # same gate as build_diarizer (falls back to embedding)
            self.skipTest(f"pip onnxruntime cannot coexist with sherpa's: {compat['reason']}")
        from sherpa_embed_asr.community1 import diarize_pcm_community1

        # 12 s of low-level noise — should not crash.
        pcm = (np.random.randn(12 * 16000) * 0.001).astype(np.float32)
        res = diarize_pcm_community1(
            pcm, model_dir=self.model_dir, slice_seconds=0.0
        )
        self.assertGreaterEqual(res.audio_sec, 11.0)
        self.assertLess(res.rtf, 1.0)


if __name__ == "__main__":
    unittest.main()
