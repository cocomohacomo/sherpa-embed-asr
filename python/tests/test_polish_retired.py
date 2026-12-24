"""The in-process LLM polish is retired (0.20.0, docs/LLM_INTERFACE.md):
polish_level is accepted and ignored by the Python engine, with a diagnostic."""

from __future__ import annotations

import unittest
from pathlib import Path
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
ASR = asr_model_dir(REPO) / "tokens.txt"


class PolishRetiredTests(unittest.TestCase):
    def test_no_polish_module(self) -> None:
        with self.assertRaises(ImportError):
            import sherpa_embed_asr.polish  # noqa: F401

    def test_config_has_no_polish_block(self) -> None:
        from sherpa_embed_asr.pipeline import AsrHarnessConfig

        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json")
        self.assertFalse(hasattr(cfg, "polish"))
        self.assertEqual(cfg.polish_level, "off")

    @unittest.skipUnless(ASR.is_file(), "JA models required")
    def test_polish_level_warns_and_emits_nothing(self) -> None:
        import numpy as np

        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json")
        cfg.polish_level = "keba"
        cfg.emit_partials = False
        events: list[dict] = []
        eng = SimulateStreamingAsr(cfg.resolve(REPO), on_event=events.append)
        eng.init()
        try:
            self.assertIn("polish_retired", [d.code for d in eng.diagnostics])
            eng.push_pcm(np.zeros(16000, np.float32))
            eng.flush()
        finally:
            eng.close()
        self.assertFalse([e for e in events if e.get("type") in ("polished", "summary")])


if __name__ == "__main__":
    unittest.main()
