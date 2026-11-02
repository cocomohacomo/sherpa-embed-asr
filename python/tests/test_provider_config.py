"""Provider string helpers (openvino:config must not be stripped)."""

from __future__ import annotations

import unittest
from pathlib import Path

from sherpa_embed_asr.pipeline import provider_base, resolve_provider_string


class ProviderConfigTests(unittest.TestCase):
    def test_provider_base_strips_only_for_compare(self) -> None:
        self.assertEqual(
            provider_base("openvino:configs/openvino-cpu.config"),
            "openvino",
        )
        self.assertEqual(provider_base("cpu"), "cpu")

    def test_resolve_keeps_openvino_config_and_absolutizes(
        self,
    ) -> None:
        root = Path("D:/DX/sherpa-embed-asr").resolve()
        out = resolve_provider_string(
            "openvino:configs/openvino-cpu.config", root
        )
        self.assertTrue(out.startswith("openvino:"))
        cfg = out.split(":", 1)[1]
        self.assertTrue(Path(cfg).is_absolute())
        self.assertTrue(cfg.replace("\\", "/").endswith(
            "configs/openvino-cpu.config"
        ))

    def test_resolve_leaves_cpu_unchanged(self) -> None:
        root = Path("D:/DX/sherpa-embed-asr")
        self.assertEqual(resolve_provider_string("cpu", root), "cpu")


if __name__ == "__main__":
    unittest.main()
