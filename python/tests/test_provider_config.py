"""Provider string helpers: cpu is the only provider."""

from __future__ import annotations

import unittest
from pathlib import Path

from sherpa_embed_asr.pipeline import provider_base, resolve_provider_string


class ProviderConfigTests(unittest.TestCase):
    def test_provider_base(self) -> None:
        self.assertEqual(provider_base("cpu"), "cpu")
        self.assertEqual(provider_base("CPU:anything"), "cpu")

    def test_resolve_leaves_the_provider_as_given(self) -> None:
        root = Path("D:/DX/sherpa-embed-asr")
        self.assertEqual(resolve_provider_string("cpu", root), "cpu")


if __name__ == "__main__":
    unittest.main()
