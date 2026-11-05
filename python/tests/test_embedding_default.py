"""Default speaker embedding (ERes2NetV2) and the CAM++ fallback for older installs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sherpa_embed_asr.config_schema import default
from sherpa_embed_asr.pipeline.config import (
    EMBEDDING_DEFAULT_NAME,
    EMBEDDING_FALLBACK_NAME,
    embedding_with_fallback,
)


class EmbeddingDefaultTests(unittest.TestCase):
    def test_schema_default_is_eres2netv2(self) -> None:
        self.assertEqual(Path(default("embedding_model")).name, EMBEDDING_DEFAULT_NAME)

    def test_fallback_to_campplus_when_the_default_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            want = d / EMBEDDING_DEFAULT_NAME
            self.assertEqual(embedding_with_fallback(str(want)), str(want))  # neither: unchanged
            (d / EMBEDDING_FALLBACK_NAME).write_bytes(b"x")
            self.assertEqual(embedding_with_fallback(str(want)), str(d / EMBEDDING_FALLBACK_NAME))
            want.write_bytes(b"x")
            self.assertEqual(embedding_with_fallback(str(want)), str(want))  # default present
            other = d / "custom.onnx"
            self.assertEqual(embedding_with_fallback(str(other)), str(other))  # explicit path: as given


if __name__ == "__main__":
    unittest.main()
