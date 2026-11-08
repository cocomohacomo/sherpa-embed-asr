"""Phase 21: session embedding cache smoke + schema defaults."""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

from sherpa_embed_asr.config_schema import default as schema_default
from sherpa_embed_asr.diarization import DiarizationConfig

REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "build" / "embed_cache_smoke"


class EmbedCacheSchemaTests(unittest.TestCase):
    def test_schema_defaults(self) -> None:
        self.assertIs(schema_default("diarization_embed_cache"), True)
        self.assertEqual(schema_default("diarization_embed_cache_max"), 512)
        self.assertIs(schema_default("diarization_asr_parallel"), True)
        cfg = DiarizationConfig()
        self.assertTrue(cfg.embed_cache)
        self.assertEqual(cfg.embed_cache_max, 512)


@unittest.skipUnless(SMOKE.is_file(), "build/embed_cache_smoke not built")
class EmbedCacheSmokeTests(unittest.TestCase):
    def test_smoke_binary(self) -> None:
        env = os.environ.copy()
        lib = REPO / "build"
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib}:{prev}" if prev else str(lib)
        r = subprocess.run(
            [str(SMOKE)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(REPO),
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr + r.stdout)
        self.assertIn("ok calls=", r.stdout)


if __name__ == "__main__":
    unittest.main()
