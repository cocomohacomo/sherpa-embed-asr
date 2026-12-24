"""benchmark/smoke_engine.py: the engine check pack_distro.ps1 runs on the packed folder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from sherpa_embed_asr.native_engine import find_library  # noqa: E402
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402

MODELS = (asr_model_dir(ROOT) / "tokens.txt").is_file()


def _smoke(*args: str) -> tuple[int, dict]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("ASR_ENGINE", None)
    proc = subprocess.run(
        [sys.executable, "-B", str(ROOT / "benchmark/smoke_engine.py"), "--root", str(ROOT), *args],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=600,
    )
    return proc.returncode, json.loads(proc.stdout.strip().splitlines()[-1])


class SmokeEngineTests(unittest.TestCase):
    @unittest.skipUnless(find_library(ROOT) is not None, "C++ library not built")
    def test_load_only_finds_the_library(self) -> None:
        rc, out = _smoke("--load-only")
        self.assertEqual((rc, out["engine"], out["ok"]), (0, "native", True))
        self.assertTrue(out["version"])

    @unittest.skipUnless(find_library(ROOT) is not None and MODELS, "C++ library or models missing")
    def test_auto_transcribes_with_the_cpp_engine(self) -> None:
        rc, out = _smoke()
        self.assertEqual((rc, out["engine"]), (0, "native"), out)
        self.assertTrue(out["text"].strip())

    def test_missing_library_fails_when_native_is_required(self) -> None:
        rc, out = _smoke("--load-only", "--root", str(ROOT / "benchmark" / "tests"))
        self.assertNotEqual(rc, 0)
        self.assertFalse(out["ok"])


if __name__ == "__main__":
    unittest.main()
