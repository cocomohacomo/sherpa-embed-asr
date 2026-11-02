"""Every non-Python file inside the package is listed as package data."""

from __future__ import annotations

import fnmatch
import unittest
from pathlib import Path

PY = Path(__file__).resolve().parents[1]
PKG = PY / "sherpa_embed_asr"


class PackageDataTests(unittest.TestCase):
    def test_data_files_ship_in_the_wheel(self) -> None:
        try:
            import tomllib
        except ImportError:  # Python 3.10
            self.skipTest("tomllib needs Python 3.11+")
        conf = tomllib.loads((PY / "pyproject.toml").read_text(encoding="utf-8"))
        globs = conf["tool"]["setuptools"]["package-data"]["sherpa_embed_asr"]
        missing = []
        for f in PKG.rglob("*"):
            if not f.is_file() or f.suffix in (".py", ".pyc") or "__pycache__" in f.parts:
                continue
            rel = f.relative_to(PKG).as_posix()
            if not any(fnmatch.fnmatch(rel, g) for g in globs):
                missing.append(rel)
        self.assertEqual(missing, [], "add these to [tool.setuptools.package-data] in python/pyproject.toml")


if __name__ == "__main__":
    unittest.main()
