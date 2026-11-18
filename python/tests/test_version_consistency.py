"""One version everywhere: CMake project, Python package metadata and
__version__, the C# assembly, and the minimum the C example asks for."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class VersionTests(unittest.TestCase):
    def test_versions_agree(self) -> None:
        cmake = re.search(r"project\(sherpa_embed_asr VERSION ([0-9.]+)", (REPO / "CMakeLists.txt").read_text()).group(1)
        py = re.search(r'^version = "([0-9.]+)"', (REPO / "python/pyproject.toml").read_text(), re.M).group(1)
        init = re.search(r'__version__ = "([0-9.]+)"', (REPO / "python/sherpa_embed_asr/__init__.py").read_text()).group(1)
        cs = re.search(r"<Version>([0-9.]+)</Version>",
                       (REPO / "csharp/SherpaEmbedAsr/SherpaEmbedAsr.csproj").read_text()).group(1)
        self.assertEqual({cmake, py, init, cs}, {cmake}, (cmake, py, init, cs))
        # the package config is SameMinorVersion: the example must ask for this major.minor
        want = re.search(r"find_package\(sherpa_embed_asr ([0-9.]+)", (REPO / "examples/c/CMakeLists.txt").read_text()).group(1)
        self.assertEqual(want, ".".join(cmake.split(".")[:2]))


if __name__ == "__main__":
    unittest.main()
