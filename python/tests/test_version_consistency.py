"""One version everywhere: CMake project, Python package metadata and
__version__, the C# assembly, and the minimum the C example asks for."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


class VersionTests(unittest.TestCase):
    def test_versions_agree(self) -> None:
        cmake = re.search(
            r"project\(sherpa_embed_asr VERSION ([0-9.]+)",
            (REPO / "CMakeLists.txt").read_text(encoding="utf-8"),
        ).group(1)
        py = re.search(
            r'^version = "([0-9.]+)"',
            (REPO / "python/pyproject.toml").read_text(encoding="utf-8"),
            re.M,
        ).group(1)
        init = re.search(
            r'__version__ = "([0-9.]+)"',
            (REPO / "python/sherpa_embed_asr/__init__.py").read_text(encoding="utf-8"),
        ).group(1)
        cs = re.search(
            r"<Version>([0-9.]+)</Version>",
            (REPO / "csharp/SherpaEmbedAsr/SherpaEmbedAsr.csproj").read_text(encoding="utf-8"),
        ).group(1)
        self.assertEqual({cmake, py, init, cs}, {cmake}, (cmake, py, init, cs))
        # the C example asks for a minimum; the package must satisfy it under the
        # package config's compatibility rule
        root = (REPO / "CMakeLists.txt").read_text(encoding="utf-8")
        rule = re.search(r"COMPATIBILITY (\w+)", root).group(1)
        want = re.search(
            r"find_package\(sherpa_embed_asr ([0-9.]+)",
            (REPO / "examples/c/CMakeLists.txt").read_text(encoding="utf-8"),
        ).group(1)
        have = tuple(int(x) for x in cmake.split("."))
        need = tuple(int(x) for x in want.split("."))
        if rule == "AnyNewerVersion":
            self.assertLessEqual(need, have[: len(need)])
        else:  # SameMajorVersion / SameMinorVersion: the same major (and minor)
            n = 1 if rule == "SameMajorVersion" else 2
            self.assertEqual(need[:n], have[:n])
            self.assertLessEqual(need, have[: len(need)])


if __name__ == "__main__":
    unittest.main()
