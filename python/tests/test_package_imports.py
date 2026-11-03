"""Every relative import in the package resolves, including lazy ones inside
functions (moving code into a subpackage silently changes what ``from .x``
means; a lazy import behind ``except Exception`` then just turns a feature
off — this happened to the segmentation-3.0 loader in the diarization split)."""

from __future__ import annotations

import ast
import importlib.util
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "sherpa_embed_asr"


def _module_name(path: Path) -> str:
    rel = path.relative_to(PKG.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


class RelativeImportTests(unittest.TestCase):
    def test_every_relative_import_resolves(self) -> None:
        checked = 0
        for path in sorted(PKG.rglob("*.py")):
            mod = _module_name(path)
            package = mod if path.name == "__init__.py" else mod.rpartition(".")[0]
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.level:
                    base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                    with self.subTest(file=str(path.relative_to(PKG)), line=node.lineno, target=base):
                        self.assertIsNotNone(importlib.util.find_spec(base), f"{base} does not exist")
                        if node.module is None:  # from . import x → x is a submodule or attribute
                            continue
                    checked += 1
        self.assertGreater(checked, 50)


if __name__ == "__main__":
    unittest.main()
