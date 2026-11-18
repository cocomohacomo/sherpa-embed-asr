"""Every C API function the Python package calls has its ctypes signature.

Without ``argtypes`` ctypes passes a Python int as a C int: a 64-bit engine
handle overflows (``homophone_evidence`` failed so on Windows, real-machine
report 2026-11-17). For each ``ASR_API`` function in asr_c_api.h that a
module of the package calls, the same module must set its argtypes (a
``.name.argtypes =`` or a ``("name", [...])`` table entry), unless the C
function takes no arguments."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "include" / "sherpa_embed_asr" / "asr_c_api.h"
PACKAGE = REPO / "python" / "sherpa_embed_asr"


def typed_in_loops(src: str) -> set[str]:
    """Names typed by ``for fn in ("a", "b"): getattr(lib, fn).argtypes = ...``
    (or a table of ("name", [...]) pairs) — the quoted names of a for-loop
    whose next lines set argtypes."""
    out: set[str] = set()
    for m in re.finditer(r"for [\w, ]+ in \((.*?)\):\n((?:[^\n]*\n){1,4})", src, re.S):
        if "argtypes" in m.group(2):
            out |= set(re.findall(r"\"(asr_\w+)\"", m.group(1)))
    return out


def c_functions() -> dict[str, bool]:
    """name -> takes arguments."""
    text = re.sub(r"/\*.*?\*/", "", HEADER.read_text(encoding="utf-8"), flags=re.S)
    out = {}
    for m in re.finditer(r"ASR_API\s+[\w\s\*]+?\b(asr_\w+)\s*\(([^)]*)\)", text):
        params = m.group(2).strip()
        out[m.group(1)] = params not in ("", "void")
    return out


class CtypesSignatureTests(unittest.TestCase):
    def test_called_functions_have_argtypes(self) -> None:
        funcs = c_functions()
        self.assertGreater(len(funcs), 40)
        missing = []
        for py in sorted(PACKAGE.glob("*.py")):
            src = py.read_text(encoding="utf-8")
            looped = typed_in_loops(src)
            for name, has_args in funcs.items():
                if not has_args or not re.search(rf"\.{name}\s*\(|\"{name}\"|'{name}'", src):
                    continue
                typed = name in looped or re.search(rf"\.{name}\.argtypes\s*=", src)
                if not typed:
                    missing.append(f"{py.name}: {name}")
        self.assertEqual(missing, [], "set argtypes for these (a 64-bit handle overflows a C int)")


if __name__ == "__main__":
    unittest.main()
