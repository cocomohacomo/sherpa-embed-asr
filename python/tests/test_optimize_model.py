"""asr_optimize_model (packaging, docs/DOWNSIZING.md §5): a model optimized by
the library's onnxruntime; errors are reported, not thrown."""

from __future__ import annotations

import ctypes
import tempfile
import unittest
from pathlib import Path

from native_build import has_sherpa, library, load_library

REPO = Path(__file__).resolve().parents[2]
VAD = REPO / "models" / "silero_vad.int8.onnx"


@unittest.skipUnless(library() is not None and has_sherpa() and VAD.is_file(), "native build with models required")
class OptimizeModelTests(unittest.TestCase):
    def test_writes_a_model_and_reports_errors(self) -> None:
        lib = load_library()
        if not hasattr(lib, "asr_optimize_model"):
            self.skipTest("library too old")
        lib.asr_optimize_model.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_optimize_model.restype = ctypes.c_int
        err = ctypes.create_string_buffer(1024)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "vad.opt.onnx"
            rc = lib.asr_optimize_model(str(VAD).encode(), str(out).encode(), err, len(err))
            if rc != 0 and b"without onnxruntime" in err.value:
                self.skipTest(err.value.decode())
            self.assertEqual(rc, 0, err.value.decode())
            self.assertGreater(out.stat().st_size, 1000)
            self.assertEqual(out.read_bytes()[:1], VAD.read_bytes()[:1])  # an ONNX protobuf again
            rc = lib.asr_optimize_model(str(Path(d) / "missing.onnx").encode(), str(out).encode(), err, len(err))
            self.assertEqual(rc, -1)
            self.assertTrue(err.value)


if __name__ == "__main__":
    unittest.main()
