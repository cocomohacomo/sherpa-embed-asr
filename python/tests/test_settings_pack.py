"""SEASET01 settings pack round-trip (docs/SETTINGS_PACK.md)."""

from __future__ import annotations

import ctypes
import json
import tempfile
import unittest
from pathlib import Path

from native_build import has_sherpa, library
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
ASR = asr_model_dir(REPO) / "tokens.txt"
DICT = [{"term": "落石", "reading": "らくせき", "aliases": ["落雪"], "boost": 4.0}]


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file(),
                     "native build with sherpa-onnx required")
class SettingsPackTests(unittest.TestCase):
    def _wire(self, lib):
        lib.asr_engine_export_settings.restype = ctypes.c_int
        lib.asr_engine_export_settings.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_import_settings.restype = ctypes.c_int
        lib.asr_engine_import_settings.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_set_hotwords.restype = ctypes.c_int
        lib.asr_engine_set_hotwords.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.asr_engine_hotwords_json.restype = ctypes.c_int
        lib.asr_engine_hotwords_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_last_error.restype = ctypes.c_char_p
        lib.asr_engine_last_error.argtypes = [ctypes.c_void_p]

    def test_dictionary_and_hotwords_round_trip(self) -> None:
        import test_refactor_r1 as t

        lib = t._lib()
        self._wire(lib)
        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td) / "terms.json"
            dpath.write_text(json.dumps(DICT, ensure_ascii=False), encoding="utf-8")
            pack = Path(td) / "user.seaset"
            h = t._engine(lib, f"root={REPO};dictionary={dpath};parallel_workers=1;emit_partials=0", False)
            try:
                self.assertEqual(lib.asr_engine_set_hotwords(h, "ナダレ:2.0".encode()), 1,
                                 lib.asr_engine_last_error(h))
                self.assertEqual(lib.asr_engine_export_settings(h, str(pack).encode(), 0), 0,
                                 lib.asr_engine_last_error(h))
                self.assertTrue(pack.is_file() and pack.stat().st_size > 32)
                h2 = t._engine(lib, f"root={REPO};parallel_workers=1;emit_partials=0", False)
                try:
                    self.assertEqual(lib.asr_engine_import_settings(h2, str(pack).encode(), 0), 0,
                                     lib.asr_engine_last_error(h2))
                    buf = ctypes.create_string_buffer(4096)
                    lib.asr_engine_hotwords_json(h2, buf, 4096)
                    st = json.loads(buf.value.decode())
                    self.assertIn("ナダレ", st["terms"])
                finally:
                    lib.asr_engine_destroy(h2)
            finally:
                lib.asr_engine_destroy(h)

    def test_pack_magic(self) -> None:
        import test_refactor_r1 as t

        lib = t._lib()
        self._wire(lib)
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td) / "o.seaset"
            h = t._engine(lib, f"root={REPO};parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0", False)
            try:
                self.assertEqual(lib.asr_engine_export_settings(h, str(pack).encode(), 1), 0,
                                 lib.asr_engine_last_error(h))
                self.assertEqual(pack.read_bytes()[:8], b"SEASET01")
            finally:
                lib.asr_engine_destroy(h)

    def test_python_wrapper_round_trip_owner_only(self) -> None:
        """NativeStreamingAsr.export_settings / import_settings; the pack is owner-only (POSIX)."""
        import os

        from sherpa_embed_asr.native_engine import NativeStreamingAsr
        from sherpa_embed_asr.pipeline import AsrHarnessConfig

        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
        cfg.emit_partials = False
        with tempfile.TemporaryDirectory() as td:
            dpath = Path(td) / "terms.json"
            dpath.write_text(json.dumps(DICT, ensure_ascii=False), encoding="utf-8")
            pack = Path(td) / "ユーザー設定.seaset"  # a non-ASCII path goes through as UTF-8
            a = NativeStreamingAsr(cfg, on_event=lambda e: None, root=REPO, native_options=f"dictionary={dpath}")
            a.init()
            try:
                a.export_settings(pack)
            finally:
                a.close()
            self.assertEqual(pack.read_bytes()[:8], b"SEASET01")
            self.assertIn("落石".encode("utf-8"), pack.read_bytes())
            if os.name != "nt":
                self.assertEqual(pack.stat().st_mode & 0o077, 0)
            b = NativeStreamingAsr(cfg, on_event=lambda e: None, root=REPO)
            b.init()
            try:
                b.import_settings(pack)
                with self.assertRaises(RuntimeError):
                    b.import_settings(Path(td) / "missing.seaset")
            finally:
                b.close()


if __name__ == "__main__":
    unittest.main()
