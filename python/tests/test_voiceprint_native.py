"""Native voiceprint contract: schema names, C ABI, anonymous default."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from native_build import library, load_library
from sherpa_embed_asr.config_schema import entries, native_name
from sherpa_embed_asr.pipeline import AsrHarnessConfig

REPO = Path(__file__).resolve().parents[2]


class VoiceprintContractTests(unittest.TestCase):
    def test_backend_has_native_name_and_stays_host(self) -> None:
        e = next(x for x in entries() if x["key"] == "diarization_backend")
        self.assertEqual(e.get("native"), "diarization_backend")
        self.assertEqual(e["default"], "host")
        self.assertEqual(native_name("diarization_backend"), "diarization_backend")
        self.assertEqual(AsrHarnessConfig().diarization_backend, "host")

    def test_voiceprint_keys_are_native(self) -> None:
        keys = (
            "voiceprint_bundle",
            "voiceprint_store",
            "voiceprint_calibration",
            "voiceprint_policy",
            "voiceprint_pin_identified",
            "voiceprint_link_unverified",
            "voiceprint_link_floor",
            "voiceprint_promote_min_sec",
            "voiceprint_promote_every_sec",
            "voiceprint_create_store",
        )
        cfg = AsrHarnessConfig()
        for key in keys:
            with self.subTest(key=key):
                e = next(x for x in entries() if x["key"] == key)
                self.assertEqual(e.get("native"), key)
                self.assertTrue(hasattr(cfg, key))

    def test_abi_symbols_and_host_dump(self) -> None:
        if library() is None:
            self.skipTest("native library not built")
        lib = load_library()
        for name in (
            "asr_engine_label_speaker",
            "asr_engine_reject_speaker",
            "asr_engine_unlabel_speaker",
            "asr_engine_voiceprint_suggest",
            "asr_engine_voiceprint_save",
            "asr_engine_voiceprint_profiles",
            "asr_engine_voiceprint_available",
            "asr_engine_enroll_speaker",
        ):
            self.assertTrue(hasattr(lib, name), name)
        import ctypes

        lib.asr_options_dump.restype = ctypes.c_int
        lib.asr_options_dump.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int32,
        ]
        buf = ctypes.create_string_buffer(1 << 16)
        n = lib.asr_options_dump(None, b"", buf, len(buf))
        self.assertGreater(n, 0)
        dump = json.loads(buf.value.decode("utf-8"))
        self.assertEqual(dump["diarization_backend"], "host")
        self.assertEqual(dump["voiceprint_bundle"], "")
        self.assertEqual(dump["voiceprint_policy"], "strict")
        self.assertIn(dump["voiceprint_create_store"], ("1", "true", "on"))


if __name__ == "__main__":
    unittest.main()
