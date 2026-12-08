"""The distributed C ABI (docs/DISTRIBUTION.md): what the header declares, what the
library exports and the committed list agree; the version macros follow the project;
the version-safe struct calls and the error codes behave as documented."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from native_build import library

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "include" / "sherpa_embed_asr" / "asr_c_api.h"
SNAPSHOT = REPO / "cmake" / "abi_symbols.txt"


def header_functions() -> set[str]:
    text = re.sub(r"/\*.*?\*/", "", HEADER.read_text(encoding="utf-8"), flags=re.S)
    return set(re.findall(r"ASR_API\s+[\w\s\*]+?\b(asr_\w+)\s*\(", text))


def snapshot() -> set[str]:
    return {l.strip() for l in SNAPSHOT.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}


class AbiSurfaceTests(unittest.TestCase):
    def test_header_matches_the_committed_list(self) -> None:
        h, s = header_functions(), snapshot()
        self.assertEqual(sorted(s - h), [], "removed from the header (the ABI never loses a function)")
        self.assertEqual(sorted(h - s), [], "new functions: add them to cmake/abi_symbols.txt")

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("nm") and library() is not None,
                         "Linux build with nm")
    def test_library_exports_exactly_the_c_abi(self) -> None:
        out = subprocess.run(["nm", "-D", "--defined-only", str(library())], capture_output=True, text=True).stdout
        exported = {l.split()[-1] for l in out.splitlines() if l.split() and l.split()[1] in "TtWw"}
        self.assertEqual(sorted(exported - snapshot()), [], "exported beyond the C ABI")
        self.assertEqual(sorted(snapshot() - exported), [], "declared but not exported")

    def test_version_macros_follow_the_project(self) -> None:
        project = re.search(
            r"project\(sherpa_embed_asr VERSION ([0-9.]+)",
            (REPO / "CMakeLists.txt").read_text(encoding="utf-8"),
        ).group(1)
        text = HEADER.read_text(encoding="utf-8")
        macro = re.search(r'#define ASR_VERSION_STRING "([0-9.]+)"', text).group(1)
        parts = [re.search(rf"#define ASR_VERSION_{k} (\d+)", text).group(1) for k in ("MAJOR", "MINOR", "PATCH")]
        self.assertEqual(macro, project)
        self.assertEqual(".".join(parts), project)


@unittest.skipUnless(library() is not None, "native library not built")
class AbiBehaviourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from sherpa_embed_asr.native_abi import _AsrConfig, load_library

        cls.lib = load_library(library())
        cls.Cfg = _AsrConfig
        lib = cls.lib
        lib.asr_config_init_sized.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.asr_config_init_sized.restype = ctypes.c_int32
        lib.asr_engine_create_sized.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p]
        lib.asr_engine_create_sized.restype = ctypes.c_void_p

    def test_sized_config_older_and_newer_headers(self) -> None:
        lib, size = self.lib, ctypes.sizeof(self.Cfg)
        self.assertEqual(lib.asr_config_struct_size(), size)
        full = self.Cfg()
        self.assertEqual(lib.asr_config_init_sized(ctypes.byref(full), size), size)
        # an older host: a shorter struct; nothing past it is written
        buf = (ctypes.c_ubyte * (size + 16))(*([0xAB] * (size + 16)))
        self.assertEqual(lib.asr_config_init_sized(buf, size - 8), size)
        self.assertEqual(bytes(buf[size - 8:]), b"\xab" * 24)
        # a newer host: a longer struct; its unknown tail is zeroed (= defaults)
        buf2 = (ctypes.c_ubyte * (size + 16))(*([0xAB] * (size + 16)))
        lib.asr_config_init_sized(buf2, size + 16)
        self.assertEqual(bytes(buf2[size:]), b"\x00" * 16)
        self.assertEqual(bytes(buf2[:size]), bytes(full))
        self.assertEqual(lib.asr_config_init_sized(None, size), -1)

    def test_error_codes(self) -> None:
        lib = self.lib
        self.assertEqual(lib.asr_error_name(-10), b"ASR_ERR_PASSPHRASE_REQUIRED")
        self.assertEqual(lib.asr_error_name(-99), b"ASR_ERR_UNKNOWN")
        # no models under this root: an engine that is not ready, and why
        cfg = self.Cfg()
        lib.asr_config_init_sized(ctypes.byref(cfg), ctypes.sizeof(cfg))
        h = lib.asr_engine_create_sized(ctypes.byref(cfg), ctypes.sizeof(cfg), b"root=/nonexistent-root")
        try:
            self.assertTrue(h)
            self.assertEqual(lib.asr_engine_is_ready(h), 0)
            self.assertEqual(lib.asr_engine_last_error_code(h), -5)  # ASR_ERR_NOT_FOUND
            self.assertEqual(lib.asr_engine_export_session(h, b"x.seases", 0, None), -1)
            self.assertEqual(lib.asr_engine_last_error_code(h), -3)  # ASR_ERR_NOT_READY
            self.assertEqual(lib.asr_engine_export_session(h, b"", 0, None), -1)
            self.assertEqual(lib.asr_engine_last_error_code(h), -2)  # ASR_ERR_INVALID_ARGUMENT
        finally:
            lib.asr_engine_destroy(h)

    def test_sealed_file_codes(self) -> None:
        from sherpa_embed_asr.storage import read_maybe_sealed, seal_available, write_sealed
        from sherpa_embed_asr.errors import SealedFileError

        if not seal_available():
            self.skipTest("no crypto backend")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.bin"
            write_sealed(p, b"secret", td, passphrase="pw")
            self.assertEqual(read_maybe_sealed(p, td, passphrase="pw"), b"secret")
            for pw, code in ((None, "ASR_ERR_PASSPHRASE_REQUIRED"), ("nope", "ASR_ERR_ACCESS_DENIED")):
                with self.assertRaises(SealedFileError) as cm:
                    read_maybe_sealed(p, td, passphrase=pw)
                self.assertEqual(cm.exception.code_name, code)
            (Path(td) / "g.bin").write_bytes(b"SEASEC01" + b"\x00" * 4)
            with self.assertRaises(SealedFileError) as cm:
                read_maybe_sealed(Path(td) / "g.bin", td)
            self.assertEqual(cm.exception.code_name, "ASR_ERR_FORMAT")


@unittest.skipUnless(library() is not None, "native library not built")
class AudioDecodeTests(unittest.TestCase):
    """asr_audio_decode_file / _memory without any Python audio package."""

    def test_wav_round_trip_and_errors(self) -> None:
        import struct

        import numpy as np

        from sherpa_embed_asr.audio_io import AudioDecodeError, decode_audio, write_wav

        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (4800, 2)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.wav"
            write_wav(p, x, 48000, exact=True)
            d, sr, fmt = decode_audio(p)
            self.assertEqual((d.shape, sr, fmt), ((4800, 2), 48000, "WAV"))
            # 16-bit: what was written comes back exactly (floor(x * 32768) / 32768)
            want = np.clip(np.floor(x.astype(np.float64) * 32768), -32768, 32767) / 32768
            self.assertTrue(np.array_equal(d, want.astype(np.float32)))
            d2, _, _ = decode_audio(p.read_bytes())
            self.assertTrue(np.array_equal(d, d2))
            # CAF, big-endian 16-bit linear PCM, written by hand
            pcm = (np.arange(-50, 50) * 300).astype(">i2").tobytes()
            desc = struct.pack(">d4sIIIII", 16000.0, b"lpcm", 0, 2, 1, 1, 16)
            caf = (b"caff" + struct.pack(">HH", 1, 0) + b"desc" + struct.pack(">q", len(desc)) + desc +
                   b"data" + struct.pack(">q", len(pcm) + 4) + b"\0\0\0\0" + pcm)
            d3, sr3, fmt3 = decode_audio(caf)
            self.assertEqual((sr3, fmt3, d3.shape), (16000, "CAF", (100, 1)))
            self.assertAlmostEqual(float(d3[0, 0]), -50 * 300 / 32768, places=6)
            (Path(td) / "t.wav").write_bytes(b"hello, not audio")
            with self.assertRaises(AudioDecodeError) as cm:
                decode_audio(Path(td) / "t.wav")
            self.assertEqual(cm.exception.code_name, "ASR_ERR_FORMAT")
            with self.assertRaises(FileNotFoundError):
                decode_audio(Path(td) / "missing.wav")
            mp4 = b"\0\0\0\x18ftypM4A " + b"\0" * 32
            with self.assertRaises(AudioDecodeError) as cm:
                decode_audio(mp4)  # memory: the OS decoder takes files only
            self.assertEqual(cm.exception.code_name, "ASR_ERR_UNSUPPORTED")

    def test_reader_matches_the_whole_decode(self) -> None:
        # asr_audio_reader_*: the same samples block by block, any block size;
        # a cut-off file fails at its end after its frames; a missing one at open
        import numpy as np

        from sherpa_embed_asr.audio_io import AudioDecodeError, AudioReader, decode_audio, iter_audio, write_wav

        x = np.random.default_rng(1).uniform(-1, 1, (48000 + 17, 2)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.wav"
            write_wav(p, x, 48000, exact=True)
            whole, sr, fmt = decode_audio(p)
            for bs in (1, 7, 4096, 10**6):
                with AudioReader(p) as r:
                    self.assertEqual((r.channels, r.sample_rate, r.format, r.frames), (2, 48000, "WAV", 48017))
                    got = np.concatenate(list(r.blocks(bs)))
                    self.assertEqual(r.read(5).shape, (0, 2))  # stays at the end
                self.assertTrue(np.array_equal(got, whole))
            mono = np.concatenate([b for b, _ in iter_audio(p, 1000)])
            self.assertTrue(np.array_equal(mono, whole.mean(axis=1).astype(np.float32)))
            cut = Path(td) / "cut.wav"
            cut.write_bytes(p.read_bytes()[:-1000])
            with AudioReader(cut) as r:
                n = 0
                with self.assertRaises(AudioDecodeError) as cm:
                    for b in r.blocks(4096):
                        n += b.shape[0]
                self.assertEqual(cm.exception.code_name, "ASR_ERR_FORMAT")
                self.assertGreater(n, 0)
                # the failure is kept: a later read is the same error, never a clean end
                with self.assertRaises(AudioDecodeError) as cm2:
                    r.read(10)
                self.assertEqual(str(cm2.exception), str(cm.exception))
                self.assertEqual(r.status()["state"], "failed")
            with AudioReader(p) as r:
                self.assertEqual(r.status()["state"], "reading")
                list(r.blocks(10**5))
                self.assertEqual(r.status(), {"state": "ended", "frames_read": 48017, "silence_frames": 0})
            self.assertEqual(r.status()["state"], "ended")  # still answered after close
            with self.assertRaises(FileNotFoundError):
                AudioReader(Path(td) / "missing.wav")
            (Path(td) / "t.wav").write_bytes(b"hello, not audio")
            with self.assertRaises(AudioDecodeError):
                AudioReader(Path(td) / "t.wav")
            r = AudioReader(p)
            r.close()
            r.close()
            with self.assertRaises(ValueError):
                r.read(10)


if __name__ == "__main__":
    unittest.main()
