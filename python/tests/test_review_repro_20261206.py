"""Regression tests for input-boundary and Windows DLL-loader review findings."""
from __future__ import annotations

import struct
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock


from sherpa_embed_asr import native_abi
from sherpa_embed_asr.api import load_audio, to_float32
from sherpa_embed_asr.audio_io import read_wav


class InputBoundaryReproductionTests(unittest.TestCase):
    def test_truncated_wav_frame_is_rejected(self) -> None:
        # Header declares two mono int16 frames (4 bytes); test both a partial
        # frame and a missing complete frame.
        for body in (b"\x01\x00\x02", b"\x01\x00"):
            payload = (
                b"RIFF" + struct.pack("<I", 40) + b"WAVE"
                + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
                + b"data" + struct.pack("<I", 4) + body
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "truncated.wav"
                path.write_bytes(payload)
                with self.assertRaisesRegex(ValueError, "truncated PCM frame"):
                    read_wav(path)

    def test_riff_declared_extent_overflow_is_rejected(self) -> None:
        payload = (
            b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
            + b"data" + struct.pack("<I", 2) + b"\x01\x00"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "oversized-riff.wav"
            path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "truncated PCM frame"):
                read_wav(path)

    def test_short_wav_header_is_rejected_before_wave_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.wav"
            path.write_bytes(b"RIFF\x04\x00\x00")
            with self.assertRaisesRegex(ValueError, "truncated WAV header"):
                read_wav(path)

    def test_one_shot_audio_rejects_zero_sample_rate(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid sample_rate"):
            load_audio([0.0], sample_rate=0)

    def test_sample_rate_range_is_the_decoders(self) -> None:
        # a huge rate would size the anti-alias filter by it: refused first
        from sherpa_embed_asr.audio_io import Resampler

        for bad in (999, 768001, 10 ** 12, 16000.5, float("nan"), True, "16000"):
            with self.subTest(rate=bad), self.assertRaisesRegex(ValueError, "invalid sample_rate"):
                Resampler(bad)  # type: ignore[arg-type]
            with self.subTest(rate=bad), self.assertRaisesRegex(ValueError, "invalid sample_rate"):
                load_audio([0.0, 0.0], sample_rate=bad)  # type: ignore[arg-type]
        for ok in (1000, 768000, 44100.0):
            with self.subTest(rate=ok):
                self.assertEqual(load_audio([0.0] * 64, sample_rate=ok).dtype.name, "float32")

    def test_odd_byte_pcm_input_is_rejected_instead_of_realigned(self) -> None:
        raw = bytes((1, 0))
        self.assertAlmostEqual(float(to_float32(raw)[0]), 1.0 / 32768.0)
        with self.assertRaisesRegex(ValueError, "whole int16 samples"):
            to_float32(raw[:1])
        with self.assertRaisesRegex(ValueError, "whole int16 samples"):
            to_float32(raw[1:])


class WindowsDllSearchLifetimeReproductionTests(unittest.TestCase):
    @unittest.skipUnless(native_abi.WINDOWS, "requires the real Windows DLL directory API")
    def test_real_windows_dll_directory_handle_survives_failed_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dll = Path(tmp) / "missing_dependency.dll"
            key = str(dll.resolve())
            with mock.patch.object(native_abi.ctypes, "CDLL", side_effect=OSError("expected test failure")), \
                 mock.patch.object(native_abi, "_vc_runtime_present", return_value=True):
                with self.assertRaises(Exception):
                    native_abi.load_library(dll)
            handles = native_abi._DLL_DIR_HANDLES.get(key, {})
            self.assertIn(str(Path(tmp).resolve()), handles)
            self.assertIsNotNone(handles[str(Path(tmp).resolve())])
            for handle in handles.values():
                handle.close()
            native_abi._DLL_DIR_HANDLES.pop(key, None)

    def test_add_dll_directory_handle_is_retained(self) -> None:
        class DirectoryHandle:
            pass

        refs: list[weakref.ReferenceType] = []

        def add_directory(_path: str) -> DirectoryHandle:
            handle = DirectoryHandle()
            refs.append(weakref.ref(handle))
            return handle

        with tempfile.TemporaryDirectory() as tmp:
            dll = Path(tmp) / "sherpa_embed_asr.dll"
            with (
                mock.patch.object(native_abi, "WINDOWS", True),
                mock.patch.object(native_abi, "dll_dirs", return_value=[Path(tmp)]),
                mock.patch.object(native_abi.os, "add_dll_directory", side_effect=add_directory, create=True),
                mock.patch.object(native_abi.ctypes, "CDLL", side_effect=OSError("simulated dependency failure")),
                mock.patch.object(native_abi, "_vc_runtime_present", return_value=True),
                mock.patch.object(native_abi, "_DLL_DIR_HANDLES", {}),
            ):
                with self.assertRaises(Exception):
                    native_abi.load_library(dll)
                # The module retains the handle so Windows keeps this search
                # directory active for later dependent-DLL loads.
                self.assertEqual(len(refs), 1)
                self.assertIsNotNone(refs[0]())


if __name__ == "__main__":
    unittest.main()
