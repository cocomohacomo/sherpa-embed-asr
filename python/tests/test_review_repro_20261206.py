"""Characterization tests for defects identified by the 2026-12-06 review.

These tests intentionally assert the currently observed failure modes. They are
not desired-behavior tests and must be inverted when the implementation is
fixed. No production source is modified by this file.
"""
from __future__ import annotations

import struct
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

from sherpa_embed_asr import native_abi
from sherpa_embed_asr.api import to_float32
from sherpa_embed_asr.audio_io import read_wav


class InputBoundaryReproductionTests(unittest.TestCase):
    def test_truncated_wav_frame_is_silently_trimmed(self) -> None:
        # Header declares two mono int16 frames (4 bytes), file contains 3.
        payload = (
            b"RIFF" + struct.pack("<I", 40) + b"WAVE"
            + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
            + b"data" + struct.pack("<I", 4) + b"\x01\x00\x02"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.wav"
            path.write_bytes(payload)
            pcm, rate = read_wav(path)
        self.assertEqual(rate, 16000)
        # Current behavior: the trailing byte is discarded and the file is
        # returned as a valid one-frame waveform instead of a decode error.
        self.assertEqual(pcm.size, 1)
        self.assertAlmostEqual(float(pcm[0]), 1.0 / 32768.0)

    def test_odd_byte_chunk_boundary_changes_int16_sample(self) -> None:
        raw = b"\x01\x00\x02"
        one_shot = to_float32(raw)
        chunked = np.concatenate((to_float32(raw[:1]), to_float32(raw[1:])))
        # One-shot conversion retains int16(1); chunk-local conversion loses
        # byte 0x01 and interprets 0x02 0x00 as int16(512).
        self.assertEqual(one_shot.size, 1)
        self.assertEqual(chunked.size, 1)
        self.assertAlmostEqual(float(one_shot[0]), 1.0 / 32768.0)
        self.assertAlmostEqual(float(chunked[0]), 512.0 / 32768.0)
        self.assertFalse(np.array_equal(one_shot, chunked))


class WindowsDllSearchLifetimeReproductionTests(unittest.TestCase):
    def test_add_dll_directory_handle_is_not_retained(self) -> None:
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
            ):
                with self.assertRaises(Exception):
                    native_abi.load_library(dll)
                # CPython finalizes the unreferenced handle before load_library
                # returns; Windows therefore cannot rely on this search path.
                self.assertEqual(len(refs), 1)
                self.assertIsNone(refs[0]())


if __name__ == "__main__":
    unittest.main()
