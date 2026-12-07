"""R-11: W64 / RF64 / AIFF decode whole and refuse a cut-off file (as RIFF
WAV does, test_decode_truncation)."""

from __future__ import annotations

import struct
import unittest

import numpy as np

from sherpa_embed_asr import audio_io

FRAMES = 1600
PCM = (np.arange(FRAMES) % 100).astype("<i2")
_W64_RIFF = bytes.fromhex("726966662e91cf11a5d628db04c10000")
_W64_WAVE = bytes.fromhex("77617665f3acd3118cd100c04f8edb8a")
_W64_FMT = bytes.fromhex("666d7420f3acd3118cd100c04f8edb8a")
_W64_DATA = bytes.fromhex("64617461f3acd3118cd100c04f8edb8a")
_FMT = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)


def _w64() -> bytes:
    fmt = _W64_FMT + struct.pack("<Q", 24 + len(_FMT)) + _FMT
    data = _W64_DATA + struct.pack("<Q", 24 + PCM.nbytes) + PCM.tobytes()
    body = _W64_WAVE + fmt + data
    return _W64_RIFF + struct.pack("<Q", 24 + len(body)) + body


def _rf64() -> bytes:
    ds64 = b"ds64" + struct.pack("<IQQQI", 28, 0, PCM.nbytes, FRAMES, 0)
    body = b"WAVE" + ds64 + b"fmt " + struct.pack("<I", len(_FMT)) + _FMT
    body += b"data" + struct.pack("<I", 0xFFFFFFFF) + PCM.tobytes()
    return b"RF64" + struct.pack("<I", 0xFFFFFFFF) + body


def _aiff() -> bytes:
    rate = b"\x40\x0c\xfa\x00\x00\x00\x00\x00\x00\x00"  # 16000 as 80-bit extended
    comm = b"COMM" + struct.pack(">IhIh", 18, 1, FRAMES, 16) + rate
    ssnd = b"SSND" + struct.pack(">III", 8 + PCM.nbytes, 0, 0) + PCM.astype(">i2").tobytes()
    body = b"AIFF" + comm + ssnd
    return b"FORM" + struct.pack(">I", len(body)) + body


@unittest.skipUnless(audio_io.native_decoder_available(), "native decoder not built")
class ContainerTests(unittest.TestCase):
    def test_whole_and_cut(self) -> None:
        for name, make in (("W64", _w64), ("RF64", _rf64), ("AIFF", _aiff)):
            full = make()
            with self.subTest(name):
                x, sr = audio_io.decode_audio(full)[:2]
                self.assertEqual((x.shape, sr), ((FRAMES, 1), 16000))
                np.testing.assert_allclose(x[:, 0] * 32768, PCM, atol=1)
                for cut in (1, 2, 1000):
                    with self.subTest(cut=cut), self.assertRaises(audio_io.AudioDecodeError):
                        audio_io.decode_audio(full[:-cut])

    def test_w64_data_size_below_its_header_is_refused(self) -> None:
        full = bytearray(_w64())
        at = full.index(_W64_DATA) + 16
        for size in (0, 10, 23):
            full[at:at + 8] = struct.pack("<Q", size)
            with self.subTest(size=size), self.assertRaises(audio_io.AudioDecodeError):
                audio_io.decode_audio(bytes(full))


if __name__ == "__main__":
    unittest.main()
