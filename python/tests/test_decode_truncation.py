"""Cut-off audio files are rejected; whole files and unknown sizes still decode."""
from __future__ import annotations

import io
import struct
import unittest
import wave

import numpy as np

from sherpa_embed_asr import audio_io


def _wav(frames: int = 1600) -> bytes:
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.arange(frames) % 100).astype(np.int16).tobytes())
    return b.getvalue()


def _caf(frames: int = 160, data_size: int | None = None, cut: int = 0) -> bytes:
    desc = struct.pack(">dIIIIII", 16000.0, int.from_bytes(b"lpcm", "big"), 2, 2, 1, 1, 16)  # little-endian int16 mono
    pcm = np.zeros(frames, "<i2").tobytes()
    body = b"\x00\x00\x00\x00" + pcm  # edit count + audio
    size = len(body) if data_size is None else data_size
    out = b"caff" + struct.pack(">HH", 1, 0)
    out += b"desc" + struct.pack(">q", len(desc)) + desc
    out += b"data" + struct.pack(">q", size) + body
    return out[: len(out) - cut] if cut else out


@unittest.skipUnless(audio_io.native_decoder_available(), "native decoder not built")
class DecodeTruncationTests(unittest.TestCase):
    def test_wav_whole_and_cut(self) -> None:
        full = _wav()
        self.assertEqual(audio_io.decode_audio(full)[0].shape, (1600, 1))
        for cut in (1, 2, 1000):
            with self.assertRaises(audio_io.AudioDecodeError):
                audio_io.decode_audio(full[:-cut])

    def test_wav_unknown_size_still_decodes(self) -> None:
        full = bytearray(_wav())
        at = full.index(b"data") + 4
        full[at:at + 4] = struct.pack("<I", 0xFFFFFFFF)
        self.assertEqual(audio_io.decode_audio(bytes(full))[0].shape[0], 1600)

    def test_caf_whole_unknown_and_cut(self) -> None:
        self.assertEqual(audio_io.decode_audio(_caf())[0].shape, (160, 1))
        self.assertEqual(audio_io.decode_audio(_caf(data_size=-1))[0].shape, (160, 1))
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(_caf(cut=10))  # declared chunk past the end
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(_caf(data_size=-1, cut=1))  # ends inside a frame


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(audio_io.native_decoder_available(), "native decoder not built")
class CafChunkTests(unittest.TestCase):
    def test_bad_negative_size_and_cut_header(self) -> None:
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(_caf(data_size=-2))
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(_caf() + b"free\x00\x00")  # a cut-off chunk header


def _caf_pcm(vals: np.ndarray, bits: int, flt: bool, little: bool, ch: int = 2, size_unknown: bool = False) -> bytes:
    flags = (1 if flt else 0) | (2 if little else 0)
    bpp = bits // 8 * ch
    desc = struct.pack(">dIIIIII", 16000.0, int.from_bytes(b"lpcm", "big"), flags, bpp, 1, ch, bits)
    e = "<" if little else ">"
    if flt:
        raw = vals.astype(f"{e}f{bits // 8}").tobytes()
    elif bits == 24:
        iv = np.round(vals * (1 << 23)).clip(-(1 << 23), (1 << 23) - 1).astype("<i4")
        b3 = iv.view(np.uint8).reshape(-1, 4)[:, :3]
        raw = (b3 if little else b3[:, ::-1]).tobytes()
    else:
        raw = np.round(vals * (1 << (bits - 1))).clip(-(1 << (bits - 1)), (1 << (bits - 1)) - 1).astype(
            f"{e}i{bits // 8}").tobytes()
    body = b"\x00\x00\x00\x00" + raw
    return (b"caff" + struct.pack(">HH", 1, 0) + b"desc" + struct.pack(">q", len(desc)) + desc
            + b"free" + struct.pack(">q", 5) + b"\x00" * 5
            + b"data" + struct.pack(">q", -1 if size_unknown else len(body)) + body)


@unittest.skipUnless(audio_io.native_decoder_available(), "native decoder not built")
class CafFileTests(unittest.TestCase):
    def test_file_and_memory_decode_alike(self) -> None:
        # CAF is read from the file block by block (never held whole): it
        # must decode exactly as the bytes in memory do, across block edges
        import os
        import tempfile

        vals = (np.sin(np.arange(2 * 9000) / 7.0) * 0.5).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            for bits, flt in ((8, False), (16, False), (24, False), (32, False), (32, True), (64, True)):
                for little in (True, False):
                    for unknown in (False, True):
                        data = _caf_pcm(vals, bits, flt, little, size_unknown=unknown)
                        path = os.path.join(td, "a.caf")
                        with open(path, "wb") as f:
                            f.write(data)
                        mem = audio_io.decode_audio(data)[0]
                        fil = audio_io.decode_audio(path)[0]
                        self.assertEqual(fil.shape, (9000, 2))
                        np.testing.assert_array_equal(mem, fil)
                        np.testing.assert_allclose(fil.reshape(-1), vals, atol=2.0 / (1 << (min(bits, 24) - 1)))
                        with open(path, "wb") as f:  # cut inside a frame: refused from the file too
                            f.write(data[:-1])
                        if unknown:
                            with self.assertRaises(audio_io.AudioDecodeError):
                                audio_io.decode_audio(path)
