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
