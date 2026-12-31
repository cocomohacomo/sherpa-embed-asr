"""Cut-off audio files are rejected; whole files and unknown sizes still decode."""
from __future__ import annotations

import io
import struct
import unittest
import wave
from pathlib import Path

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

    def test_wav_of_a_recorder_that_died_is_not_empty(self) -> None:
        """Data size 0 with audio behind it: a header never completed."""
        full = bytearray(_wav())
        at = full.index(b"data") + 4
        full[at:at + 4] = bytes(4)
        for riff in (bytes(full[4:8]), bytes(4)):
            full[4:8] = riff
            np.testing.assert_array_equal(audio_io.decode_audio(bytes(full))[0], audio_io.decode_audio(_wav())[0])
        head = bytes(full[:at + 4])  # truly empty: nothing behind, or whole chunks
        for tail in (b"", b"LIST" + struct.pack("<I", 4) + b"INFO"):
            with self.subTest(tail=tail):
                self.assertEqual(audio_io.decode_audio(head + tail)[0].shape[0], 0)

    def test_joined_files_are_read_to_the_end(self) -> None:
        """MP3s / Ogg Vorbis files end to end: the rest was dropped without a word."""
        import shutil
        import subprocess
        import tempfile

        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg (to make the files) not installed")

        def make(kind: str, n: int, ch: int = 1, rate: int = 16000) -> bytes:
            with tempfile.TemporaryDirectory() as td:
                with open(f"{td}/a.wav", "wb") as f:
                    f.write(_wav(n))
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{td}/a.wav", "-ac", str(ch), "-ar",
                                str(rate), f"{td}/a.{kind}"], check=True)
                with open(f"{td}/a.{kind}", "rb") as f:
                    return f.read()

        one, two, stereo = make("mp3", 32000), make("mp3", 48000), make("mp3", 48000, 2)
        self.assertEqual(audio_io.decode_audio(one)[0].shape, (32000, 1))
        for other, name in ((two, "mono"), (stereo, "stereo")):
            with self.subTest(second=name):
                x = audio_io.decode_audio(one + other)[0]
                self.assertEqual(x.shape[1], 1)
                self.assertTrue(80000 <= x.shape[0] < 80000 + 4 * 1152, x.shape)
        with self.assertRaisesRegex(audio_io.AudioDecodeError, "sample rate"):
            audio_io.decode_audio(one + make("mp3", 48000, rate=44100))
        a, b = make("ogg", 32000), make("ogg", 48000)
        whole = audio_io.decode_audio(a + b)[0]
        np.testing.assert_array_equal(whole, np.concatenate([audio_io.decode_audio(a)[0], audio_io.decode_audio(b)[0]]))
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(a + b[:-100])

    def test_a_large_file_of_another_kind_is_not_read(self) -> None:
        import tempfile
        import time

        with tempfile.TemporaryDirectory() as td:
            with open(f"{td}/v.mkv", "wb") as f:
                f.write(b"\x1a\x45\xdf\xa3")
                f.truncate(3 << 30)  # sparse
            t = time.perf_counter()
            with self.assertRaisesRegex(audio_io.AudioDecodeError, "not an audio file"):
                audio_io.decode_audio(f"{td}/v.mkv")
            self.assertLess(time.perf_counter() - t, 1.0)

    def test_aac_behind_an_id3_tag_is_named(self) -> None:
        with self.assertRaisesRegex(audio_io.AudioDecodeError, "AAC"):
            audio_io.decode_audio(b"ID3\x04" + bytes(6) + b"\xff\xf1" + bytes(64))

    def test_caf_whole_unknown_and_cut(self) -> None:
        self.assertEqual(audio_io.decode_audio(_caf())[0].shape, (160, 1))
        self.assertEqual(audio_io.decode_audio(_caf(data_size=-1))[0].shape, (160, 1))
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(_caf(cut=10))  # declared chunk past the end
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(_caf(data_size=-1, cut=1))  # ends inside a frame


class LongRecordingTests(unittest.TestCase):
    def test_over_the_whole_file_limit_is_read_in_blocks(self) -> None:
        """Past the library's 1 GiB limit decode_audio reads block by block: same samples."""
        if not audio_io.native_decoder_available():
            self.skipTest("native library missing")
        wav = Path(__file__).resolve().parents[2] / "testdata" / "fixtures" / "ja_meeting_synth_16k.wav"
        whole, long_ = audio_io.decode_audio(wav), audio_io._decode_long(wav)
        self.assertEqual(whole[1:], long_[1:])
        np.testing.assert_array_equal(whole[0], long_[0])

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


@unittest.skipUnless(audio_io.native_decoder_available(), "native decoder not built")
class StrictFormatTests(unittest.TestCase):
    def _caf_desc(self, flags: int = 2, fpp: int = 1, ch: int = 1, bits: int = 16, rate: float = 16000.0) -> bytes:
        bpp = bits // 8 * ch
        desc = struct.pack(">dIIIIII", rate, int.from_bytes(b"lpcm", "big"), flags, bpp, fpp, ch, bits)
        body = b"\x00\x00\x00\x00" + b"\x00" * (bpp * 10)
        return (b"caff" + struct.pack(">HH", 1, 0) + b"desc" + struct.pack(">q", len(desc)) + desc
                + b"data" + struct.pack(">q", len(body)) + body)

    def test_caf_layouts_read_wrong_are_refused(self) -> None:
        self.assertEqual(audio_io.decode_audio(self._caf_desc())[0].shape, (10, 1))
        # Core Audio style flags (signed 4, packed 8, aligned-high 16, non-mixable 64) are read
        for flags in (2 | 4, 2 | 4 | 8, 4 | 8 | 16 | 64, 1 | 2 | 8):
            with self.subTest(flags=flags):
                self.assertEqual(audio_io.decode_audio(self._caf_desc(flags=flags, bits=32 if flags & 1 else 16))[0].shape,
                                 (10, 1))
        for kw in ({"flags": 2 | 32}, {"flags": 1 << 31}, {"flags": 1 | 4}, {"flags": 2 | 8}, {"fpp": 2}, {"fpp": 0},
                   {"ch": 65}, {"rate": 2e6}, {"rate": 500.0}):
            with self.subTest(**kw), self.assertRaises(audio_io.AudioDecodeError) as cm:
                audio_io.decode_audio(self._caf_desc(**kw))
            self.assertIn(cm.exception.code_name, ("ASR_ERR_UNSUPPORTED", "ASR_ERR_FORMAT"))

    def test_caf_written_by_ffmpeg(self) -> None:
        import os
        import shutil
        import subprocess
        import tempfile

        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg (to write CAF files) not installed")
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "a.wav")
            with open(src, "wb") as f:
                f.write(_wav(4800))
            ref = audio_io.decode_audio(src)[0]
            for codec, tol in (("pcm_s16le", 0), ("pcm_s16be", 0), ("pcm_s24le", 1e-4), ("pcm_s32be", 1e-4),
                               ("pcm_f32le", 1e-4), ("pcm_f64be", 1e-4)):
                with self.subTest(codec=codec):
                    caf = os.path.join(td, codec + ".caf")
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-c:a", codec, caf], check=True)
                    got = audio_io.decode_audio(caf)[0]
                    self.assertEqual(got.shape, ref.shape)
                    self.assertLessEqual(float(np.abs(got - ref).max()), tol)

    def test_wav_with_too_many_channels_is_refused(self) -> None:
        # a WAV header stating 1000 channels: refused before any buffer is sized by it
        fmt = struct.pack("<HHIIHH", 1, 1000, 16000, 16000 * 2000, 2000, 16)
        data = b"\x00" * 4000
        wav = (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt))
               + fmt + b"data" + struct.pack("<I", len(data)) + data)
        with self.assertRaises(audio_io.AudioDecodeError):
            audio_io.decode_audio(wav)

    def test_cut_ogg_is_refused(self) -> None:
        import os
        import shutil
        import subprocess
        import tempfile

        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg (to make an Ogg Vorbis file) not installed")
        with tempfile.TemporaryDirectory() as td:
            src, ogg = os.path.join(td, "a.wav"), os.path.join(td, "a.ogg")
            with open(src, "wb") as f:
                f.write(_wav(48000))
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-c:a", "libvorbis", ogg], check=True)
            whole = open(ogg, "rb").read()
            self.assertEqual(audio_io.decode_audio(whole)[0].shape[0], 48000)
            for cut in (1, 100, len(whole) // 2):
                with self.subTest(cut=cut), self.assertRaises(audio_io.AudioDecodeError):
                    audio_io.decode_audio(whole[:-cut])
            # a damaged comment count: its table's size overflowed an int, and the
            # decoder read (or wrote) past its memory
            at = whole.index(b"\x03vorbis") + 7
            at += 4 + struct.unpack_from("<I", whole, at)[0]
            for count in (0x20000001, 0x10000000, 0x7FFFFFFF, 0xFFFFFFFF):
                bad = whole[:at] + struct.pack("<I", count) + whole[at + 4:]
                with self.subTest(comments=count), self.assertRaises(audio_io.AudioDecodeError):
                    audio_io.decode_audio(bad)
            with open(ogg, "wb") as f:
                f.write(whole[:-100])
            with audio_io.AudioReader(ogg) as r, self.assertRaises(audio_io.AudioDecodeError):
                list(r.blocks(4096))
