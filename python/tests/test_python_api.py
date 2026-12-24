"""The simple Python API (sherpa_embed_asr.Transcriber, docs/PYTHON_API.md).

Unit tests (no models): audio conversion, the streaming resampler, transcript
formats. Engine tests (built library + JA models): a file, a second file on
the same engine (times from 0 again), a 48 kHz int16 byte stream with
updates mapped to their finals, the iterator form, and broken input
(NaN / Inf / clipping) repaired in the engine instead of failing."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
ASR = asr_model_dir(REPO) / "tokens.txt"
WAV = Path(__file__).parent / "data" / "head_drop_12s.wav"
HAVE_MODELS = library() is not None and has_sherpa() and ASR.is_file()


class AudioTests(unittest.TestCase):
    def test_to_float32_formats(self) -> None:
        from sherpa_embed_asr.api import to_float32

        np.testing.assert_allclose(to_float32(np.array([0, 16384, -32768], np.int16)), [0.0, 0.5, -1.0])
        np.testing.assert_allclose(to_float32(np.array([0, 1 << 30], np.int32)), [0.0, 0.5])
        np.testing.assert_allclose(to_float32(np.array([128, 192, 0], np.uint8)), [0.0, 0.5, -1.0])
        self.assertEqual(to_float32(np.array([0.25], np.float64)).dtype, np.float32)
        raw = np.array([16384, -16384, 7], "<i2").tobytes()  # complete little-endian int16 samples
        np.testing.assert_allclose(to_float32(raw), [0.5, -0.5, 7 / 32768])
        st = np.array([[16384, 0], [0, -16384]], np.int16)  # (frames, channels): averaged
        np.testing.assert_allclose(to_float32(st), [0.25, -0.25])
        wide = np.zeros((2, 100), np.float32)  # (channels, frames)
        wide[0] = 1.0
        np.testing.assert_allclose(to_float32(wide), np.full(100, 0.5))

    def test_resampler_chunking_is_seamless(self) -> None:
        from sherpa_embed_asr.api import Resampler

        rng = np.random.default_rng(0)
        x = rng.standard_normal(48000 * 2).astype(np.float32) * 0.1
        whole_resampler = Resampler(48000)
        whole = np.concatenate((whole_resampler(x), whole_resampler.flush()))
        r = Resampler(48000)
        parts, i = [], 0
        for n in (1, 7, 480, 4801, 33, 10000):
            parts.append(r(x[i: i + n]))
            i += n
        parts.append(r(x[i:]))
        parts.append(r.flush())
        np.testing.assert_allclose(np.concatenate(parts), whole, atol=1e-6)
        self.assertLessEqual(abs(len(whole) - 32000), 1)

    def test_resampler_keeps_speech_band_and_removes_alias(self) -> None:
        from sherpa_embed_asr.api import Resampler

        t = np.arange(48000) / 48000.0
        keep_r = Resampler(48000)
        keep = np.concatenate((keep_r(np.sin(2 * np.pi * 1000 * t).astype(np.float32)), keep_r.flush()))[2000:-2000]
        alias_r = Resampler(48000)
        alias = np.concatenate((alias_r(np.sin(2 * np.pi * 12000 * t).astype(np.float32)), alias_r.flush()))[2000:-2000]
        self.assertGreater(np.sqrt(np.mean(keep ** 2)), 0.65)  # 1 kHz passes (~0.707 RMS)
        self.assertLess(np.sqrt(np.mean(alias ** 2)), 0.02)  # 12 kHz would fold to 4 kHz
        up = Resampler(8000)(np.sin(2 * np.pi * 440 * np.arange(8000) / 8000.0).astype(np.float32))
        self.assertLessEqual(abs(len(up) - 16000), 2)

    def test_transcript_formats(self) -> None:
        from sherpa_embed_asr.api import Segment, Transcript

        tr = Transcript([Segment(0.5, 2.25, "こんにちは。", "spk_0", "佐藤"),
                         Segment(3661.0, 3662.5, "はい。", "spk_1"), Segment(4000, 4001, "")],
                        ["spk_0", "spk_1"], 4001.0)
        self.assertEqual(tr.text, "こんにちは。\nはい。")
        self.assertEqual(tr.to_text(), "佐藤: こんにちは。\nspk_1: はい。\n")
        self.assertEqual(tr.to_srt(), "1\n00:00:00,500 --> 00:00:02,250\n佐藤: こんにちは。\n\n"
                                      "2\n01:01:01,000 --> 01:01:02,500\nspk_1: はい。\n\n")
        self.assertTrue(tr.to_vtt().startswith("WEBVTT\n\n00:00:00.500 --> 00:00:02.250\n"))
        self.assertIn('"speaker_name": "佐藤"', tr.to_json())


@unittest.skipUnless(HAVE_MODELS, "needs the built library and the Zipformer model")
class TranscriberTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from sherpa_embed_asr import Transcriber
        from sherpa_embed_asr.audio_io import read_wav

        cls.events: list = []
        cls.asr = Transcriber(diarization=True, root=REPO, on_event=cls.events.append)
        cls.pcm, _ = read_wav(WAV)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.asr.close()
        assert cls.asr.closed

    def test_file_twice_same_times(self) -> None:
        a = self.asr.transcribe(WAV)
        b = self.asr.transcribe(str(WAV))
        self.assertIn("点検のため", a.text)
        self.assertEqual([(s.start, s.end, s.text) for s in a.segments], [(s.start, s.end, s.text) for s in b.segments])
        self.assertLess(a.segments[0].start, 1.0)
        self.assertAlmostEqual(a.duration, len(self.pcm) / 16000, places=1)
        self.assertEqual(a.speakers, ["spk_0"])
        self.assertTrue(all(s.speaker == "spk_0" for s in a.segments))
        self.assertEqual(self.asr.poll(), [])  # transcribe(): events to on_event only
        # nothing missing from a whole file: the integrity report says so
        self.assertTrue(b.integrity["complete"], b.integrity)
        self.assertEqual(b.integrity["inserted_silence_sec"], 0.0)
        self.assertGreater(b.integrity["output_frames"], 0)
        self.assertEqual(b.integrity["source_frames"], b.integrity["output_frames"])
        self.assertIn("integrity", b.to_dict())

    def test_stream_48k_int16_bytes(self) -> None:
        from sherpa_embed_asr.api import Resampler

        up = Resampler(16000, 48000)(self.pcm)
        raw = (np.clip(up, -1, 1) * 32767).astype("<i2").tobytes()
        evs = []
        step = 4800 * 2 + 2  # 100 ms of 48 kHz int16, off by one sample
        for i in range(0, len(raw), step):
            evs += self.asr.feed(raw[i: i + step], sample_rate=48000)
        tr = self.asr.finish()
        evs += self.asr.poll()
        finals = [e for e in evs if e.kind == "final"]
        self.assertEqual([e.segment for e in finals], list(range(len(finals))))
        updates = [e for e in evs if e.kind == "update"]
        self.assertTrue(updates)
        self.assertTrue(all(e.segment is not None and e.segment < len(finals) for e in updates))
        self.assertIn("点検のため", tr.text)
        self.assertEqual(len(tr.segments), len(finals))
        self.assertLess(tr.segments[0].start, 1.0)
        self.assertAlmostEqual(tr.duration, len(self.pcm) / 16000, places=1)
        with self.assertRaises(RuntimeError):  # a stream in progress
            self.asr.feed(self.pcm[:1600])
            self.asr.transcribe(WAV)
        self.asr.finish()

    def test_stream_iterator_ends_with_transcript(self) -> None:
        chunks = (self.pcm[i: i + 3200] for i in range(0, self.pcm.size, 3200))
        evs = list(self.asr.stream(chunks))
        self.assertEqual(evs[-1].kind, "end")
        self.assertIn("点検のため", evs[-1].transcript.text)
        self.assertTrue(any(e.kind == "final" for e in evs))

    def test_bad_input_does_not_begin_a_stream(self) -> None:
        # S-07: input that cannot be read as PCM raises before a stream begins
        if self.asr._active:
            self.asr.finish()
        self.assertFalse(self.asr._active)
        with self.assertRaises((TypeError, ValueError)):
            self.asr.feed(np.array([{"x": 1}], dtype=object))
        self.assertFalse(self.asr._active)

    def test_broken_input_is_repaired(self) -> None:
        bad = self.pcm.copy()
        bad[16000:16100] = np.nan
        bad[32000:32010] = np.inf
        bad[48000:48010] = -40.0
        before = int(self.asr.stats().get("input_repaired", 0))
        tr = self.asr.transcribe(bad)
        self.assertGreater(int(self.asr.stats()["input_repaired"]), before)
        self.assertIn("点検のため", tr.text)
        n = int(self.asr.stats()["input_repaired"])
        self.asr.transcribe(self.pcm * 32768)  # a wrong scale: clipped, no failure (text not guaranteed)
        self.assertGreater(int(self.asr.stats()["input_repaired"]), n)


class CommandLineTests(unittest.TestCase):
    def test_two_inputs_never_write_one_file(self) -> None:
        import contextlib
        import io

        from sherpa_embed_asr.__main__ import main

        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            main(["day1/meeting.wav", "day2/meeting.wav", "-o", "out"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("meeting.txt", err.getvalue())


if __name__ == "__main__":
    unittest.main()
