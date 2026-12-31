"""Multichannel input (docs/MULTICHANNEL_PLAN.md stage 2): push_pcm_channels
with input_mode=mix (today's path) and separate (one microphone per speaker)."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402
WAVS = asr_model_dir(REPO) / "test_wavs"


def _engine(events: list, options: str = "", config: str = "configs/asr_default.json"):
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / config).resolve(REPO)
    cfg.emit_partials = False
    eng = NativeStreamingAsr(cfg, on_event=events.append, seibunka=False, correction=False, native_options=options)
    eng.init()
    return eng


def _finals(events: list) -> list[dict]:
    return [e for e in events if e["type"] == "final" and e.get("text")]


def _plain(text: str) -> str:
    from sherpa_embed_asr.cer import normalize_for_cer

    return normalize_for_cer(text)


@unittest.skipUnless(library() is not None and has_sherpa() and (WAVS / "1.wav").is_file(),
                     "native build with models required")
class MultichannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        cls.a = read_wav(WAVS / "1.wav")[0]  # long
        cls.b = read_wav(WAVS / "5.wav")[0]
        sr = 16000
        # B starts in the middle of A: about 9 s of two people at once
        b0 = sr + len(cls.a) // 3
        n = b0 + len(cls.b) + sr
        own_a = np.zeros(n, np.float32)
        own_b = np.zeros(n, np.float32)
        own_a[sr: sr + len(cls.a)] = cls.a
        own_b[b0: b0 + len(cls.b)] = cls.b
        rng = np.random.default_rng(0)
        leak = 10 ** (-12 / 20)  # each microphone hears the other person 12 dB lower, 1 m further (3 ms)
        cls.ch0 = own_a + leak * np.roll(own_b, 48) + rng.standard_normal(n).astype(np.float32) * 3e-4
        cls.ch1 = own_b + leak * np.roll(own_a, 48) + rng.standard_normal(n).astype(np.float32) * 3e-4

    def _run(self, x: np.ndarray, options: str) -> list[dict]:
        events: list = []
        eng = _engine(events, options)
        try:
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
        return _finals(events)

    def test_mix_is_push_pcm(self) -> None:
        """mix (default): the channels' mean through today's path."""
        x = np.stack([self.ch0, self.ch1], axis=1)
        mixed = self._run(x, "")
        events: list = []
        eng = _engine(events)
        try:
            mean = x.mean(axis=1).astype(np.float32)
            for i in range(0, mean.size, 1600):
                eng.push_pcm(mean[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
        self.assertEqual([e["text"] for e in mixed], [e["text"] for e in _finals(events)])
        self.assertTrue(all(e.get("channel") == 0 for e in mixed))

    def test_separate_transcribes_both_speakers(self) -> None:
        x = np.stack([self.ch0, self.ch1], axis=1)
        finals = self._run(x, "input_mode=separate;channel_speakers=田中,佐藤")
        by = {}
        for e in finals:
            by.setdefault(e.get("speaker"), "")
            by[e.get("speaker")] += e["text"]
            self.assertIn(e.get("channel"), (0, 1))
            self.assertEqual(e["speaker"], ["田中", "佐藤"][e["channel"]])
        self.assertEqual(set(by), {"田中", "佐藤"})
        from sherpa_embed_asr.cer import character_error_ops

        ref_a = "気象庁は、雪や路面の凍結による交通への影響、暴風雪や高波に警戒するとともに、雪崩や屋根からの落雪にも十分注意するよう呼びかけています。"
        ref_b = "持ち主とはぐれた傘が風で舞い看板もなぎ倒されてしまったようです。"
        # both people are written although they spoke at once, each under their own name
        self.assertLess(character_error_ops(_plain(ref_a), _plain(by["田中"])).cer, 0.25, by)
        self.assertLess(character_error_ops(_plain(ref_b), _plain(by["佐藤"])).cer, 0.35, by)

    def test_bad_samples_do_not_stay_in_the_filters(self) -> None:
        """NaN / Inf from a glitching driver, while someone speaks: the canceller's and the demixer's
        adaptive filters would keep them for the rest of the stream."""
        for x, options, config in (
            (np.stack([self.ch0, self.ch1], axis=1), "input_mode=separate;channel_xtc=1", "configs/asr_default.json"),
            (self._close_pair(), "input_mode=array", "configs/asr_diarization.json"),
        ):
            with self.subTest(options=options):
                bad = x.copy()
                bad[2 * 16000, 0], bad[2 * 16000 + 1, 0], bad[5 * 16000, 1] = np.nan, np.inf, np.nan
                good, repaired = (_plain("".join(f["text"] for f in self._run_cfg(v, options, config)[1]))
                                  for v in (x, bad))
                self.assertGreater(len(good), 20)
                self.assertGreater(len(repaired), 0.9 * len(good), f"{good} | {repaired}")

    def test_quieter_speaker_kept_in_overlap(self) -> None:
        """A microphone 10 dB lower (gain, or a soft voice): the gate learns
        what each channel hears of the others, not raw levels."""
        x = np.stack([self.ch0, self.ch1 * 10 ** (-10 / 20)], axis=1)
        finals = self._run(x, "input_mode=separate")
        b = "".join(e["text"] for e in finals if e.get("speaker") == "ch_1")
        from sherpa_embed_asr.cer import character_error_ops

        ref_b = "持ち主とはぐれた傘が風で舞い看板もなぎ倒されてしまったようです。"
        self.assertLess(character_error_ops(_plain(ref_b), _plain(b)).cer, 0.35, b)

    def test_noisy_room_keeps_both_speakers(self) -> None:
        """A fan / air conditioning about 18 dB under the voices (each
        microphone its own noise): the gate decides on the levels above the
        noise floor; on raw levels it dropped most of the speech
        (docs/MULTICHANNEL_PLAN.md §1d)."""
        rng = np.random.default_rng(3)
        n = self.ch0.size
        speech = np.sqrt(np.mean(self.a[np.abs(self.a) > 0.01 * np.abs(self.a).max()] ** 2))
        chans = []
        for k, ch in enumerate((self.ch0, self.ch1)):
            spec = np.fft.rfft(rng.standard_normal(n))
            f = np.fft.rfftfreq(n, 1 / 16000)
            noise = np.fft.irfft(spec / np.sqrt(np.maximum(f, 50.0) / 50.0), n)  # pink, mostly low
            noise *= speech * 10 ** (-18 / 20) / np.sqrt(np.mean(noise ** 2))
            chans.append((ch + noise).astype(np.float32))
        finals = self._run(np.stack(chans, axis=1), "input_mode=separate")
        by: dict = {}
        for e in finals:
            by[e.get("speaker")] = by.get(e.get("speaker"), "") + e["text"]
        from sherpa_embed_asr.cer import character_error_ops

        ref_a = "気象庁は、雪や路面の凍結による交通への影響、暴風雪や高波に警戒するとともに、雪崩や屋根からの落雪にも十分注意するよう呼びかけています。"
        ref_b = "持ち主とはぐれた傘が風で舞い看板もなぎ倒されてしまったようです。"
        self.assertLess(character_error_ops(_plain(ref_a), _plain(by.get("ch_0", ""))).cer, 0.3, by)
        self.assertLess(character_error_ops(_plain(ref_b), _plain(by.get("ch_1", ""))).cer, 0.4, by)

    def _close_pair(self) -> np.ndarray:
        """Two microphones 10 cm apart on one device: A from the left, B from
        the right (arrival 4 / -3 samples apart), a short room tail, B
        overlapping the middle of A."""
        n = self.ch0.size
        sr = 16000
        sa = np.zeros(n, np.float32)
        sb = np.zeros(n, np.float32)
        b0 = sr + len(self.a) // 3
        sa[sr: sr + len(self.a)] = self.a
        sb[b0: b0 + len(self.b)] = self.b
        rng = np.random.default_rng(0)
        tail = rng.standard_normal(2400) * np.exp(-np.arange(2400) / 700) * 0.05

        def at(x: np.ndarray, d: float) -> np.ndarray:
            X = np.fft.rfft(x)
            y = np.fft.irfft(X * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * d), n)
            return np.convolve(y, tail, "full")[:n] * 0.3 + y

        ch0 = at(sa, 0) + at(sb, 0) + rng.standard_normal(n) * 3e-4
        ch1 = at(sa, 4.0) * 0.95 + at(sb, -3.0) * 1.05 + rng.standard_normal(n) * 3e-4
        return np.stack([ch0, ch1], axis=1).astype(np.float32)

    def _run_cfg(self, x: np.ndarray, options: str, config: str) -> tuple[dict, list[dict]]:
        events: list = []
        eng = _engine(events, options, config)
        try:
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
            st = eng.input_status()
        finally:
            eng.close()
        return st, _finals(events)

    def test_array_separates_a_close_pair(self) -> None:
        """input_mode=array (docs/MULTICHANNEL_PLAN.md §1e): AuxIVA writes the
        overlapped words the mean of the two microphones loses."""
        x = self._close_pair()
        st, finals = self._run_cfg(x, "input_mode=array", "configs/asr_diarization.json")
        self.assertEqual(st["mode"], "array")
        text = _plain("".join(e["text"] for e in finals))
        for w in ("気象庁", "傘", "看板", "落雪"):
            self.assertIn(w, text, text)
        self.assertTrue(all(e.get("spk_id") for e in finals))  # speakers by voice, not ch_0 / ch_1
        _, mixed = self._run_cfg(x, "input_mode=mix", "configs/asr_diarization.json")
        self.assertNotIn("傘", _plain("".join(e["text"] for e in mixed)))  # today's mean loses it
        # without diarization (speakers cannot be told by voice): the mean, as before
        st, _ = self._run_cfg(x, "input_mode=array", "configs/asr_default.json")
        self.assertEqual(st["mode"], "mix")

    def test_stats_can_be_read_during_first_multichannel_setup(self) -> None:
        """Concurrent stats reads must not race the first channels-vector allocation."""
        x = np.stack([self.ch0[: 8 * 16000], self.ch1[: 8 * 16000]], axis=1)
        events: list = []
        eng = _engine(events, "input_mode=separate")
        stop = threading.Event()
        errors: list[str] = []

        def read_stats() -> None:
            while not stop.is_set():
                try:
                    stats = json.loads(eng._read_text(eng._lib.asr_engine_stats_json))
                    self.assertIn("diarization_active", stats)
                    self.assertIn("audio_conditioning", stats)
                except Exception as exc:
                    errors.append(str(exc))
                    stop.set()

        reader = threading.Thread(target=read_stats)
        reader.start()
        try:
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
        finally:
            stop.set()
            reader.join()
            eng.close()
        self.assertFalse(errors, errors)

    def test_diarizer_counters_never_go_back(self) -> None:
        """Stats read while the worker is inside a final: live counters, not 0 or an old value."""
        eng = _engine([], "", "configs/asr_diarization.json")
        stop = threading.Event()
        seen: list[int] = []

        def read_stats() -> None:
            while not stop.is_set():
                seen.append(json.loads(eng._read_text(eng._lib.asr_engine_stats_json))["embed_calls"])

        reader = threading.Thread(target=read_stats)
        reader.start()
        try:
            for i in range(0, self.ch0.size, 1600):
                eng.push_pcm(self.ch0[i: i + 1600])
            eng.flush()
        finally:
            stop.set()
            reader.join()
            eng.close()
        self.assertGreater(max(seen), 0)
        self.assertEqual(seen, sorted(seen))

    def test_auto_high_channel_count_stays_mix(self) -> None:
        """64 identical channels exercise the bounded auto-analysis path without allocating 64 VADs."""
        mono = self.ch0[: 4 * 16000]
        x = np.repeat(mono[:, None], 64, axis=1)
        st, _ = self._auto(x)
        self.assertEqual(st["mode"], "mix", st)

    def test_mix_turns_over_a_channel_in_opposite_phase(self) -> None:
        """A balanced cable on a stereo input: the mean cancelled the voice, no text at all."""
        noise = np.random.default_rng(3).normal(0, 3e-4, self.ch0.size).astype(np.float32)
        one, _ = self._run_one(self.ch0)
        st, finals = self._run_cfg(np.stack([self.ch0, noise - self.ch0], axis=1), "input_mode=mix", "configs/asr_default.json")
        self.assertEqual(st["inverted_channels"], 1)
        from sherpa_embed_asr.cer import character_error_ops

        ops = character_error_ops(one, _plain("".join(e["text"] for e in finals)))
        self.assertLessEqual(ops.sub + ops.ins + ops.delete, len(one) // 20)

    def _run_one(self, x: np.ndarray) -> tuple[str, list[dict]]:
        events: list = []
        eng = _engine(events)
        try:
            for i in range(0, x.size, 1600):
                eng.push_pcm(x[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
        return _plain("".join(e["text"] for e in _finals(events))), _finals(events)

    def test_auto_does_not_choose_the_array(self) -> None:
        """One person before two microphones 10 cm apart (own reverberation in
        each): auto took the array, which lost half the words. Mix."""
        rng = np.random.default_rng(5)
        n = 4800
        tail = np.exp(-6.9 * np.arange(n) / n)
        both = []
        for lag in (0, 4):
            h = rng.standard_normal(n) * tail * 0.08
            h[lag] += 1.0
            both.append(np.convolve(self.ch0, h)[: self.ch0.size])
        x = np.stack(both, axis=1).astype(np.float32)
        x *= 0.5 / np.abs(x).max()
        st, _ = self._run_cfg(x, "input_mode=auto", "configs/asr_diarization.json")
        self.assertLess(st["coherence"], 0.8)  # what the array was chosen by
        self.assertEqual(st["mode"], "mix")

    def test_auto_keeps_a_copied_channel_mixed_with_diarization(self) -> None:
        """One microphone on both channels (most "stereo" files): never array."""
        x = np.stack([self.ch0, self.ch0], axis=1)
        st, _ = self._run_cfg(x, "input_mode=auto", "configs/asr_diarization.json")
        self.assertEqual(st["mode"], "mix")

    def _auto(self, x: np.ndarray) -> tuple[dict, list[dict]]:
        events: list = []
        eng = _engine(events, "input_mode=auto")
        try:
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
            st = eng.input_status()
        finally:
            eng.close()
        return st, _finals(events)

    def test_auto_picks_separate_for_one_microphone_per_speaker(self) -> None:
        st, finals = self._auto(np.stack([self.ch0, self.ch1], axis=1))
        self.assertEqual(st["mode"], "separate", st)
        self.assertEqual({e.get("speaker") for e in finals}, {"ch_0", "ch_1"})

    def test_auto_picks_mix_for_stereo_of_one_place(self) -> None:
        """One microphone on two channels, and a coincident stereo pair (the
        voices louder on one side, but the same waveform): mix, today's path."""
        mono = (self.ch0 + self.ch1) / 2
        st, finals = self._auto(np.stack([mono, mono * 0.8], axis=1))
        self.assertEqual(st["mode"], "mix", st)
        self.assertTrue(finals and all(e.get("speaker") is None for e in finals))
        a = np.roll(self.ch0, 0)
        b = self.ch1
        xy = np.stack([a + 0.3 * b, 0.3 * a + b], axis=1)  # each voice ~10 dB to one side, coherent
        st, _ = self._auto(xy)
        self.assertEqual(st["mode"], "mix", st)

    def test_channel_speakers_rename_list_and_turns(self) -> None:
        x = np.stack([self.ch0, self.ch1], axis=1)
        events: list = []
        eng = _engine(events, "input_mode=separate")
        try:
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.drain()
            sp = eng.speakers()
            self.assertEqual({r["id"] for r in sp}, {"ch_0", "ch_1"})
            self.assertTrue(all(r["seconds"] > 0 and r["pieces"] > 0 for r in sp))
            eng.rename_speaker("ch_1", "佐藤")
            user = [e for e in events if e["type"] == "speaker_relabel" and e.get("kind") == "user"]
            self.assertTrue(user and user[-1]["names"].get("ch_1") == "佐藤", user[-1:])
            self.assertEqual({r["id"]: r["name"] for r in eng.speakers()}["ch_1"], "佐藤")
            with self.assertRaises(RuntimeError):  # the speakers are the microphones
                eng.merge_speakers("ch_1", "ch_0")
            eng.flush()
        finally:
            eng.close()
        turns = [e for e in events if e["type"] == "turn"]
        self.assertTrue(turns)
        self.assertTrue({t["spk_id"] for t in turns} <= {"ch_0", "ch_1"})
        self.assertTrue(any(t["kind"] == "closed" for t in turns))

    def test_channel_diarization_labels_by_voice(self) -> None:
        """With diarization the default is speakers by voice in every channel, the
        host's own microphone (channel 0) too: the channels still split the
        overlap. channel_diarization=0: the channel is the speaker."""
        x = np.stack([self.ch0, self.ch1], axis=1)
        events: list = []
        eng = _engine(events, "input_mode=separate", "configs/asr_diarization.json")
        try:
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
        finals = _finals(events)
        self.assertTrue(finals)
        off: list = []
        eng = _engine(off, "input_mode=separate;channel_diarization=0", "configs/asr_diarization.json")
        try:
            eng.push_pcm_channels(x)
            eng.flush()
        finally:
            eng.close()
        self.assertEqual({e["speaker"] for e in _finals(off)}, {"ch_0", "ch_1"})
        self.assertTrue(all(e.get("speaker", "").startswith("spk_") for e in finals), [e.get("speaker") for e in finals])
        self.assertEqual({e["channel"] for e in finals}, {0, 1})

    def test_vad_rests_on_a_muted_channel(self) -> None:
        """While one side talks for long the other channel is muted and its VAD
        rests; a voice after that is still found whole, at its time."""
        rest = np.zeros(12 * 16000, np.float32)
        ch0 = np.concatenate([self.ch0, rest, self.ch0])
        ch1 = np.concatenate([np.zeros_like(self.ch0), rest, np.zeros_like(self.ch0)])
        events: list = []
        eng = _engine(events, "input_mode=separate")
        try:
            for i in range(0, ch0.size, 1600):
                eng.push_pcm_channels(np.stack([ch0, ch1], axis=1)[i: i + 1600])
            skipped = json.loads(eng._read_text(eng._lib.asr_engine_stats_json))["vad_skipped_sec"]
            eng.flush()
        finally:
            eng.close()
        self.assertGreater(skipped, 0.6 * ch1.size / 16000)  # channel 1 all along, channel 0 in the rest
        shift = (self.ch0.size + rest.size) / 16000
        first = [e for e in _finals(events) if e["t0"] < shift - 1]
        again = [e for e in _finals(events) if e["t0"] >= shift - 1]
        self.assertTrue(first)
        # the same words (the gate's dither differs: a near-tie may flip), from the same start
        from sherpa_embed_asr.cer import character_error_ops

        said = ["".join(_plain(e["text"]) for e in part) for part in (first, again)]
        self.assertLess(character_error_ops(*said).cer, 0.12, said)
        self.assertAlmostEqual(first[0]["t0"] + shift, again[0]["t0"], delta=0.2)

    def test_fixed_channel_among_speakers_by_voice(self) -> None:
        """channel_fixed_speakers=1: the first channel (the host's microphone) keeps its channel as
        the speaker, the others are labelled by voice; it can change for the next stream."""
        x = np.stack([self.ch0, self.ch1], axis=1)
        events: list = []
        eng = _engine(events, "input_mode=separate;channel_diarization=1", "configs/asr_diarization.json")

        def speakers() -> dict[int, set]:
            events.clear()
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
            got: dict[int, set] = {}
            for e in _finals(events):
                got.setdefault(e["channel"], set()).add(e["speaker"])
            return got

        try:
            self.assertEqual(eng._lib.asr_engine_set_options(eng._handle, b"channel_fixed_speakers=1"), 0)
            fixed = speakers()
            self.assertEqual(fixed[0], {"ch_0"})
            self.assertTrue(all(s.startswith("spk_") for s in fixed[1]), fixed)
            listed = {s["id"] for s in eng.speakers()}
            self.assertTrue(listed and all(s.startswith("spk_") for s in listed), listed)
            self.assertFalse([e for e in events if e["type"] == "speaker_relabel" and "ch_0" in str(e)])
            self.assertEqual(eng._lib.asr_engine_set_options(eng._handle, b"channel_fixed_speakers=0"), 0)
            by_voice = speakers()
            self.assertTrue(all(s.startswith("spk_") for s in by_voice[0] | by_voice[1]), by_voice)
        finally:
            eng.close()

    def test_default_speaker_ids_and_count_change(self) -> None:
        x = np.stack([self.ch0, self.ch1], axis=1)
        events: list = []
        eng = _engine(events, "input_mode=separate")
        try:
            eng.push_pcm_channels(x[:16000])
            with self.assertRaises(RuntimeError):
                eng.push_pcm_channels(np.stack([self.ch0, self.ch1, self.ch1], axis=1)[16000:32000])
            with self.assertRaises(RuntimeError):  # one channel in the middle of a multichannel stream
                eng.push_pcm(self.ch0[16000:32000])
            eng.reset()
            # after a reset another channel count (here one: today's path) is fine
            eng.push_pcm(self.ch0[:32000])
            eng.reset()
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
        self.assertTrue({e.get("speaker") for e in _finals(events)} <= {"ch_0", "ch_1"})
        self.assertTrue(_finals(events))

    def test_input_mode_changes_between_streams(self) -> None:
        from sherpa_embed_asr.errors import NativeError

        x = np.stack([self.ch0, self.ch1], axis=1)

        def stream(eng, events: list) -> list[dict]:
            events.clear()
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
            return _finals(events)

        events: list = []
        eng = _engine(events, "input_mode=mix")
        try:
            self.assertTrue(all(not e.get("speaker") for e in stream(eng, events)))
            eng.set_input_mode("separate")
            got = stream(eng, events)
            self.assertEqual({e["speaker"] for e in got}, {"ch_0", "ch_1"})
            self.assertEqual(eng.input_status()["mode"], "separate")
            with self.assertRaises(NativeError) as ctx:
                eng.set_input_mode("stereo")
            self.assertEqual(ctx.exception.code_name, "ASR_ERR_INVALID_ARGUMENT")
            eng.push_pcm_channels(x[:16000])
            with self.assertRaises(NativeError) as ctx:  # the open stream keeps its mode
                eng.set_input_mode("mix")
            self.assertEqual(ctx.exception.code_name, "ASR_ERR_BUSY")
            eng.set_input_mode("separate")  # no change: fine
            eng.reset()
            eng.set_input_mode("auto")
            eng.push_pcm_channels(x[:1600])  # held until auto decides
            with self.assertRaises(NativeError):
                eng.set_input_mode("mix")
            eng.reset()
            eng.set_input_mode("mix")
            self.assertTrue(all(e["channel"] == 0 for e in stream(eng, events)))
        finally:
            eng.close()
        fresh: list = []
        eng = _engine(fresh, "input_mode=separate")
        try:
            self.assertEqual([(e["channel"], e["text"]) for e in stream(eng, fresh)],
                             [(e["channel"], e["text"]) for e in got])
        finally:
            eng.close()

    def test_channel_xtc_changes_between_streams(self) -> None:
        """The host removed the echo itself: crosstalk cancellation goes off for the next stream."""
        x = np.stack([self.ch0 + 0.3 * self.ch1, self.ch1 + 0.3 * self.ch0], axis=1)

        def stream(eng, events: list) -> list[tuple]:
            events.clear()
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
            return [(e["channel"], e["text"], e["t0"], e["t1"]) for e in _finals(events)]

        want: dict[int, list] = {}
        for xtc in (0, 1):
            events: list = []
            eng = _engine(events, f"input_mode=separate;channel_xtc={xtc}")
            try:
                want[xtc] = stream(eng, events)
            finally:
                eng.close()
        self.assertNotEqual(want[0], want[1])
        events = []
        eng = _engine(events, "input_mode=separate")
        try:
            for xtc in (0, 1):
                self.assertEqual(eng._lib.asr_engine_set_options(eng._handle, b"channel_xtc=%d" % xtc), 0)
                self.assertEqual(stream(eng, events), want[xtc])
        finally:
            eng.close()

    def test_relabel_changed_only_sends_the_same_speakers_once(self) -> None:
        """relabel_changed_only=1: applied in order, the shorter batches end at
        the speakers of the full ones, and an unchanged piece is not sent again."""
        from sherpa_embed_asr.audio_io import read_wav

        pause = np.zeros(8000, np.float32)
        x = np.concatenate([p for k in (1, 2, 3, 4, 5, 1, 3) for p in (read_wav(WAVS / f"{k}.wav")[0], pause)])

        def run(options: str) -> tuple[dict, list, object, list]:
            events: list = []
            eng = _engine(events, options, "configs/asr_diarization.json")
            self.addCleanup(eng.close)
            for i in range(0, x.size, 1600):
                eng.push_pcm(x[i: i + 1600])
            eng.flush()
            batches = [e["segments"] for e in events if e["type"] == "speaker_relabel"]
            return {(s["t0"], s["t1"]): s["to"] for b in batches for s in b}, batches, eng, events

        full, every, _, _ = run("")
        told, changed, eng, events = run("relabel_changed_only=1")
        live = {(s["t0"], s["t1"]): s["from"] for b in every for s in b}
        self.assertTrue(full)
        self.assertEqual({**live, **told}, full)
        self.assertLess(sum(map(len, changed)), sum(map(len, every)))
        self.assertEqual(eng.relabel_speakers(), [])  # nothing new
        # a rename changes only names: they go out, once
        who = next(iter(full.values()))
        for sent in (True, False):
            events.clear()
            eng.rename_speaker(who, "田中")
            named = [s for e in events if e["type"] == "speaker_relabel" for s in e["segments"] if s["to"] == who]
            self.assertEqual(bool(named), sent)
            self.assertTrue(all(s["name"] == "田中" for s in named))

    def test_text_events_carry_the_finals_channel(self) -> None:
        from sherpa_embed_asr.native_engine import NativeStreamingAsr
        from sherpa_embed_asr.pipeline import AsrHarnessConfig

        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
        cfg.emit_partials = False
        events: list = []
        eng = NativeStreamingAsr(cfg, on_event=events.append, native_options="input_mode=separate")
        eng.init()
        try:
            x = np.stack([self.ch0, self.ch1], axis=1)
            for i in range(0, x.shape[0], 1600):
                eng.push_pcm_channels(x[i: i + 1600])
            eng.flush()
        finally:
            eng.close()
        texts = [e for e in events if e["type"] in ("normalized", "correction")]
        if not texts:
            self.skipTest("the text stages are off (no table)")
        channel = {(e["channel"], round(e["t0_unix"], 3)) for e in _finals(events)}
        self.assertEqual({e["channel"] for e in texts}, {0, 1})
        for e in texts:
            self.assertIn((e["channel"], round(e["t0_unix"], 3)), channel)


if __name__ == "__main__":
    unittest.main()
