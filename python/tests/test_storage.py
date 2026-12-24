"""Storage (docs/STORAGE.md): sealed settings packs, saved sessions, the user folder."""

from __future__ import annotations

import ctypes
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path

from native_build import has_sherpa, library
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
ASR = asr_model_dir(REPO) / "tokens.txt"
EMB = REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
WAV = REPO / "testdata/fixtures/multi_spk_synth_16k.wav"
OPTS = "parallel_workers=1;emit_partials=0;seibunka=0;correction_suggest=0"


class UserDirTests(unittest.TestCase):
    def test_python_rule(self) -> None:
        from sherpa_embed_asr.storage import user_dir, user_path

        self.assertEqual(user_dir("/x/y"), Path("/x/y"))
        old = os.environ.get("SHERPA_EMBED_ASR_USER_DIR")
        os.environ["SHERPA_EMBED_ASR_USER_DIR"] = "/tmp/sea-env-dir"
        try:
            self.assertEqual(user_dir(), Path("/tmp/sea-env-dir"))
            self.assertEqual(user_path("a/b.seases"), Path("/tmp/sea-env-dir/a/b.seases"))
        finally:
            if old is None:
                os.environ.pop("SHERPA_EMBED_ASR_USER_DIR", None)
            else:
                os.environ["SHERPA_EMBED_ASR_USER_DIR"] = old
        self.assertEqual(user_path("/abs/f"), Path("/abs/f"))

    @unittest.skipIf(library() is None, "native library not built")
    def test_native_matches_python(self) -> None:
        from sherpa_embed_asr.native_engine import load_library, native_user_dir
        from sherpa_embed_asr.storage import user_dir

        lib = load_library(library())
        lib.asr_user_dir.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_user_dir.restype = ctypes.c_int
        self.assertEqual(native_user_dir("", lib), str(user_dir()))
        self.assertEqual(native_user_dir("/opt/ユーザー", lib), "/opt/ユーザー")


@unittest.skipUnless(library() is not None and has_sherpa() and ASR.is_file() and EMB.is_file() and WAV.is_file(),
                     "native build with sherpa-onnx and the models required")
class SessionTests(unittest.TestCase):
    def _asr(self, extra: str = ""):
        from sherpa_embed_asr.native_engine import NativeStreamingAsr
        from sherpa_embed_asr.pipeline import AsrHarnessConfig

        cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json").resolve(REPO)
        cfg.emit_partials = False
        a = NativeStreamingAsr(cfg, on_event=lambda e: None, root=REPO, native_options=f"{OPTS};{extra}")
        a.init()
        return a

    def _transcript(self, a) -> dict:
        lib, h = a._lib, a._handle
        lib.asr_engine_export.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        lib.asr_engine_export.restype = ctypes.c_int
        n = lib.asr_engine_export(h, b"json", None, 0)
        buf = ctypes.create_string_buffer(n + 1)
        lib.asr_engine_export(h, b"json", buf, n + 1)
        return json.loads(buf.value.decode("utf-8"))

    def test_session_audio_max_hours_bounds_the_held_audio(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        pcm, _ = read_wav(WAV)
        with tempfile.TemporaryDirectory() as td:
            a = self._asr(f"user_dir={td};session_audio=1;session_audio_max_hours={1 / 3600}")
            try:
                a.push_pcm(pcm[: 3 * 16000])
                a.flush()
                a.save_session_audio("held.wav")
                dropped = json.loads(a.stats_json())["session_audio_dropped"] if hasattr(a, "stats_json") else None
            finally:
                a.close()
            with wave.open(str(Path(td) / "held.wav")) as w:
                self.assertEqual(w.getnframes(), 16000)  # 1 s kept
            if dropped is not None:
                self.assertEqual(dropped, 2 * 16000)

    def test_session_round_trip_and_continue(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        pcm, _ = read_wav(WAV)
        half = len(pcm) // 2
        with tempfile.TemporaryDirectory() as td:
            opts = f"user_dir={td};session_audio=1"
            a = self._asr(opts)
            try:
                a.push_pcm(pcm[:half])
                a.flush()
                before = self._transcript(a)
                speakers = a.speakers()
                a.export_session("meeting.seases", passphrase="合言葉")  # relative: under user_dir
                a.save_session_audio("meeting.wav")
            finally:
                a.close()
            path = Path(td) / "meeting.seases"
            raw = path.read_bytes()
            self.assertEqual(raw[:8], b"SEASEC01")  # sealed
            for seg in before.get("segments", [])[:3]:
                self.assertNotIn(seg["text"].encode("utf-8"), raw)
            if os.name != "nt":
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            with wave.open(str(Path(td) / "meeting.wav")) as w:
                self.assertEqual(w.getframerate(), 16000)
                self.assertGreater(w.getnframes(), half - 16000)

            b = self._asr(opts)
            try:
                with self.assertRaises(RuntimeError):
                    b.import_session("meeting.seases", passphrase="違う")
                with self.assertRaises(RuntimeError):
                    b.import_session("meeting.seases")
                b.import_session(path, passphrase="合言葉")
                self.assertEqual(self._transcript(b), before)
                self.assertEqual([s["id"] for s in b.speakers()], [s["id"] for s in speakers])
                # the session goes on: new finals come after the saved ones
                b.push_pcm(pcm[half:])
                b.flush()
                after = self._transcript(b)
                n0 = len(before.get("segments", []))
                self.assertGreater(len(after.get("segments", [])), n0)
                t_end = max(s["end"] for s in before["segments"])
                self.assertTrue(all(s["start"] >= t_end - 0.05 for s in after["segments"][n0:]))
                b.save_session_audio(Path(td) / "all.wav")
                with wave.open(str(Path(td) / "all.wav")) as w:
                    self.assertGreater(w.getnframes(), len(pcm) - 32000)
            finally:
                b.close()

    def test_settings_pack_sealing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            a = self._asr(f"user_dir={td}")
            try:
                a.export_settings("plain.seaset", flags=1)  # options only: plain, portable
                a.export_settings("sealed.seaset", flags=1, passphrase="pw")
                a.export_settings("device.seaset", flags=1 | (1 << 17))  # ASR_STORE_SEAL
            finally:
                a.close()
            self.assertEqual((Path(td) / "plain.seaset").read_bytes()[:8], b"SEASET01")
            self.assertEqual((Path(td) / "sealed.seaset").read_bytes()[:8], b"SEASEC01")
            self.assertEqual((Path(td) / "device.seaset").read_bytes()[:8], b"SEASEC01")
            if os.name != "nt":
                self.assertTrue((Path(td) / "keys" / "device.key").is_file())
            b = self._asr(f"user_dir={td}")
            try:
                b.import_settings("plain.seaset")
                b.import_settings("sealed.seaset", passphrase="pw")
                b.import_settings("device.seaset")
                with self.assertRaises(RuntimeError):
                    b.import_settings("sealed.seaset", passphrase="nope")
            finally:
                b.close()


if __name__ == "__main__":
    unittest.main()
