"""The voiceprint store without an engine (asr_voiceprint_db_*, docs/VOICEPRINT_DB.md).

* one person at a time: enroll, rename, switch off, remove a sample, delete —
  each written at once (encrypted), the others left as they are
* two holders of one file: a change by one is read back by the other before
  it writes, so neither undoes the other's
* a store that cannot be opened is never overwritten
* an engine with the same voiceprint_store: reload / reset picks the change
  up, and its own enroll / delete write the file at once
"""

from __future__ import annotations

import ctypes
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library, load_library
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
ASR = asr_model_dir(REPO) / "tokens.txt"
EMB = REPO / "models/campplus_ja_k2.onnx"
WAV = REPO / "testdata/fixtures/ja_synth_5s.wav"
WAV2 = REPO / "testdata/fixtures/ja_meeting_synth_16k.wav"
HAVE_LIB = library() is not None
HAVE_EMB = HAVE_LIB and has_sherpa() and EMB.is_file() and WAV.is_file()


def _crypto() -> bool:
    lib = load_library()
    lib.asr_seal_available.restype = ctypes.c_int
    return bool(lib.asr_seal_available())


@unittest.skipUnless(HAVE_LIB, "native library not built")
class VoiceprintDbTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="vpdb_"))
        enc = "1" if _crypto() else "0"
        self.opts = {"user_dir": str(self.dir), "voiceprint_encrypt": enc}

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def db(self, **extra: str):
        from sherpa_embed_asr.voiceprint_db import VoiceprintDb

        return VoiceprintDb(options={**self.opts, **extra}, root=REPO)

    def test_default_store_is_in_the_user_folder(self) -> None:
        with self.db() as db:
            self.assertEqual(Path(db.path), self.dir / "voiceprints.oed")
            self.assertEqual(db.list(), [])
            self.assertTrue(db.writable)
            self.assertIsNone(db.get("nobody"))
            self.assertFalse((self.dir / "voiceprints.oed").exists())  # written on the first change

    def test_missing_person_is_not_found(self) -> None:
        from sherpa_embed_asr.errors import NativeError

        with self.db() as db:
            for call in (lambda: db.delete("x"), lambda: db.rename("x", "X"), lambda: db.set_active("x", False),
                         lambda: db.remove_sample("x", "c1")):
                with self.assertRaises(NativeError) as cm:
                    call()
                self.assertEqual(cm.exception.code_name, "ASR_ERR_NOT_FOUND")
            with self.assertRaises(NativeError) as cm:
                db.enroll("", np.zeros(16000, np.float32))
            self.assertEqual(cm.exception.code_name, "ASR_ERR_INVALID_ARGUMENT")

    def test_too_long_file_is_refused_before_it_is_decoded(self) -> None:
        # over 30 min: refused from the stated length (WAV) or while reading
        # (MP3, no stated length), not after decoding the whole file
        import shutil as sh
        import subprocess
        import wave

        from sherpa_embed_asr.errors import NativeError

        files = []
        wav = self.dir / "long.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(1000)
            w.writeframes(b"\x00\x00" * 1000 * 1801)
        files.append(wav)
        if sh.which("ffmpeg"):
            mp3 = self.dir / "long.mp3"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
                            "-t", "1801", "-b:a", "8k", str(mp3)], check=True)
            files.append(mp3)
        with self.db() as db:
            for f in files:
                with self.subTest(f=f.suffix), self.assertRaises(NativeError) as cm:
                    db.enroll_file("p", f)
                self.assertEqual(cm.exception.code_name, "ASR_ERR_INVALID_ARGUMENT")
                self.assertIn("at most", str(cm.exception))

    def test_cut_file_enrolls_nothing(self) -> None:
        # a file cut short fails at its end: nothing of it is enrolled
        import wave

        from sherpa_embed_asr.errors import NativeError

        whole = self.dir / "whole.wav"
        with wave.open(str(whole), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x01\x00" * 16000 * 3)
        sources = [whole]
        import shutil as sh
        import subprocess

        if sh.which("ffmpeg"):  # containers that state their length (MP3 does not: a cut one just ends)
            for ext, args in (("flac", []), ("caf", ["-c:a", "pcm_s16le"])):
                f = self.dir / f"whole.{ext}"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(whole), *args, str(f)], check=True)
                sources.append(f)
        with self.db() as db:
            for src in sources:
                cut = self.dir / f"cut{src.suffix}"
                cut.write_bytes(src.read_bytes()[:-1001])
                with self.subTest(fmt=src.suffix), self.assertRaises(NativeError) as cm:
                    db.enroll_file("p", cut)
                self.assertEqual(cm.exception.code_name, "ASR_ERR_FORMAT")
            self.assertEqual(db.list(), [])
            self.assertFalse(Path(db.path).exists())

    @unittest.skipUnless(HAVE_EMB, "speaker model / sherpa-onnx not available")
    def test_one_person_at_a_time(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        with self.db() as db:
            n = db.enroll_file("yamada", WAV, "山田")
            self.assertGreater(n, 0)
            path = Path(db.path)
            self.assertTrue(path.is_file())
            if self.opts["voiceprint_encrypt"] == "1":
                head = path.read_bytes()[:8]
                self.assertEqual(head, b"SEAVPE01")
                self.assertNotIn("山田".encode(), path.read_bytes())
            pcm, sr = read_wav(WAV2)
            m = db.enroll("suzuki", pcm, sr, "鈴木")
            self.assertGreater(m, 0)
            rows = {r["id"]: r for r in db.list()}
            self.assertEqual(set(rows), {"yamada", "suzuki"})
            self.assertEqual(rows["yamada"]["name"], "山田")
            self.assertEqual(rows["yamada"]["samples"], n)

            # one person renamed / switched off: the other untouched
            db.rename("yamada", "山田太郎")
            db.set_active("yamada", False)
            rows = {r["id"]: r for r in db.list()}
            self.assertEqual((rows["yamada"]["name"], rows["yamada"]["status"]), ("山田太郎", "inactive"))
            self.assertEqual((rows["suzuki"]["name"], rows["suzuki"]["status"]), ("鈴木", "active"))
            db.set_active("yamada", True)

            # samples: unique ids, one removed
            more = db.enroll_file("yamada", WAV)
            detail = db.get("yamada")
            ids = [s["id"] for s in detail["sample_list"]]
            self.assertEqual(len(ids), n + more)
            self.assertEqual(len(set(ids)), len(ids))
            db.remove_sample("yamada", ids[0])
            self.assertEqual([s["id"] for s in db.get("yamada")["sample_list"]], ids[1:])

            # delete one person: the other stays (on disk as well)
            db.delete("yamada")
            self.assertEqual([r["id"] for r in db.list()], ["suzuki"])
        with self.db() as again:
            self.assertEqual([r["id"] for r in again.list()], ["suzuki"])

    @unittest.skipUnless(HAVE_EMB, "speaker model / sherpa-onnx not available")
    def test_two_holders_do_not_undo_each_other(self) -> None:
        with self.db() as a, self.db() as b:
            a.enroll_file("p1", WAV, "一")
            self.assertEqual([r["id"] for r in b.list()], ["p1"])  # read back
            b.enroll_file("p2", WAV, "二")
            a.rename("p1", "いち")  # a reads p2 first: p2 survives a's write
            self.assertEqual({r["id"]: r["name"] for r in b.list()}, {"p1": "いち", "p2": "二"})
            b.delete("p1")
            self.assertEqual([r["id"] for r in a.list()], ["p2"])

    @unittest.skipUnless(HAVE_EMB, "speaker model / sherpa-onnx not available")
    def test_two_processes_writing_at_once_keep_both(self) -> None:
        import subprocess
        import sys

        enc = self.opts["voiceprint_encrypt"]
        go = self.dir / "go"
        child = Path(__file__).with_name("vpdb_child.py")
        ready = [self.dir / f"ready_{p}" for p in "ab"]
        procs: list = []
        try:  # started inside: a failed second Popen still reaps the first
            for p, r in zip("ab", ready):
                procs.append(subprocess.Popen(
                    [sys.executable, str(child), str(self.dir), enc, str(go), str(WAV), p, str(r)]))
            import time
            deadline = time.monotonic() + 60
            while not all(r.exists() for r in ready):  # barrier: both opened the store
                self.assertTrue(all(pr.poll() is None for pr in procs), "a child exited early")
                self.assertLess(time.monotonic(), deadline, "children did not open the store")
                time.sleep(0.01)
            go.write_text("1")
            for pr in procs:
                self.assertEqual(pr.wait(120), 0)
        finally:  # a failed / hung run leaves no child behind
            for pr in procs:
                if pr.poll() is None:
                    pr.terminate()
                    try:
                        pr.wait(5)
                    except subprocess.TimeoutExpired:
                        pr.kill()
                        pr.wait(5)
        with self.db() as db:
            got = {r["id"]: r["name"] for r in db.list()}
        self.assertEqual(got, {f"{p}{i}": f"{p}-{i}" for p in "ab" for i in range(4)})

    @unittest.skipUnless(HAVE_LIB, "native library not built")
    def test_unreadable_store_is_never_overwritten(self) -> None:
        from sherpa_embed_asr.errors import NativeError

        bad = self.dir / "voiceprints.oed"
        bad.write_bytes(b"SEAVPE01" + b"\x00" * 64)
        before = bad.read_bytes()
        with self.db() as db:
            self.assertFalse(db.writable)
            self.assertEqual(db.list(), [])
            with self.assertRaises(NativeError) as cm:
                db.enroll("x", np.zeros(48000, np.float32) + 0.1)
            self.assertIn(cm.exception.code_name, ("ASR_ERR_ACCESS_DENIED", "ASR_ERR_NOT_READY",
                                                   "ASR_ERR_INVALID_ARGUMENT"))
            with self.assertRaises(NativeError):
                db.delete("x")
        self.assertEqual(bad.read_bytes(), before)


def _engine_lib() -> ctypes.CDLL:
    from sherpa_embed_asr.native_engine import _AsrConfig

    lib = load_library()
    lib.asr_config_init_defaults.argtypes = [ctypes.POINTER(_AsrConfig)]
    lib.asr_engine_create_ex.restype = ctypes.c_void_p
    lib.asr_engine_create_ex.argtypes = [ctypes.POINTER(_AsrConfig), ctypes.c_char_p]
    lib.asr_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.asr_engine_voiceprint_profiles.restype = ctypes.c_int
    lib.asr_engine_voiceprint_profiles.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
    lib.asr_engine_voiceprint_reload.restype = ctypes.c_int
    lib.asr_engine_voiceprint_reload.argtypes = [ctypes.c_void_p]
    lib.asr_engine_voiceprint_delete.restype = ctypes.c_int
    lib.asr_engine_voiceprint_delete.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.asr_engine_enroll_speaker.restype = ctypes.c_int
    lib.asr_engine_enroll_speaker.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int32,
                                              ctypes.c_char_p, ctypes.c_char_p]
    lib.asr_engine_reset.restype = ctypes.c_int
    lib.asr_engine_reset.argtypes = [ctypes.c_void_p]
    return lib


@unittest.skipUnless(HAVE_EMB and ASR.is_file(), "models / sherpa-onnx not available")
class EngineSharesTheStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="vpdb_eng_"))
        self.enc = "1" if _crypto() else "0"

    def tearDown(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_engine_and_db_on_one_file(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav
        from sherpa_embed_asr.native_engine import _AsrConfig
        from sherpa_embed_asr.voiceprint_db import VoiceprintDb

        lib = _engine_lib()
        opts = {"user_dir": str(self.dir), "voiceprint_encrypt": self.enc}
        with VoiceprintDb(options=opts, root=REPO) as db:
            db.enroll_file("p1", WAV, "一")
            cfg = _AsrConfig()
            lib.asr_config_init_defaults(ctypes.byref(cfg))
            cfg.enable_diarization = 1
            h = lib.asr_engine_create_ex(
                ctypes.byref(cfg),
                (f"root={REPO};user_dir={self.dir};voiceprint_encrypt={self.enc};diarization_backend=native;"
                 "voiceprint_store=voiceprints.oed;emit_partials=0").encode())
            self.assertTrue(h)
            try:
                buf = ctypes.create_string_buffer(1 << 16)

                def ids() -> list[str]:
                    lib.asr_engine_voiceprint_profiles(h, buf, len(buf))
                    return sorted(r["id"] for r in json.loads(buf.value))

                self.assertEqual(ids(), ["p1"])
                db.enroll_file("p2", WAV, "二")
                self.assertEqual(ids(), ["p1"])  # not yet read
                self.assertEqual(lib.asr_engine_voiceprint_reload(h), 0)
                self.assertEqual(ids(), ["p1", "p2"])
                db.delete("p1")
                self.assertEqual(lib.asr_engine_reset(h), 0)  # a reset reads it as well
                self.assertEqual(ids(), ["p2"])

                # the engine's own enroll writes the file at once, after reading db's change
                db.rename("p2", "に")
                pcm, _ = read_wav(WAV)
                pcm = np.ascontiguousarray(pcm, dtype=np.float32)
                n = lib.asr_engine_enroll_speaker(h, pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                                  pcm.size, b"p3", "三".encode())
                self.assertGreater(n, 0)
                self.assertEqual({r["id"]: r["name"] for r in db.list()}, {"p2": "に", "p3": "三"})
                self.assertEqual(lib.asr_engine_voiceprint_delete(h, b"p2"), 0)
                self.assertEqual([r["id"] for r in db.list()], ["p3"])
            finally:
                lib.asr_engine_destroy(h)


    def test_voiceprints_of_another_model_are_not_compared(self) -> None:
        """docs/VOICEPRINT_DB.md §7: the store tells which speaker model made it."""
        from sherpa_embed_asr.errors import NativeError
        from sherpa_embed_asr.native_engine import _AsrConfig
        from sherpa_embed_asr.voiceprint_db import VoiceprintDb

        lib = _engine_lib()
        lib.asr_engine_init_warnings.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        store = self.dir / "voiceprints.oed"
        opts = {"user_dir": str(self.dir), "voiceprint_encrypt": "0"}
        buf = ctypes.create_string_buffer(1 << 16)

        def engine() -> tuple[int, str]:
            cfg = _AsrConfig()
            lib.asr_config_init_defaults(ctypes.byref(cfg))
            cfg.enable_diarization = 1
            h = lib.asr_engine_create_ex(
                ctypes.byref(cfg), (f"root={REPO};user_dir={self.dir};voiceprint_encrypt=0;diarization_backend=native;"
                                    "voiceprint_store=voiceprints.oed;emit_partials=0").encode())
            self.assertTrue(h)
            lib.asr_engine_init_warnings(h, buf, len(buf))
            return h, buf.value.decode()

        def count(h: int) -> int:
            lib.asr_engine_voiceprint_profiles(h, buf, len(buf))
            return len(json.loads(buf.value))

        with VoiceprintDb(options=opts, root=REPO) as db:
            db.enroll_file("p1", WAV, "一")
        good = store.read_bytes()
        at = good.index(b"emb1:")
        size = int.from_bytes(good[at - 4:at], "little")
        mark = good[at:at + size]
        # the split and the whole CAM++ are one model
        with VoiceprintDb(options={**opts, "embed_backend": "host"}, root=REPO) as db:
            db.enroll_file("p1", WAV, "一")
        # a store from before the marks was made with the model shipped then, not with this one
        store.write_bytes(good[:at - 4] + (8).to_bytes(4, "little") + b"campplus" + good[at + size:])
        h, warn = engine()
        try:
            self.assertEqual(count(h), 0)
            self.assertIn("another speaker model", warn)
        finally:
            lib.asr_engine_destroy(h)
        # another model's
        other = good.replace(mark, b"emb1:" + b"7f81" * ((size - 5) // 4))
        store.write_bytes(other)
        h, warn = engine()
        try:
            self.assertIn("another speaker model", warn)
            self.assertEqual(count(h), 0)
            self.assertNotEqual(lib.asr_engine_voiceprint_reload(h), 0)
            with VoiceprintDb(options=opts, root=REPO) as db:
                with self.assertRaises(NativeError) as cm:
                    db.enroll_file("p2", WAV, "二")
                self.assertEqual(cm.exception.code_name, "ASR_ERR_ACCESS_DENIED")
                self.assertIn("another speaker model", str(cm.exception))
                self.assertEqual(store.read_bytes(), other)  # left as it is
                self.assertEqual([r["id"] for r in db.list()], ["p1"])  # still listed, so it can be deleted
                db.delete("p1")
                db.enroll_file("p2", WAV, "二")
            self.assertEqual(lib.asr_engine_voiceprint_reload(h), 0)
            self.assertEqual(count(h), 1)
        finally:
            lib.asr_engine_destroy(h)

    @unittest.skipUnless(HAVE_EMB, "speaker model / sherpa-onnx not available")
    def test_settings_import_is_all_or_nothing(self) -> None:
        # a pack whose voiceprints this engine refuses to write (its store is
        # not one it can open): the hotwords replaced before are put back
        from sherpa_embed_asr.native_engine import _AsrConfig

        lib = _engine_lib()
        for n, a in (("asr_engine_export_settings", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]),
                     ("asr_engine_import_settings", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]),
                     ("asr_engine_set_hotwords", [ctypes.c_void_p, ctypes.c_char_p]),
                     ("asr_engine_hotwords_json", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32])):
            getattr(lib, n).argtypes = a
            getattr(lib, n).restype = ctypes.c_int
        from sherpa_embed_asr.voiceprint_db import VoiceprintDb

        with VoiceprintDb(options={"user_dir": str(self.dir), "voiceprint_encrypt": self.enc}, root=REPO) as db:
            db.enroll_file("p1", WAV, "一")

        def engine(store: str):
            cfg = _AsrConfig()
            lib.asr_config_init_defaults(ctypes.byref(cfg))
            cfg.enable_diarization = 1
            return lib.asr_engine_create_ex(
                ctypes.byref(cfg),
                (f"root={REPO};user_dir={self.dir};voiceprint_encrypt={self.enc};"
                 f"diarization_backend=native;voiceprint_store={store};emit_partials=0").encode())

        pack = str(self.dir / "p.seaset").encode()
        a = engine("voiceprints.oed")
        try:
            self.assertEqual(lib.asr_engine_set_hotwords(a, "ナダレ:2.0".encode()), 1)
            self.assertEqual(lib.asr_engine_export_settings(a, pack, 0), 0)
        finally:
            lib.asr_engine_destroy(a)
        (self.dir / "locked.oed").write_bytes(b"SEASEC01" + b"\x01" * 200)
        b = engine("locked.oed")
        try:
            self.assertEqual(lib.asr_engine_set_hotwords(b, "ヤマ:1.5".encode()), 1)
            self.assertNotEqual(lib.asr_engine_import_settings(b, pack, 0), 0)
            buf = ctypes.create_string_buffer(1 << 16)
            lib.asr_engine_hotwords_json(b, buf, len(buf))
            self.assertEqual(json.loads(buf.value)["terms"], ["ヤマ"])
        finally:
            lib.asr_engine_destroy(b)


if __name__ == "__main__":
    unittest.main()
