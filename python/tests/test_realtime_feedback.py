"""Realtime feedback (docs/REALTIME_FEEDBACK.md): speaker merge / move /
rename without voiceprint, and hotwords added during the session."""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402
MEET = REPO / ".cache" / "eval" / "ja_meet" / "meet00.wav"
WAV1 = asr_model_dir(REPO) / "test_wavs/1.wav"


def _engine(diarization: bool, events: list):
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / ("configs/asr_diarization.json" if diarization else "configs/asr_default.json")).resolve(REPO)
    cfg.emit_partials = False
    eng = NativeStreamingAsr(cfg, on_event=events.append, seibunka=False, correction=False)
    eng.init()
    return eng


def _push(eng, pcm: np.ndarray) -> None:
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i: i + 1600])
    eng.flush()


@unittest.skipUnless(library() is not None and has_sherpa() and MEET.is_file(),
                     "native build, models and the JA meeting set (scripts/make_ja_meeting_jvnv.py) required")
class SpeakerFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        cls.pcm = read_wav(MEET)[0][: 16000 * 60]

    def setUp(self) -> None:
        self.events: list = []
        self.eng = _engine(True, self.events)
        _push(self.eng, self.pcm)

    def tearDown(self) -> None:
        self.eng.close()

    def _finals(self):
        return [e for e in self.events if e["type"] == "final" and e.get("text")]

    def test_speakers_list(self) -> None:
        sp = self.eng.speakers()
        self.assertGreaterEqual(len(sp), 2)
        self.assertEqual(sp, sorted(sp, key=lambda r: -r["seconds"]))
        self.assertTrue(all(r["seconds"] > 0 and r["pieces"] > 0 for r in sp))

    def test_rename_follows_speaker(self) -> None:
        sp = self.eng.speakers()[0]["id"]
        self.eng.rename_speaker(sp, "田中")
        user = [e for e in self.events if e["type"] == "speaker_relabel" and e.get("kind") == "user"]
        self.assertTrue(user)
        self.assertEqual(user[-1]["names"].get(sp), "田中")
        self.assertEqual({r["id"]: r["name"] for r in self.eng.speakers()}[sp], "田中")
        self.eng.rename_speaker(sp, "")
        self.assertEqual({r["id"]: r["name"] for r in self.eng.speakers()}[sp], "")

    def test_merge(self) -> None:
        sp = [r["id"] for r in self.eng.speakers()]
        a, b = sp[1], sp[0]
        self.eng.rename_speaker(a, "佐藤")
        rows = self.eng.merge_speakers(a, b)
        self.assertTrue(rows)
        self.assertTrue(all(r["to"] != a for r in rows))
        now = {r["id"]: r for r in self.eng.speakers()}
        self.assertNotIn(a, now)
        self.assertEqual(now[b]["name"], "佐藤")  # the name moves to the target when it has none
        # the merged-away id never comes back, also through the end-of-meeting relabel
        final = self.eng.relabel_speakers(0)
        self.assertTrue(all(r["to"] != a for r in final))
        with self.assertRaises(RuntimeError):
            self.eng.merge_speakers(b, b)

    def test_move_survives_relabel(self) -> None:
        f = self._finals()[2]
        t0, t1 = f["speech_t0"], f["speech_t1"]
        new = self.eng.move_segment(t0, t1, None)
        self.assertTrue(new.startswith("spk_"))
        final = self.eng.relabel_speakers(0)
        hit = [r for r in final if min(t1, r["t1"]) - max(t0, r["t0"]) > 0]
        self.assertTrue(hit)
        self.assertTrue(all(r["to"] == new for r in hit), hit)


@unittest.skipUnless(library() is not None and has_sherpa() and WAV1.is_file(), "native build with models required")
class HotwordTests(unittest.TestCase):
    def test_live_hotword_changes_the_next_finals(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav

        pcm = read_wav(WAV1)[0]
        events: list = []
        eng = _engine(False, events)
        try:
            _push(eng, pcm)
            before = "".join(e["text"] for e in events if e["type"] == "final")
            self.assertIn("落雪", before)
            n = eng.set_hotwords("落石:12\nＸＹＺ㍿")
            self.assertEqual(n, 1)
            st = eng.hotwords()
            self.assertEqual(st["terms"], ["落石"])
            self.assertEqual(len(st["rejected"]), 1)
            deadline = time.time() + 60
            while eng.hotwords().get("pending") and time.time() < deadline:
                time.sleep(0.1)
            self.assertTrue(eng.hotwords()["active"])
            events.clear()
            _push(eng, pcm)
            after = "".join(e["text"] for e in events if e["type"] == "final")
            self.assertIn("落石", after)
            eng.set_hotwords("")
            self.assertFalse(eng.hotwords()["active"])
            # the user edits a final: the transcript takes it and the new word is learned
            f = [e for e in events if e["type"] == "final" and "雪崩" in e["text"]][0]
            edited = f["text"].replace("雪崩", "ナダレ")
            added = eng.edit_final(f["speech_t0"], f["speech_t1"], edited)
            self.assertEqual(added, ["ナダレ"])
            self.assertIn("ナダレ", eng.hotwords()["terms"])
            self.assertIn("ナダレ", eng.export("txt"))
            self.assertEqual(eng.edit_final(f["speech_t0"], f["speech_t1"], edited + "ね"), [])  # kana only
            events.clear()
            _push(eng, pcm)
            self.assertIn("落雪", "".join(e["text"] for e in events if e["type"] == "final"))
        finally:
            eng.close()


if __name__ == "__main__":
    unittest.main()
