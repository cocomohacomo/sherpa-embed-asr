"""Rules around the session mean (live_center / relabel_center): a third voice
in a short meeting stays a speaker, one person alone is not split
(docs/DIAR_OVERCOUNT.md)."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import numpy as np

from native_build import binary, has_sherpa, subprocess_env
from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
BIN = binary("asr_events_jsonl")
WAV = REPO / "testdata/fixtures/ja_meeting_synth_16k.wav"
ASR = asr_model_dir(REPO) / "tokens.txt"
EMB = REPO / "models/campplus_ja_k2.onnx"
COMMON = 0.4  # cosine of two voices: nearer than similarity_threshold, not as near as warmup_similarity
OFF = dict(warmup_similarity=0.0, live_raw_join=0.0, relabel_raw_merge=0.0, relabel_new_similarity=0.0)


def _voice(common: float, own: int, mood: int = 0, amount: float = 0.0) -> np.ndarray:
    """Unit vector: a part every voice shares, one of its own, one of the moment."""
    v = np.zeros(32)
    v[0], v[1 + own] = np.sqrt(common), np.sqrt(1.0 - common)
    if mood:
        v = v * np.sqrt(1.0 - amount)
        v[10 + mood] = np.sqrt(amount)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _run(pieces: list[tuple[np.ndarray, float]], **over: float) -> tuple[list[str], list[str]]:
    """Live labels and the labels after the final relabel."""
    c = OnlineSpeakerClusterer(DiarizationConfig(enabled=True, **over))
    t, live = 0.0, []
    for emb, sec in pieces:
        spk = c.assign_embedding(emb, t, t + sec)
        c._record(emb, t, t + sec, spk)
        live.append(spk)
        t += sec + 0.5
    return live, [new for _a, _b, _old, new in c.relabel()]


class SameVoiceRules(unittest.TestCase):
    def test_three_voices_in_a_short_meeting(self) -> None:
        a, b, c = (_voice(COMMON, k) for k in range(3))
        turns = [(a, 4.0), (b, 5.0), (a, 4.0), (c, 5.0), (b, 5.0), (a, 3.0)]
        want = ["spk_0", "spk_1", "spk_0", "spk_2", "spk_1", "spk_0"]
        self.assertEqual(_run(turns), (want, want))
        self.assertLess(len(set(_run(turns, **OFF)[0])), 3)  # what the rules are for
        # the end-of-meeting pass alone gives merged voices back as well
        merged, final = _run(turns, warmup_similarity=0.0)
        self.assertLess(len(set(merged)), 3)
        self.assertEqual(len(set(final)), 3)
        self.assertEqual([final.index(x) for x in final], [0, 1, 0, 3, 1, 0])

    def test_one_person_in_many_moods(self) -> None:
        turns = [(_voice(COMMON, 0, 1 + k % 5, 0.28), 4.0) for k in range(15)]  # 0.72 between moods
        self.assertEqual(set(sum(_run(turns), [])), {"spk_0"})
        self.assertGreater(len(set(_run(turns, **OFF)[0])), 1)

    def test_a_new_speaker_of_the_relabel_needs_speech_and_another_voice(self) -> None:
        a, b = _voice(COMMON, 0), _voice(COMMON, 1)
        near = a * 0.7 + b * 0.55  # between the two
        near = (near / np.linalg.norm(near)).astype(np.float32)
        for voice, sec, n in ((b, 5.0, 2), (b, 2.5, 1), (near, 5.0, 1)):
            with self.subTest(sec=sec, n=n):
                _live, final = _run([(a, 4.0), (a, 4.0), (voice, sec), (a, 4.0)], warmup_similarity=0.0)
                self.assertEqual(len(set(final)), n)

    def test_a_small_cluster_that_sounds_like_a_large_one_is_absorbed(self) -> None:
        a, b, c = (_voice(COMMON, k) for k in range(3))
        mood = _voice(COMMON, 0, 3, 0.5)  # a in another mood
        self.assertGreater(float(mood @ a), 0.6)
        self.assertLess(float(mood @ a), 0.8)
        turns = [(a, 5.0), (b, 5.0), (c, 5.0)] * 4 + [(mood, 3.5), (a, 5.0), (b, 5.0), (mood, 3.5)]
        # thresholds at which clustering itself keeps the mood apart
        apart = dict(live_raw_join=0.0, warmup_similarity=0.0, relabel_center_threshold=0.95, relabel_min_cluster_sec=3.0,
                     relabel_raw_merge=0.8)
        without = _run(turns, relabel_alike_share=0.0, **apart)[1]
        final = _run(turns, **apart)[1]
        self.assertEqual(len(set(without)), 4)
        self.assertEqual(final[:3] * 4 + [final[0], final[0], final[1], final[0]], final)
        self.assertEqual(len(set(final)), 3)


@unittest.skipUnless(BIN is not None and has_sherpa() and ASR.is_file() and EMB.is_file(),
                     "native build with sherpa-onnx, the JA models and the speaker model required")
class ThreeSpeakerMeeting(unittest.TestCase):
    def test_engine_finds_the_three(self) -> None:
        out = subprocess.run([str(BIN), str(WAV), "--diarization", "--options", "emit_partials=0;seibunka=0"], cwd=REPO,
                             env=subprocess_env(), capture_output=True, text=True, encoding="utf-8", timeout=300,
                             check=True).stdout
        evs = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
        last = [e for e in evs if e["type"] == "relabel" and e["text"] == "final"]
        ref = json.loads(WAV.with_suffix(".reference.json").read_text(encoding="utf-8"))["turns"]
        pairs = set()
        for e in last:
            mid = (e["speech_t0"] + e["speech_t1"]) / 2
            pairs.add((e["spk_id"], next(t["speaker"] for t in ref if t["start"] <= mid <= t["end"])))
        self.assertEqual(len(pairs), 3, pairs)  # one label per person, every piece right
        self.assertEqual(len({s for s, _ in pairs}), 3)
        self.assertEqual(len({e["spk_id"] for e in evs if e["type"] == "final"}), 3)  # already live


if __name__ == "__main__":
    unittest.main()
