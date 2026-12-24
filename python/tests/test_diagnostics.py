"""Diagnostic eval commands (eval consistency / boundaries / errors / speakers)."""

from __future__ import annotations

import importlib.util
import io
import itertools
import json
import shutil
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from sherpa_embed_asr import eval as eval_cli
from sherpa_embed_asr.diagnostics import boundaries, cluster, consistency, errors, speakers
from sherpa_embed_asr.install_root import asr_model_dir

REPO = Path(__file__).resolve().parents[2]
MODELS = (
    (asr_model_dir(REPO) / "tokens.txt").is_file()
    and (REPO / "models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx").is_file()
    and importlib.util.find_spec("sherpa_onnx") is not None
)
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class ClusterTests(unittest.TestCase):
    def test_assignment_is_optimal(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            r, c = (int(x) for x in rng.integers(1, 6, 2))
            m = rng.integers(0, 9, (r, c)).astype(float)
            got = sum(m[i, j] for i, j in cluster.assignment(m))
            k = min(r, c)
            best = min(
                sum(m[i, j] for i, j in zip(rows, cols))
                for rows in itertools.permutations(range(r), k)
                for cols in [tuple(range(c))[:k]] + list(itertools.permutations(range(c), k))
            )
            self.assertAlmostEqual(got, best)
            self.assertEqual(len(cluster.assignment(m)), k)

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_ahc_matches_scipy(self) -> None:
        from scipy.cluster.hierarchy import fcluster, linkage

        rng = np.random.default_rng(1)
        for _ in range(40):
            x = cluster.l2(rng.normal(size=(int(rng.integers(3, 16)), 6)))
            thr = float(rng.uniform(-0.3, 0.8))
            ref = fcluster(linkage(x, method="average", metric="cosine"), t=1 - thr, criterion="distance")
            got = cluster.ahc_average(x, thr)
            self.assertEqual(len(set(zip(got, ref))), len(set(ref)))
            self.assertEqual(len(set(got)), len(set(ref)))

    def test_separable_speakers(self) -> None:
        rng = np.random.default_rng(2)
        centres = cluster.l2(rng.normal(size=(4, 32)))
        labels = [s for s in ("F1", "F2", "M1", "M2") for _ in range(8)]
        emb = np.stack([centres[i // 8] + 0.05 * rng.normal(size=32) for i in range(32)])
        self.assertEqual(cluster.mapped_accuracy(cluster.ahc_average(emb, 0.5), labels), 1.0)
        self.assertGreater(cluster.dprime(emb, labels), 5)
        self.assertGreater(cluster.dprime(emb, labels, same_group_only=True), 5)
        sets = speakers.meetings(labels, 5, 3)
        self.assertEqual([len(s) for s in sets], [12] * 5)
        row = speakers.score(emb, labels, sets)
        self.assertEqual(row["raw"]["ahc_acc"], 1.0)
        self.assertEqual(set(row), {"raw", "centred"})


class BoundaryTests(unittest.TestCase):
    def test_doubled(self) -> None:
        self.assertTrue(boundaries.doubled("八回六対零", "六対三点"))
        self.assertFalse(boundaries.doubled("今日は晴れ", "そうですね"))
        self.assertFalse(boundaries.doubled("今日は晴れ", "れいの件"))  # one shared char is not a run

    def test_classify(self) -> None:
        stats, ex = defaultdict(Counter), defaultdict(list)
        seq = [("change", "八回六対零"), ("vad", "六対三点"), ("commit", ""), ("vad", "はい")]
        boundaries.classify(seq, stats, ex)
        self.assertEqual(dict(stats["change"]), {"boundaries": 1, "doubled": 1})
        self.assertEqual(dict(stats["vad"]), {"boundaries": 1, "empty_side": 1})
        self.assertEqual(dict(stats["commit"]), {"boundaries": 1, "empty_side": 1})


class ErrorKindTests(unittest.TestCase):
    def test_regions_and_kinds(self) -> None:
        ops = errors.align("今日は晴れ", "今日わ晴れです")
        self.assertEqual(errors.regions(ops), [("は", "わ", 1), ("", "です", 2)])
        same = lambda s: {"橋": "はし", "箸": "はし", "端": "はた"}.get(s, s)  # noqa: E731
        self.assertEqual(errors.kind_of("橋", "箸", same), "same_reading")
        self.assertEqual(errors.kind_of("橋", "端", same), "near_reading")
        self.assertEqual(errors.kind_of("", "あ", same), "insertion_only")
        self.assertEqual(errors.kind_of("あ", "", same), "deletion_only")

    def test_classify_dump(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "s0.json").write_text(
                json.dumps({"spans": [[0, 1, "今日は晴れ"]], "finals": [{"text": "今日わ晴れ"}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            out = errors.classify_dump(Path(tmp), lambda s: s)
        self.assertEqual((out["sessions"], out["ref_chars"], out["error_ops"]), (1, 5, 1))
        self.assertEqual(out["kinds"]["near_reading"]["ops"], 1)


class ConsistencyTests(unittest.TestCase):
    TURNS = [{"start": 0.0, "end": 2.0, "spk": "A"}, {"start": 2.2, "end": 4.0, "spk": "B"}]

    @staticmethod
    def _final(spk, times, t0, t1):  # noqa: ANN001, ANN205
        return {"spk_id": spk, "chars": [{"c": "x", "t": t} for t in times], "speech_t0": t0, "speech_t1": t1}

    def test_mixed_and_wrong_labels(self) -> None:
        finals = [
            self._final("spk_0", [0.5, 1.0, 1.5], 0.4, 1.9),
            self._final("spk_0", [2.5, 3.0], 2.4, 3.5),  # B's text under A's label
            self._final("spk_1", [1.8, 2.6, 3.2, 3.8], 1.7, 3.9),  # mixed: 1 of 4 chars is A
        ]
        c = consistency.score_file(self.TURNS, finals, [])
        self.assertEqual((c["finals"], c["chars"], c["mixed_finals"], c["mixed_minority_chars"]), (3, 9, 1, 1))
        # spk_0 → A (3 of 5 chars), spk_1 → B: wrong = B chars under spk_0 (2) + A char under spk_1 (1)
        self.assertEqual(c["label_wrong_chars_live"], 3)
        relabel = [{"t0": 2.4, "t1": 3.5, "from": "spk_0", "to": "spk_1"}]
        c2 = consistency.score_file(self.TURNS, finals, relabel)
        self.assertEqual(c2["label_wrong_chars_relabeled"], 1)

    def test_reference_speaker(self) -> None:
        self.assertEqual(consistency.reference_speaker(self.TURNS, 2.1), "A")  # nearest within 0.5 s
        self.assertIsNone(consistency.reference_speaker(self.TURNS, 9.0))


class CliTests(unittest.TestCase):
    def test_commands_are_registered(self) -> None:
        for name in ("consistency", "boundaries", "errors", "speakers"):
            self.assertTrue(callable(eval_cli.resolve(name)))

    def test_missing_data_is_a_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(eval_cli.main(["consistency", "--root", tmp, "--dir", tmp]), 2)
            with self.assertRaises(SystemExit):
                eval_cli.main(["boundaries", "--root", tmp])
            with self.assertRaises(SystemExit):
                eval_cli.main(["errors", "--dump", tmp])
            with self.assertRaises(SystemExit):
                eval_cli.main(["speakers", "--root", tmp])


@unittest.skipUnless(MODELS, "ASR / embedding models not fetched")
class EndToEndTests(unittest.TestCase):
    def test_piece_hook_sees_every_job(self) -> None:
        from sherpa_embed_asr.audio_io import read_wav_mono
        from sherpa_embed_asr.eval_common import load_harness_config
        from sherpa_embed_asr.diagnostics._run import stream

        cfg = load_harness_config(REPO / "configs/asr_diarization.json", REPO, emit_partials=False, parallel_workers=1)
        jobs, finals = [], []
        stream(
            cfg,
            read_wav_mono(REPO / "testdata/fixtures/multi_spk_synth_16k.wav"),
            on_event=lambda e: finals.append(e) if e["type"] == "final" else None,
            on_job=jobs.append,
        )
        self.assertTrue(jobs)
        texts = [p.text for j in jobs for p in j.pieces if (p.text or "").strip()]
        self.assertEqual(len(texts), len(finals))
        self.assertTrue(all(isinstance(j.cut_end, bool) and p.speaker for j in jobs for p in j.pieces))

    def test_consistency_on_the_fixture_meeting(self) -> None:
        ref = json.loads((REPO / "testdata/fixtures/ja_meeting_synth_16k.reference.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(REPO / "testdata/fixtures/ja_meeting_synth_16k.wav", Path(tmp) / "meet00.wav")
            turns = [{"start": t["start"], "end": t["end"], "spk": t["speaker"]} for t in ref["turns"]]
            (Path(tmp) / "meet00.json").write_text(json.dumps(turns), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = eval_cli.main(["consistency", "--root", str(REPO), "--dir", tmp, "--json-out", f"{tmp}/o.json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            saved = json.loads((Path(tmp) / "o.json").read_text(encoding="utf-8"))
        self.assertGreater(out["chars"], 0)
        self.assertEqual(saved["total"], out)
        self.assertLessEqual(out["speakers_without_text"], out["speakers"])
        for key in ("mixed_char_rate", "label_wrong_char_rate_live", "label_wrong_char_rate_relabeled"):
            self.assertTrue(0.0 <= out[key] <= 1.0)


if __name__ == "__main__":
    unittest.main()
