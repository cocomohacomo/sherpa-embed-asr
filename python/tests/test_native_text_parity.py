"""C++ text stages == Python (numerals, punctuation incl. cut ends, hotwords).

Runs ``build/asr_parity_tool`` (Unix dev build) on many inputs and compares
line by line with the Python implementation.
"""

from __future__ import annotations

import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from native_build import binary, subprocess_env

REPO = Path(__file__).resolve().parents[2]
TOOL = binary("asr_parity_tool") or REPO / "build" / "asr_parity_tool"
MODELS = [REPO / "configs" / "punct_ja_conv.bin", REPO / "configs" / "punct_ja_cv.tsv"]
SENTENCES = [
    "ありがとうございます", "ありが", "とうござ", "お伺いし", "それでは会議を始めます今日はよろしくお願いします",
    "えーとですねその件については確認してから折り返しご連絡します", "倒されてしまったようです", "終了しました",
    "明日の天気はどうですか", "今日は晴れのち曇りで夕方から雨が降るでしょう", "はい", "そうですねえっと",
    "予算は不正確でしかも非現実的に思える", "ヤンバルクイナとの出会いは十八歳の時だった",
]


def _run(lines: list[str]) -> list[str]:
    out = subprocess.run(
        [str(TOOL)], input="\n".join(lines) + "\n", capture_output=True, text=True, encoding="utf-8", check=True, env=subprocess_env()
    )
    return [x.replace("\\n", "\n") for x in out.stdout.split("\n")[: len(lines)]]


@unittest.skipUnless(TOOL.is_file(), "native parity tool not built")
class NativeTextParityTests(unittest.TestCase):
    def test_numerals(self) -> None:
        from sherpa_embed_asr.textpost import NUMERAL_IDIOMS, convert_numerals

        rng = random.Random(0)
        alphabet = "〇一二三四五六七八九十百千万億兆点年人回のは一方分第"
        cases = list(NUMERAL_IDIOMS) + SENTENCES + [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 10))) for _ in range(3000)
        ]
        native = _run([f"numerals\t{c}" for c in cases])
        bad = [(c, convert_numerals(c), n) for c, n in zip(cases, native) if convert_numerals(c) != n]
        self.assertEqual(bad[:5], [])

    def test_punctuation_with_times_and_cut_ends(self) -> None:
        from sherpa_embed_asr.punct_model import load_punct_model

        rng = random.Random(1)
        for model in [m for m in MODELS if m.is_file()]:
            py = load_punct_model(model)
            lines, expect = [], []
            for text in SENTENCES:
                n = len(text)
                timings = [None, [0.12 * i for i in range(n)]]
                for _ in range(3):  # random pauses
                    t, acc = [], 0.0
                    for _i in range(n):
                        t.append(round(acc, 3))
                        acc += 0.1 + (rng.random() * 1.2 if rng.random() < 0.2 else 0.0)
                    timings.append(t)
                for times in timings:
                    for cut in (False, True):
                        lines.append(
                            f"punct\t{model}\t{int(cut)}\t{text}\t"
                            + ("-" if times is None else ",".join(repr(x) for x in times))
                        )
                        expect.append(py.punctuate(text, times, cut=cut))
            got = _run(lines)
            bad = [(line, e, g) for line, e, g in zip(lines, expect, got) if e != g]
            with self.subTest(model=model.name):
                self.assertEqual(bad[:5], [])

    def test_hotwords_with_length_scaled_scores(self) -> None:
        from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr
        from sherpa_embed_asr.textpost import TermDictionary

        with tempfile.TemporaryDirectory() as tmp:
            terms = "用語,読み,別名,重み\n蛇,へび\n大洋,たいよう\n占星学,せんせいがく\n新決議案,,,6\nクバネティス\nkubernetes\n😀絵\n"
            dpath = Path(tmp) / "terms.csv"
            dpath.write_text(terms, encoding="utf-8")
            tokens = Path(tmp) / "tokens.txt"
            chars = sorted(set("蛇大洋占星学新決議案クバネティスKUBERNETES絵"))
            tokens.write_text("".join(f"{c} {i}\n" for i, c in enumerate(chars)), encoding="utf-8")
            for base in (4.0, 1.5, 2.25):
                eng = SimulateStreamingAsr(AsrHarnessConfig(tokens=str(tokens), hotwords_score=base))
                eng._dictionary = TermDictionary.load(dpath)  # noqa: SLF001
                with self.subTest(base=base):
                    self.assertEqual(_run([f"hotwords\t{dpath}\t{tokens}\t{base}"])[0], eng._build_hotwords())  # noqa: SLF001


def _same_gender_history(seed: int = 3):  # noqa: ANN202
    """Pieces of 4 voices sharing one common direction (one language / room):
    voices are ~0.6 apart in raw cosine (each voice still its own streaming
    micro-cluster at 0.7), so raw AHC at 0.2 merges them all, while the
    session-centred cosines are near 0 and keep them apart."""
    import numpy as np

    rng = np.random.default_rng(seed)
    common = rng.standard_normal(32) * 1.0
    voices = {f"v{k}": rng.standard_normal(32) for k in range(4)}
    rows = []
    t = 0.0
    for i in range(24):
        v = f"v{i % 4}"
        e = (common + voices[v] + 0.3 * rng.standard_normal(32)).astype(np.float32)
        # live id "live": relabel names new clusters spk_0.. (no clash)
        rows.append((round(t, 3), round(t + 5.0, 3), "live", e, v))  # 30 s per voice
        t += 5.5
    return rows


class SessionCentredRelabelTests(unittest.TestCase):
    """relabel_center: the session mean removal separates the voices."""

    def _python(self, rows, center: bool) -> list[str]:  # noqa: ANN001
        from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer

        thr = 0.2
        c = OnlineSpeakerClusterer(
            DiarizationConfig(
                enabled=True, relabel_center=center, relabel_center_threshold=thr,
                relabel_threshold=thr, relabel_min_cluster_sec=0.0,
            )
        )
        for t0, t1, spk, e, _v in rows:
            c._record(e, t0, t1, spk)  # noqa: SLF001
        return [x[3] for x in c.relabel()]

    def test_centring_splits_voices_that_raw_cosine_merges(self) -> None:
        rows = _same_gender_history()
        raw = self._python(rows, center=False)
        cen = self._python(rows, center=True)
        truth = [v for *_, v in rows]
        self.assertEqual(len(set(raw)), 1)  # one big cluster without centring
        self.assertEqual(len(set(cen)), 4)
        self.assertEqual(len({(a, b) for a, b in zip(cen, truth)}), 4)  # one id per voice

    @unittest.skipUnless(TOOL.is_file(), "native parity tool not built")
    def test_native_relabel_equals_python_randomized(self) -> None:
        """The C++ merge keeps a best partner per row instead of rescanning all
        pairs: same labels as the python full scan over sizes, thresholds,
        centring and exact ties (repeated embeddings)."""
        import numpy as np

        from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer

        for seed, n, k, thr, center, noise in [
            (1, 12, 2, 0.3, False, 0.5), (2, 60, 3, 0.2, True, 0.8), (3, 150, 4, 0.4, False, 0.9),
            (4, 150, 5, 0.2, True, 1.0), (5, 300, 4, 0.5, True, 0.7), (6, 90, 3, 0.3, False, 0.0),
        ]:
            rng = np.random.default_rng(seed)
            voices = rng.standard_normal((k, 32))
            rows = []
            for i in range(n):
                v = i % k
                e = voices[v] + noise * rng.standard_normal(32)
                if i % 7 == 3 and rows:
                    e = rows[-1][3].astype(np.float64)  # an exact repeat: tied similarities
                rows.append((round(i * 4.0, 3), round(i * 4.0 + 3.5, 3), "live", e.astype(np.float32)))
            c = OnlineSpeakerClusterer(
                DiarizationConfig(enabled=True, relabel_center=center, relabel_center_threshold=thr, relabel_threshold=thr)
            )
            for t0, t1, spk, e in rows:
                c._record(e, t0, t1, spk)  # noqa: SLF001
            py = " ".join(x[3] for x in c.relabel())
            blob = "|".join(f"{t0},{t1},{spk}," + ";".join(f"{x:.9g}" for x in e) for t0, t1, spk, e in rows)
            with self.subTest(seed=seed, n=n):
                self.assertEqual(_run([f"relabel\t{int(center)}\t{thr}\t{blob}"])[0], py)

    @unittest.skipUnless(TOOL.is_file(), "native parity tool not built")
    def test_native_relabel_micro_cap(self) -> None:
        """One micro cluster a piece (random voices): past the cap (3072) the
        C++ relabel bounds its matrix instead of growing it with the history;
        every piece still gets a label, in bounded time."""
        import time

        import numpy as np

        rng = np.random.default_rng(9)
        n = 3300
        blob = "|".join(
            f"{i * 2.5:.2f},{i * 2.5 + 2.2:.2f},live," + ";".join(f"{x:.5f}" for x in rng.standard_normal(32))
            for i in range(n)
        )
        for consensus in (0, 1):  # consensus: more atoms than the cap -> the single run
            t = time.time()
            out = _run([f"relabel\t1\t0.5\t{blob}\t{consensus}\t0"])[0].split()
            with self.subTest(consensus=consensus):
                self.assertEqual(len(out), n)
                self.assertLess(time.time() - t, 60.0)

    @unittest.skipUnless(TOOL.is_file(), "native parity tool not built")
    def test_native_relabel_bound_counters_and_fallback(self) -> None:
        """Micro cap boundary (3072): one micro a piece (random voices), so
        the 3073rd piece is the first joined below the threshold. Consensus
        with more atoms than the cap keeps the base run: the same labels as
        consensus off, counted as skipped."""
        import numpy as np

        rng = np.random.default_rng(21)
        emb = rng.standard_normal((3300, 32))

        def run(n: int, consensus: int) -> tuple[list[str], list[int]]:
            blob = "|".join(
                f"{i * 2.5:.2f},{i * 2.5 + 2.2:.2f},live," + ";".join(f"{x:.5f}" for x in emb[i]) for i in range(n)
            )
            labels, counters = _run([f"relabel\t1\t0.5\t{blob}\t{consensus}\t0\tstats"])[0].split(" | ")
            return labels.split(), [int(x) for x in counters.split()]

        self.assertEqual(run(200, 1)[1], [0, 0, 0])  # under every bound
        self.assertEqual(run(3072, 0)[1], [0, 0, 0])  # at most 3072 micros: never forced
        # past the cap: forced at most once per piece over it (a piece close
        # enough to a micro joins it normally, uncounted)
        f3080 = run(3080, 0)[1]
        self.assertTrue(0 < f3080[0] <= 8 and f3080[1:] == [0, 0], f3080)
        c3300 = run(3300, 0)[1]
        self.assertTrue(f3080[0] < c3300[0] <= 228 and c3300[1:] == [0, 0], c3300)
        # consensus with more atoms than the cap: pairs at cosine 0.72 join at
        # the micro thresholds 0.65 / 0.70 and split at 0.75, so the runs
        # disagree on every pair -> the base run is kept, as with consensus off
        base = rng.standard_normal((1750, 32))
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        pairs = []
        for b in base:
            r = rng.standard_normal(32)
            r -= r.dot(b) * b
            r /= np.linalg.norm(r)
            pairs += [b, 0.72 * b + np.sqrt(1 - 0.72**2) * r]
        blob = "|".join(
            f"{i * 2.5:.2f},{i * 2.5 + 2.2:.2f},live," + ";".join(f"{x:.6f}" for x in e) for i, e in enumerate(pairs)
        )
        out = {}
        for consensus in (0, 1):
            labels, counters = _run([f"relabel\t0\t0.9\t{blob}\t{consensus}\t0\tstats"])[0].split(" | ")
            out[consensus] = (labels.split(), [int(x) for x in counters.split()])
        self.assertEqual(out[1][1][2], 1, out[1][1])  # consensus skipped once
        self.assertEqual(out[0][1][2], 0)
        self.assertEqual(out[1][1][0], out[0][1][0])  # Record is the same with consensus
        self.assertEqual(out[1][0], out[0][0])  # the reused base run is the single run
        # Reset clears every counter with the clusterer
        reset = _run([f"relabel\t0\t0.9\t{blob}\t1\t0\tstats_reset"])[0].split(" | ")[1]
        self.assertEqual([int(x) for x in reset.split()], [0, 0, 0])

    @unittest.skipUnless(TOOL.is_file(), "native parity tool not built")
    def test_native_relabel_equals_python(self) -> None:
        rows = _same_gender_history()
        for center in (False, True):
            # min_cluster 0 in python; the tool keeps the default (15 s), so
            # compare with the same rule: default in both.
            from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer

            c = OnlineSpeakerClusterer(
                DiarizationConfig(enabled=True, relabel_center=center, relabel_center_threshold=0.2, relabel_threshold=0.2)
            )
            for t0, t1, spk, e, _v in rows:
                c._record(e, t0, t1, spk)  # noqa: SLF001
            py = " ".join(x[3] for x in c.relabel())
            blob = "|".join(f"{t0},{t1},{spk}," + ";".join(f"{x:.9g}" for x in e) for t0, t1, spk, e, _v in rows)
            with self.subTest(center=center):
                self.assertEqual(len(set(py.split())), 4 if center else 1)
                self.assertEqual(_run([f"relabel\t{int(center)}\t0.2\t{blob}"])[0], py)


if __name__ == "__main__":
    unittest.main()
