"""live_center (docs/DIAR_SAME_GENDER.md): centred cosines may only split."""

from __future__ import annotations

import unittest

import numpy as np


from sherpa_embed_asr.diarization import DiarizationConfig, OnlineSpeakerClusterer


def _l2(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def _run(cfg: DiarizationConfig, embs: list[np.ndarray]) -> list[str]:
    c = OnlineSpeakerClusterer(cfg)
    out = []
    t = 0.0
    for e in embs:
        spk, _ = c._assign(e, t, t + 3.0, allow_sticky=False)  # noqa: SLF001
        c._record(e, t, t + 3.0, spk)  # noqa: SLF001
        out.append(spk)
        t += 5.0
    return out


class LiveCenterTests(unittest.TestCase):
    def _cfg(self, on: bool, guards: bool = False) -> DiarizationConfig:
        # the cases below are made for these thresholds; with guards: the product defaults
        extra = {} if guards else dict(min_new_speaker_sec=0.6, expected_speakers=0, similarity_threshold=0.45,
                                       warmup_similarity=0.5, live_raw_join=0.7)
        return DiarizationConfig(
            enabled=True, live_center=on,
            live_center_threshold=0.25, live_center_min_pieces=4, **extra,
        )

    def test_splits_two_voices_that_the_raw_cosine_merges(self) -> None:
        rng = np.random.default_rng(1)
        common = rng.standard_normal(64) * 1.0  # one language / room
        # raw cosine(a, b) ~0.53 (> 0.45: merged), centred ~0.04 (< 0.25)
        a, b = rng.standard_normal(64) * 0.8, rng.standard_normal(64) * 0.8
        other = [rng.standard_normal(64) * 1.5 for _ in range(2)]  # two other voices
        seq = [other[0], other[1], other[0], other[1]]  # warm-up: session mean
        seq += [a, b] * 4
        embs = [_l2(common + v + 0.05 * rng.standard_normal(64)) for v in seq]
        raw = _run(self._cfg(False), embs)[4:]
        cen = _run(self._cfg(True), embs)[4:]
        self.assertEqual(len(set(raw)), 1)  # same-gender pair merged on raw cosine
        self.assertEqual(len(set(cen[::2]) & set(cen[1::2])), 0)  # split once centred
        self.assertEqual(len(set(cen[::2])), 1)

    def test_never_merges_voices_the_raw_cosine_keeps_apart(self) -> None:
        rng = np.random.default_rng(2)
        majority = [rng.standard_normal(64) for _ in range(5)]
        sub = rng.standard_normal(64) * 1.2  # trait shared by two voices only
        x, y = sub + rng.standard_normal(64) * 1.4, sub + rng.standard_normal(64) * 1.4
        seq = majority * 2 + [x, y, x, y]
        embs = [_l2(v + 0.05 * rng.standard_normal(64)) for v in seq]
        raw = _run(self._cfg(False), embs)[-4:]
        cen = _run(self._cfg(True), embs)[-4:]
        self.assertNotEqual(raw[0], raw[1])  # raw keeps the two apart …
        self.assertNotEqual(cen[0], cen[1])  # … and so does live_center


class LiveCenterParityTests(unittest.TestCase):
    """C++ live labels == Python on the two cases above (asr_parity_tool)."""

    def setUp(self) -> None:
        from pathlib import Path

        from native_build import binary

        self.tool = binary("asr_parity_tool") or Path(__file__).resolve().parents[2] / "build" / "asr_parity_tool"
        if not self.tool.is_file():
            self.skipTest("native parity tool not built")

    def _native(self, on: bool, embs: list[np.ndarray]) -> list[str]:
        import subprocess

        blob = "|".join(f"{5.0 * i},{5.0 * i + 3.0}," + ";".join(f"{x:.9g}" for x in e) for i, e in enumerate(embs))
        out = subprocess.run(
            [str(self.tool)], input=f"live\t{int(on)}\t0.25\t{blob}\n", capture_output=True, text=True, encoding="utf-8", check=True,
            env=__import__("native_build").subprocess_env(),
        ).stdout
        return out.strip().split(" ")

    def test_native_equals_python(self) -> None:
        cases = []
        rng = np.random.default_rng(1)
        common = rng.standard_normal(64)
        a, b = rng.standard_normal(64) * 0.8, rng.standard_normal(64) * 0.8
        other = [rng.standard_normal(64) * 1.5 for _ in range(2)]
        seq = [other[0], other[1], other[0], other[1]] + [a, b] * 4
        cases.append([_l2(common + v + 0.05 * rng.standard_normal(64)) for v in seq])
        rng = np.random.default_rng(2)
        majority = [rng.standard_normal(64) for _ in range(5)]
        sub = rng.standard_normal(64) * 1.2
        x, y = sub + rng.standard_normal(64) * 1.4, sub + rng.standard_normal(64) * 1.4
        cases.append([_l2(v + 0.05 * rng.standard_normal(64)) for v in majority * 2 + [x, y, x, y]])
        for k, embs in enumerate(cases):
            for on in (False, True):
                cfg = LiveCenterTests()._cfg(on, guards=True)  # the tool runs the product defaults
                with self.subTest(case=k, live_center=on):
                    self.assertEqual(self._native(on, embs), _run(cfg, embs))


if __name__ == "__main__":
    unittest.main()
