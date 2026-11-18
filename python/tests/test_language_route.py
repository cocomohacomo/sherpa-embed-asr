"""Language profiles (docs/MULTILINGUAL.md): another language's Zipformer
decodes the finals the main (Japanese) model is unsure of; the surest wins,
with the post-processing set of its language and ``language`` on the event."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from native_build import has_sherpa, library
from test_refactor_r1 import ASR

REPO = Path(__file__).resolve().parents[2]
EN = REPO / "models" / "sherpa-onnx-zipformer-en-2023-06-26"
HAVE = library() is not None and has_sherpa() and ASR.is_file() and (EN / "tokens.txt").is_file()


def _events(options: str, wavs: list[Path], partials: bool = False) -> list[dict]:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
    cfg.emit_partials = partials
    out: list[dict] = []
    eng = NativeStreamingAsr(cfg, on_event=lambda e: out.append(e) if e["type"] in ("final", "partial") else None,
                             native_options=options + ";partial_clock=stream;parallel_workers=1",
                             seibunka=False, correction=False)
    eng.init()
    try:
        sil = np.zeros(8000, np.float32)
        for w in wavs:
            pcm, _ = read_wav(w)
            for i in range(0, pcm.size, 1600):
                eng.push_pcm(pcm[i: i + 1600].astype(np.float32))
            eng.push_pcm(sil)
        eng.flush()
    finally:
        eng.close()
    return out


def _finals(options: str, wavs: list[Path]) -> list[dict]:
    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO)
    cfg.emit_partials = False
    out: list[dict] = []
    eng = NativeStreamingAsr(cfg, on_event=lambda e: out.append(e) if e["type"] == "final" else None,
                             native_options=options, seibunka=False, correction=False)
    eng.init()
    try:
        sil = np.zeros(8000, np.float32)
        for w in wavs:
            pcm, _ = read_wav(w)
            eng.push_pcm(np.concatenate([sil, pcm.astype(np.float32), sil]))
            eng.flush()
    finally:
        eng.close()
    return out


@unittest.skipUnless(HAVE, "needs the library, the Japanese and the English Zipformer (models/sherpa-onnx-zipformer-en-2023-06-26)")
class LanguageRouteTest(unittest.TestCase):
    def test_english_goes_to_the_english_model_japanese_stays(self) -> None:
        opts = f"asr_languages=en:{EN}"
        en = _finals(opts, [EN / "test_wavs" / "0.wav"])
        self.assertTrue(en)
        self.assertTrue(all(e.get("language") == "en" for e in en), en)
        text = " ".join(e["text"] for e in en)
        self.assertTrue(text.startswith("After early nightfall the yellow lamps"), text)
        self.assertTrue(text.endswith("."), text)
        ja_wav = ASR.parent / "test_wavs" / "3.wav"
        routed = _finals(opts, [ja_wav])
        plain = _finals("", [ja_wav])
        self.assertEqual([e["text"] for e in routed], [e["text"] for e in plain])
        self.assertTrue(all("language" not in e for e in routed))

    def test_partials_follow_the_last_final_language(self) -> None:
        # English, then English again: once a final went to English, the next
        # utterance's partials are English too (not garbled Japanese)
        ev = _events(f"asr_languages=en:{EN}", [EN / "test_wavs" / "0.wav", EN / "test_wavs" / "1.wav"], partials=True)
        first_final = next(i for i, e in enumerate(ev) if e["type"] == "final")
        later = [e for e in ev[first_final + 1:] if e["type"] == "partial"]
        self.assertTrue(later)
        self.assertTrue(all(e.get("language") == "en" for e in later), [e["text"] for e in later][:3])

    def test_missing_model_fails_init(self) -> None:
        with self.assertRaises(Exception):
            _finals("asr_languages=en:models/no-such-model", [])


if __name__ == "__main__":
    unittest.main()
