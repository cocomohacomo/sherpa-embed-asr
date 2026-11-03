"""Speaker separability of embedding models (``eval speakers``).

On a labelled clip set (``manifest.json`` list of ``{wav, spk}``, e.g. JVNV
from ``scripts/fetch_jvnv_manifest.py``: F1 F2 M1 M2), for every model x
clip length (whole clip / centre crop) x normalization (raw / session mean
removed, as ``relabel_center`` / ``live_center`` do):

* ``dprime``: same speaker vs other speakers; ``dprime_same_group``: vs
  other speakers of the same group (first letter of the label = gender);
* ``ahc_acc``: simulated meetings (``--per-speaker`` random clips of every
  speaker), average-linkage clustering at the best single threshold, share
  of clips on the right speaker (best cluster -> speaker mapping).

Usage::

  python -m sherpa_embed_asr.eval speakers [--manifest .cache/eval/jvnv/manifest.json] \\
      [--model models/<embedding>.onnx ...] [--crop 0 --crop 1.5]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from ..audio_io import read_wav_mono
from ..eval_common import data_dir, write_json
from .cluster import ahc_average, centred, dprime, l2, mapped_accuracy

THRESHOLDS = tuple(round(float(t), 2) for t in np.arange(-0.2, 0.9, 0.05))


def load_manifest(path: Path) -> tuple[list[np.ndarray], list[str]]:
    """Clips + labels; ``wav`` may be absolute or relative to the manifest.
    Every clip counts: ``ok`` only says whether its transcript was matched
    (needed for ASR sets, not for telling voices apart)."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    clips, labels = [], []
    for row in rows:
        wav = Path(row["wav"])
        if not wav.is_absolute() and not wav.is_file():
            wav = Path(path).parent / wav
        clips.append(read_wav_mono(wav))
        labels.append(str(row["spk"]))
    return clips, labels


def crop(audio: np.ndarray, seconds: float, sample_rate: int = 16000) -> np.ndarray:
    if seconds <= 0:
        return audio
    n = int(seconds * sample_rate)
    start = max(0, (audio.size - n) // 2)
    return audio[start : start + n]


def sherpa_embedder(model: Path, threads: int = 2) -> Callable[[np.ndarray], np.ndarray]:
    import sherpa_onnx  # type: ignore

    ex = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=threads)
    )

    def embed(audio: np.ndarray) -> np.ndarray:
        st = ex.create_stream()
        st.accept_waveform(16000, audio)
        st.input_finished()
        return np.asarray(ex.compute(st), dtype=np.float64)

    return embed


def meetings(labels: Sequence[str], count: int, per_speaker: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels)
    out = []
    for _ in range(count):
        ids: list[int] = []
        for s in sorted(set(labels)):
            pool = np.where(lab == s)[0]
            ids += list(rng.choice(pool, min(per_speaker, pool.size), replace=False))
        out.append(np.asarray(ids))
    return out


def score(emb: np.ndarray, labels: Sequence[str], sets: list[np.ndarray]) -> dict:
    """d' over all clips; clustering accuracy over ``sets`` (raw / centred)."""
    lab = np.asarray(labels)
    out = {}
    for norm, fn in (("raw", l2), ("centred", centred)):
        x = fn(emb)
        best = (-1.0, None)
        for thr in THRESHOLDS:
            acc = float(np.mean([mapped_accuracy(ahc_average(fn(emb[m]), thr), lab[m]) for m in sets]))
            if acc > best[0]:
                best = (acc, thr)
        out[norm] = {
            "dprime": round(dprime(x, labels), 2),
            "dprime_same_group": round(dprime(x, labels, same_group_only=True), 2),
            "ahc_acc": round(best[0], 3),
            "ahc_threshold": best[1],
        }
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--manifest", type=Path, default=None, help="default <root>/.cache/eval/jvnv/manifest.json")
    ap.add_argument("--model", action="append", default=[], help="embedding ONNX (repeatable; default: product model)")
    ap.add_argument("--crop", action="append", type=float, default=[], help="seconds, 0 = whole clip (default 0 and 1.5)")
    ap.add_argument("--meetings", type=int, default=60)
    ap.add_argument("--per-speaker", type=int, default=4)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    manifest = args.manifest or data_dir(args.root, "jvnv") / "manifest.json"
    if not manifest.is_file():
        ap.error(f"no manifest at {manifest} (python scripts/fetch_jvnv_manifest.py)")
    from ..config_schema import default

    models = [Path(m) for m in args.model] or [Path(default("embedding_model"))]
    models = [m if m.is_absolute() else args.root / m for m in models]
    clips, labels = load_manifest(manifest)
    sets = meetings(labels, args.meetings, args.per_speaker)
    rows = []
    for model in models:
        embed = sherpa_embedder(model)
        for seconds in args.crop or [0.0, 1.5]:
            t = time.time()
            emb = np.stack([embed(crop(a, seconds)) for a in clips])
            row = {"model": model.name, "crop": seconds or "full", "embed_sec": round(time.time() - t, 1)}
            row.update(score(emb, labels, sets))
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)
    write_json(args.json_out, {"manifest": str(manifest), "clips": len(clips), "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
