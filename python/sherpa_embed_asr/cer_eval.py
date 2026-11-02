"""Online CER eval gate for Phase 2 (JSUT / CV-JA; no vendored audio).

Mirrors suite CER normalizer + EditOps. Product gates:
  - CER < 0.1 on P0 (JSUT and/or Common Voice JA)
  - RTF ≤ 1.2 (processing / audio; warmup excluded)

Usage:
  scripts/fetch_eval_data.sh [--limit N]
  python -m sherpa_embed_asr.cer_eval --corpus jsut_basic5000 --limit 20 --root .
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .cer import EditOps, character_error_ops, normalize_for_cer
from .metrics import rss_bytes
from .pipeline import AsrHarnessConfig, SimulateStreamingAsr

CORPORA = {
    "jsut_basic5000": {
        "hf": "japanese-asr/ja_asr.jsut_basic5000",
        "priority": "P0",
        "split": "test",
    },
    "common_voice_ja": {
        "hf": "japanese-asr/ja_asr.common_voice_8_0",
        "priority": "P0",
        "split": "test",
    },
    "tedxjp_10k": {
        "url": "https://github.com/laboroai/TEDxJP-10K",
        "priority": "P1",
        "split": None,
    },
}

CER_GATE = 0.1
RTF_GATE = 1.2


@dataclass
class Utterance:
    """One eval item: PCM + reference text."""

    utt_id: str
    text: str
    audio: np.ndarray  # float32 mono 16 kHz
    sample_rate: int = 16000


def ensure_cache_dir(cache_dir: Path) -> Path:
    """Create gitignored eval cache directory."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def fetch_corpus(
    name: str,
    cache_dir: Path,
    *,
    limit: Optional[int] = None,
    split: Optional[str] = None,
) -> Path:
    """Download HF corpus metadata+audio into cache_dir/<name>/ via datasets.

    Returns the local corpus root. TEDx (P1) is not auto-fetched.
    """
    if name not in CORPORA:
        raise KeyError(f"Unknown corpus {name}; choose from {list(CORPORA)}")
    meta = CORPORA[name]
    if "hf" not in meta:
        raise RuntimeError(
            f"{name} is P1/manual ({meta.get('url')}); not auto-fetched."
        )
    root = ensure_cache_dir(cache_dir) / name
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "FETCHED.json"
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install datasets + soundfile: "
            "pip install 'datasets>=2.14' soundfile huggingface_hub"
        ) from exc

    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "Install soundfile: pip install soundfile"
        ) from exc

    hf_id = meta["hf"]
    use_split = split or meta.get("split") or "test"
    print(f"Fetching {hf_id} split={use_split} → {root}", file=sys.stderr)
    ds = load_dataset(hf_id, split=use_split)
    # Common column names across japanese-asr/* datasets.
    audio_col = "audio" if "audio" in ds.column_names else ds.column_names[0]
    text_col = (
        "transcription"
        if "transcription" in ds.column_names
        else "sentence"
        if "sentence" in ds.column_names
        else "text"
        if "text" in ds.column_names
        else None
    )
    if text_col is None:
        raise RuntimeError(
            f"No text column in {hf_id}; columns={ds.column_names}"
        )
    # decode=False + soundfile: datasets≥4 defaults to torchcodec/FFmpeg,
    # which often fails on Windows without full-shared FFmpeg DLLs.
    ds = ds.cast_column(audio_col, Audio(decode=False))
    n = len(ds) if limit is None else min(limit, len(ds))
    index: list[dict[str, Any]] = []
    wav_dir = root / "wav"
    wav_dir.mkdir(exist_ok=True)
    for i in range(n):
        row = ds[i]
        audio = row[audio_col]
        text = str(row[text_col] or "")
        arr, sr = _decode_hf_audio_soundfile(audio, sf)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32)
        if sr != 16000:
            arr = _resample_linear(arr, sr, 16000)
            sr = 16000
        utt_id = f"{name}_{i:05d}"
        wav_path = wav_dir / f"{utt_id}.wav"
        _write_wav_f32(wav_path, arr, sr)
        ref_path = wav_dir / f"{utt_id}.txt"
        ref_path.write_text(text, encoding="utf-8")
        index.append(
            {
                "id": utt_id,
                "wav": str(wav_path.relative_to(root)),
                "text": text,
                "sample_rate": sr,
                "audio_sec": float(arr.size) / float(sr),
            }
        )
        if (i + 1) % 20 == 0 or i + 1 == n:
            print(f"  cached {i + 1}/{n}", file=sys.stderr)
    marker.write_text(
        json.dumps(
            {
                "corpus": name,
                "hf": hf_id,
                "split": use_split,
                "n": n,
                "normalize": "suite_normalize_for_cer",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (root / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return root


def iter_cached_utterances(
    corpus_root: Path,
    *,
    limit: Optional[int] = None,
) -> Iterator[Utterance]:
    """Yield utterances from a fetched corpus root."""
    index_path = corpus_root / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Missing {index_path}; run fetch_eval_data / --fetch first"
        )
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    if limit is not None:
        rows = rows[:limit]
    for row in rows:
        wav = corpus_root / row["wav"]
        text = row.get("text")
        if text is None:
            text = (corpus_root / row["wav"]).with_suffix(".txt").read_text(
                encoding="utf-8"
            )
        audio, sr = _read_wav_f32(wav)
        yield Utterance(
            utt_id=row["id"],
            text=str(text),
            audio=audio,
            sample_rate=sr,
        )


def _decode_hf_audio_soundfile(
    audio: dict[str, Any],
    sf: Any,
) -> tuple[np.ndarray, int]:
    """Decode HF Audio(decode=False) payload via soundfile (no torchcodec)."""
    import io

    raw = audio.get("bytes")
    path = audio.get("path")
    if raw:
        arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
    elif path:
        arr, sr = sf.read(path, dtype="float32")
    else:
        raise ValueError(f"HF audio row missing bytes/path: {audio!r}")
    return np.asarray(arr, dtype=np.float32), int(sr)


def _resample_linear(
    audio: np.ndarray,
    src_sr: int,
    dst_sr: int,
) -> np.ndarray:
    """Cheap mono resample for CER cache (eval-only, not product path)."""
    if src_sr == dst_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    n_out = max(1, int(round(audio.size * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _write_wav_f32(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = np.clip(audio, -1.0, 1.0)
    ints = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(ints.tobytes())


def _read_wav_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
        sw = wf.getsampwidth()
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def transcribe_utt(
    engine: SimulateStreamingAsr,
    utt: Utterance,
) -> tuple[str, float, float]:
    """Run one utterance; return (hyp, audio_sec, wall_sec).

    Warmup/init is outside; wall is decode-only (suite RTF practice).
    """
    engine.reset()
    finals: list[str] = []

    def on_event(ev: dict) -> None:
        if ev.get("type") == "final":
            finals.append(ev.get("text") or "")

    prev = engine.on_event
    engine.on_event = on_event
    t0 = time.perf_counter()
    chunk = 1600
    audio = utt.audio
    for i in range(0, len(audio), chunk):
        engine.push_pcm(audio[i : i + chunk])
    engine.flush()
    wall = time.perf_counter() - t0
    engine.on_event = prev
    audio_sec = float(len(audio)) / float(utt.sample_rate)
    return "".join(finals), audio_sec, wall


def evaluate(
    engine: SimulateStreamingAsr,
    utterances: list[Utterance],
    *,
    cer_gate: float = CER_GATE,
    rtf_gate: float = RTF_GATE,
) -> dict[str, Any]:
    """Micro-average CER + pipeline RTF over utterances; gate flags."""
    rows: list[dict[str, Any]] = []
    total_ref = 0
    total_dist = 0
    sum_audio = 0.0
    sum_wall = 0.0
    for utt in utterances:
        hyp, audio_sec, wall = transcribe_utt(engine, utt)
        ops: EditOps = character_error_ops(utt.text, hyp)
        total_ref += ops.ref_chars
        total_dist += ops.distance
        sum_audio += audio_sec
        sum_wall += wall
        rows.append(
            {
                "id": utt.utt_id,
                "ref": utt.text,
                "hyp": hyp,
                "ref_norm": normalize_for_cer(utt.text),
                "hyp_norm": normalize_for_cer(hyp),
                "cer": ops.cer,
                "ops": ops.to_dict(),
                "audio_sec": audio_sec,
                "wall_sec": wall,
                "rtf": (wall / audio_sec) if audio_sec > 0 else 0.0,
            }
        )
    micro_cer = (total_dist / total_ref) if total_ref > 0 else 0.0
    rtf = (sum_wall / sum_audio) if sum_audio > 0 else 0.0
    return {
        "n": len(rows),
        "micro_cer": micro_cer,
        "mean_utt_cer": (
            float(np.mean([r["cer"] for r in rows])) if rows else 0.0
        ),
        "rtf": rtf,
        "sum_audio_sec": sum_audio,
        "sum_wall_sec": sum_wall,
        "cer_gate": cer_gate,
        "rtf_gate": rtf_gate,
        "passes_cer_gate": micro_cer < cer_gate,
        "passes_rtf_gate": rtf <= rtf_gate,
        "passes_all_gates": micro_cer < cer_gate and rtf <= rtf_gate,
        "normalize": "suite_normalize_for_cer",
        "rtf_definition": "processing_seconds / audio_seconds (warmup excluded)",
        "rss_bytes": rss_bytes(),
        "provider_used": engine.provider_used,
        "fell_back_to_cpu": engine.fell_back_to_cpu,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-corpora",
        action="store_true",
        help="Print configured online corpora and exit",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".eval_cache"),
        help="Download cache (gitignored)",
    )
    parser.add_argument(
        "--corpus",
        default="jsut_basic5000",
        choices=sorted(CORPORA.keys()),
        help="P0/P1 corpus key",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch/refresh corpus into cache before eval",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Download corpus into cache and exit (no ASR)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Max utterances (default 20; use 0 for all cached)",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/asr_default.json"),
    )
    parser.add_argument("--provider", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--cer-gate",
        type=float,
        default=CER_GATE,
        help="Product CER gate (default 0.1)",
    )
    parser.add_argument(
        "--rtf-gate",
        type=float,
        default=RTF_GATE,
        help="Product RTF gate (default 1.2)",
    )
    parser.add_argument(
        "--ref",
        type=Path,
        default=None,
        help="Offline: reference text file (suite wds eval style)",
    )
    parser.add_argument(
        "--hyp",
        type=Path,
        default=None,
        help="Offline: hypothesis text file",
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Exit 1 when CER/RTF gates fail",
    )
    args = parser.parse_args(argv)

    if args.list_corpora:
        print(json.dumps(CORPORA, indent=2, ensure_ascii=False))
        return 0

    # Suite-style offline text CER (no model).
    if args.ref is not None or args.hyp is not None:
        if args.ref is None or args.hyp is None:
            print("--ref and --hyp must be used together", file=sys.stderr)
            return 2
        ref = args.ref.read_text(encoding="utf-8")
        hyp = args.hyp.read_text(encoding="utf-8")
        ops = character_error_ops(ref, hyp)
        out = {
            "mode": "text_only",
            "normalize": "suite_normalize_for_cer",
            **ops.to_dict(),
            "passes_cer_gate": ops.cer < args.cer_gate,
            "cer_gate": args.cer_gate,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        if args.json_out:
            args.json_out.write_text(
                json.dumps(out, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if args.fail_on_gate and not out["passes_cer_gate"]:
            return 1
        return 0

    cache = (
        args.cache_dir
        if args.cache_dir.is_absolute()
        else args.root / args.cache_dir
    )
    limit = None if args.limit == 0 else args.limit
    corpus_root = cache / args.corpus
    if args.fetch or args.fetch_only or not (corpus_root / "index.json").is_file():
        if args.corpus == "tedxjp_10k":
            print(
                "TEDxJP-10K is P1 manual; see CORPORA url.",
                file=sys.stderr,
            )
            return 2
        fetch_corpus(args.corpus, cache, limit=limit)
        if args.fetch_only:
            print(
                json.dumps(
                    {
                        "fetched": args.corpus,
                        "cache": str(corpus_root),
                        "limit": limit,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0

    utterances = list(iter_cached_utterances(corpus_root, limit=limit))
    if not utterances:
        print("No utterances in cache", file=sys.stderr)
        return 2

    cfg_path = (
        args.config if args.config.is_absolute() else args.root / args.config
    )
    cfg = (
        AsrHarnessConfig.from_json(cfg_path)
        if cfg_path.is_file()
        else AsrHarnessConfig()
    )
    if args.provider:
        cfg.provider = args.provider
    # CER gate RTF = final decode cost only (partial UI refreshes excluded).
    cfg.emit_partials = False
    cfg = cfg.resolve(args.root)

    engine = SimulateStreamingAsr(config=cfg)
    print(
        f"Init ASR provider={cfg.provider} (OpenVINO default; CPU fallback)…",
        file=sys.stderr,
    )
    engine.init()
    result = evaluate(
        engine,
        utterances,
        cer_gate=args.cer_gate,
        rtf_gate=args.rtf_gate,
    )
    result["corpus"] = args.corpus
    result["cache_dir"] = str(corpus_root)

    # Compact stdout; full rows in --json-out.
    summary = {k: v for k, v in result.items() if k != "rows"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {args.json_out}", file=sys.stderr)

    if not result["passes_cer_gate"]:
        print(
            f"WARN: CER {result['micro_cer']:.4f} >= {args.cer_gate}",
            file=sys.stderr,
        )
    if not result["passes_rtf_gate"]:
        print(
            f"WARN: RTF {result['rtf']:.4f} > {args.rtf_gate}",
            file=sys.stderr,
        )
    if args.fail_on_gate and not result["passes_all_gates"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
