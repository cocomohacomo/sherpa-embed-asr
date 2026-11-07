#!/usr/bin/env python3
"""Lay out JVS as ``<speaker>/*.wav`` at 16 kHz for CAM++ calibration.

Official Drive is often quota-blocked; this fetches the same ``jvs_ver1.zip``
from the Hugging Face mirror used for local research (audio is not committed).
JVNV eval speakers (F1/F2/M1/M2) are excluded by id.

    python scripts/prepare_jvs_spk.py
    -> .cache/eval/jvs_spk/jvsNNN/*.wav
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import wave
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SR_OUT = 16000
JVNV_SPK = {"F1", "F2", "M1", "M2"}
SPK_RE = re.compile(r"(jvs\d{3})", re.IGNORECASE)
HF_REPO = "tanaka5/models0918"
HF_FILE = "jvs_ver1.zip"


def _resample_24k_to_16k(x: np.ndarray) -> np.ndarray:
    """24 kHz mono float32 -> 16 kHz (polyphase 2/3)."""
    try:
        from scipy.signal import resample_poly
    except ImportError:  # pragma: no cover
        n = int(round(len(x) * SR_OUT / 24000))
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        src = np.linspace(0.0, 1.0, len(x), endpoint=False)
        return np.interp(t, src, x).astype(np.float32)
    return resample_poly(x, 2, 3).astype(np.float32)


def _read_pcm16(blob: bytes) -> tuple[np.ndarray, int]:
    """Read 16-bit WAV bytes -> (float32 mono, sample rate)."""
    with wave.open(io.BytesIO(blob), "rb") as w:
        sr = int(w.getframerate())
        ch = max(1, w.getnchannels())
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"expected 16-bit PCM, got {sw * 8}-bit")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def _write_pcm16(path: Path, pcm: np.ndarray, sr: int = SR_OUT) -> None:
    """Write mono float32 as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(pcm, -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((clipped * 32767.0).astype("<i2").tobytes())


def download_zip(dest: Path) -> Path:
    """Download ``jvs_ver1.zip`` if missing. Returns the zip path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000_000:
        return dest
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=HF_REPO,
        filename=HF_FILE,
        local_dir=str(dest.parent),
    )
    got = Path(path)
    if got.resolve() != dest.resolve() and got.is_file():
        dest.write_bytes(got.read_bytes()) if not dest.exists() else None
    return dest if dest.is_file() else got


def layout_from_zip(
    zip_path: Path,
    out_dir: Path,
    *,
    max_speakers: int,
    per_speaker: int,
) -> dict[str, int]:
    """Extract parallel100 clips into ``out_dir/<spk>/*.wav`` at 16 kHz."""
    counts: dict[str, int] = defaultdict(int)
    by_spk: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            low = name.replace("\\", "/").lower()
            if "parallel100" not in low or not low.endswith(".wav"):
                continue
            m = SPK_RE.search(low)
            if not m:
                continue
            spk = m.group(1).lower()
            if spk.upper() in JVNV_SPK:
                continue
            by_spk[spk].append(name)
        speakers = sorted(by_spk)[:max_speakers]
        for spk in speakers:
            files = sorted(by_spk[spk])[:per_speaker]
            for name in files:
                pcm, sr = _read_pcm16(zf.read(name))
                if sr == 24000:
                    pcm = _resample_24k_to_16k(pcm)
                elif sr != SR_OUT:
                    n = int(round(len(pcm) * SR_OUT / sr))
                    t = np.linspace(0.0, 1.0, n, endpoint=False)
                    src = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
                    pcm = np.interp(t, src, pcm).astype(np.float32)
                stem = Path(name.replace("\\", "/")).stem
                _write_pcm16(out_dir / spk / f"{stem}.wav", pcm)
                counts[spk] += 1
    return dict(counts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--zip",
        default=str(REPO / ".cache" / "eval" / "jvs_raw" / "jvs_ver1.zip"),
    )
    ap.add_argument(
        "--out",
        default=str(REPO / ".cache" / "eval" / "jvs_spk"),
    )
    ap.add_argument("--max-speakers", type=int, default=50)
    ap.add_argument("--per-speaker", type=int, default=8)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    zip_path = Path(args.zip)
    out_dir = Path(args.out)
    if not args.skip_download:
        print(f"ensuring zip at {zip_path} …", flush=True)
        zip_path = download_zip(zip_path)
    if not zip_path.is_file():
        print(f"missing zip: {zip_path}", file=sys.stderr)
        return 1
    print(
        f"extracting <= {args.max_speakers} speakers x "
        f"{args.per_speaker} parallel100 -> {out_dir}",
        flush=True,
    )
    counts = layout_from_zip(
        zip_path,
        out_dir,
        max_speakers=args.max_speakers,
        per_speaker=args.per_speaker,
    )
    n_ok = sum(1 for n in counts.values() if n > 4)
    print(
        f"speakers={len(counts)} with>4utt={n_ok} files={sum(counts.values())}",
        flush=True,
    )
    return 0 if n_ok >= 8 else 2


if __name__ == "__main__":
    raise SystemExit(main())
