#!/usr/bin/env python3
"""Training windows and the teacher's embeddings of them, computed once.

A slow teacher (ReDimNet2-B6, waveform in) need not run at every training step:
the student's target is the teacher's answer to the CLEAN window, which never
changes. Two stages, both resumable:

    python scripts/distill/cache_teacher.py windows --parquet /content/reazon --out /content/kd
        -> windows.i16 (N x 64000 int16, 4 s at 16 kHz, one per utterance), windows.json
    python scripts/distill/cache_teacher.py embed --out /content/kd --teacher b6.onnx --name b6
        -> teacher_b6.npy (N x D float32, L2-normalised), teacher_b6.done (rows done)

The parquet needs an ``audio`` column of {bytes} (Hugging Face audio datasets);
the bytes are read with soundfile, a dependency of this training script only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SR, WIN = 16000, 64000


def pick_window(x: np.ndarray, min_sec: float) -> np.ndarray | None:
    """The loudest 4 s (0.5 s grid); shorter utterances are repeated to 4 s."""
    if len(x) < min_sec * SR:
        return None
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)), mode="wrap")
    e = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    starts = np.arange(0, len(x) - WIN + 1, SR // 2)
    a = int(starts[np.argmax(e[starts + WIN] - e[starts])])
    w = x[a: a + WIN]
    return w if np.sqrt(np.mean(w.astype(np.float64) ** 2)) > 3e-3 * 32768 else None


def _decode(row: bytes):
    import io

    import soundfile as sf

    try:
        x, sr = sf.read(io.BytesIO(row), dtype="int16")
    except Exception:  # noqa: BLE001 - a broken file in the corpus: skip it
        return None
    if x.ndim > 1:
        x = x[:, 0]
    return x if sr == SR else None


def windows(a) -> int:
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq

    files = sorted(a.parquet.glob("*.parquet"))
    n = bad = 0
    t0 = time.time()
    with open(a.out / "windows.i16", "wb") as f, ThreadPoolExecutor(2) as ex:
        for p in files:
            for rb in pq.ParquetFile(p).iter_batches(batch_size=256, columns=["audio"]):
                rows = [r["bytes"] for r in rb.column(0).to_pylist()]
                for x in ex.map(_decode, rows):
                    w = None if x is None else pick_window(x, a.min_sec)
                    if w is None:
                        bad += 1
                        continue
                    f.write(w.tobytes())
                    n += 1
            print(f"{p.name}: {n} windows, {bad} skipped, {time.time() - t0:.0f} s", flush=True)
    (a.out / "windows.json").write_text(json.dumps({"n": n, "skipped": bad}))
    return 0 if n else 1


def embed(a) -> int:
    import onnxruntime as ort
    import torch  # noqa: F401 - its CUDA libraries are the ones onnxruntime-gpu loads

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    n = json.loads((a.out / "windows.json").read_text())["n"]
    w = np.memmap(a.out / "windows.i16", np.int16, "r", shape=(n, WIN))
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(str(a.teacher), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    out, done = a.out / f"teacher_{a.name}.npy", a.out / f"teacher_{a.name}.done"
    start = int(done.read_text()) if done.is_file() and out.is_file() else 0
    if start:
        e = np.lib.format.open_memmap(out, "r+")
    else:
        d = s.run(None, {name: w[:1].astype(np.float32) / 32768})[0].shape[-1]
        e = np.lib.format.open_memmap(out, "w+", np.float32, (n, d))
    t0 = time.time()
    for i in range(start, n):
        v = s.run(None, {name: w[i: i + 1].astype(np.float32) / 32768})[0][0]
        e[i] = v / np.linalg.norm(v)
        if (i + 1) % 1000 == 0 or i + 1 == n:
            e.flush()
            done.write_text(str(i + 1))
            print(f"{i + 1}/{n}, {(time.time() - t0) / (i + 1 - start) * 1000:.1f} ms each", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows")
    w.add_argument("--parquet", type=Path, required=True)
    w.add_argument("--min-sec", type=float, default=2.5)
    e = sub.add_parser("embed")
    e.add_argument("--teacher", type=Path, required=True)
    e.add_argument("--name", required=True)
    for p in (w, e):
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return windows(a) if a.cmd == "windows" else embed(a)


if __name__ == "__main__":
    sys.exit(main())
