#!/usr/bin/env python3
"""The whole CAM++ distillation in one unattended run on a free GPU machine (Kaggle).

Fetches the data and the models, computes the teacher's answers (one process per
GPU), trains, exports. Everything large goes to --work; --out (Kaggle keeps
/kaggle/working) gets the checkpoint, the ONNX model, the history and the logs.

    python scripts/distill/kaggle_run.py --smoke      # one shard, 200 steps
    python scripts/distill/kaggle_run.py              # small + 28 shards of medium

docs/DIAR_DISTILL.md. No account or token is needed: the data (ReazonSpeech, as
converted by japanese-asr) and the models are public.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co/"
DATA = HF + "datasets/japanese-asr/whisper_transcriptions.reazonspeech.{s}/resolve/main/{s}/train-{i:05d}-of-{n:05d}.parquet"
STUDENT = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
STUDENT_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{STUDENT}"
TEACHER_SHA = "e517c13c1c99d6d60e0164ee99bc6c880711766f4fd55a456616c41f6adb8a38"
T0 = time.time()


def say(*x) -> None:
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *x, flush=True)


def fetch(url: str, to: Path, sha: str | None = None) -> Path:
    to.parent.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        try:
            tmp = to.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                want = r.headers.get("Content-Length")
            if want and tmp.stat().st_size != int(want):
                raise OSError(f"{tmp.stat().st_size} of {want} bytes")
            break
        except OSError as e:
            say(f"{to.name}: {e}, attempt {i + 1}")
            time.sleep(5 * (i + 1))
    else:
        raise SystemExit(f"could not fetch {url}")
    if sha and hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
        raise SystemExit(f"{to.name}: unexpected SHA-256")
    return tmp.replace(to)


def run(log: Path, *cmd, gpu: int | None = None) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "python"))
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with open(log, "a") as f:
        r = subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT,
                           check=False)
    tail = log.read_text(errors="replace").splitlines()[-25 if r.returncode else -2:]
    say(f"{log.name}: exit {r.returncode}\n  " + "\n  ".join(tail))
    if r.returncode:
        raise RuntimeError(f"{log.name} failed")


def workers(n: int, jobs: list, do) -> None:
    """do(worker, job) for every job on n threads; the first failure ends the run."""
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    bad: list = []

    def loop(k):
        while not bad:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                do(k, j)
            except BaseException as e:  # noqa: BLE001 - reported below, in the main thread
                bad.append(e)

    ts = [threading.Thread(target=loop, args=(k,)) for k in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if bad:
        raise SystemExit(f"failed: {bad[0]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path("/tmp/distill"))
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--hours", type=float, default=11.0, help="end the training in time for this total")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.splitlines())
    say(f"{gpus} GPUs, {os.cpu_count()} CPUs, {shutil.disk_usage(a.work.parent).free / 1e9:.0f} GB free")

    fetch(STUDENT_URL, ROOT / "models" / STUDENT)
    b6 = fetch(HF + "Kong-77/ReDimNet2-B3-B6-ONNX/resolve/main/b6.onnx", a.work / "b6.onnx", TEACHER_SHA)
    # The first folder is round 1's (same windows, same held-out 1,000); the others are for training only.
    small, medium = [("small", i, 15) for i in range(15)], [("medium", i, 141) for i in range(2, 141, 5)]
    sets = {"kd0": small[:1], "kd1": medium[:1]} if a.smoke else \
        {"kd0": small, **{f"kd{k + 1}": medium[k::4] for k in range(4)}}

    def windows(_, k):
        raw = a.work / f"raw_{k}"
        urls = [(DATA.format(s=s, i=i, n=n), raw / f"{s}-{i:05d}.parquet") for s, i, n in sets[k]]
        workers(4, urls, lambda _, u: fetch(*u))
        run(a.out / f"windows_{k}.log", HERE / "cache_teacher.py", "windows", "--parquet", raw, "--out", a.work / k)
        shutil.rmtree(raw)  # downloaded above

    ready: queue.Queue = queue.Queue()

    def prepare():
        try:
            for k in sets:
                windows(0, k)
                ready.put(k)
        except BaseException as e:  # noqa: BLE001 - raised again by the embedding threads
            ready.put(e)
        for _ in range(gpus):
            ready.put(None)

    def embed(g, _):
        while (k := ready.get()) is not None:
            if isinstance(k, BaseException):
                raise k
            run(a.out / f"embed_{k}.log", HERE / "cache_teacher.py", "embed", "--out", a.work / k,
                "--teacher", b6, "--name", "b6", gpu=g)

    threading.Thread(target=prepare, daemon=True).start()
    workers(gpus, list(range(gpus)), embed)
    done = {k: int((a.work / k / "teacher_b6.done").read_text()) for k in sets}
    say("teacher done:", done)

    steps = 200 if a.smoke else a.steps
    left = a.hours * 60 - (time.time() - T0) / 60 - 15
    run(a.out / "train.log", HERE / "train_cached.py", "--data", a.work / "kd0",
        *(x for k in list(sets)[1:] for x in ("--more", a.work / k)),
        "--teachers", "b6", "--out", a.work / "run", "--steps", steps, "--batch", a.batch, "--amp",
        "--crop-sec", "1.0,1.5,2.0,3.0,4.0", "--max-minutes", int(left),
        *(("--valid-every", 100) if a.smoke else ("--valid-every", 1000)), gpu=0)
    for f in ("best.pt", "last.pt", "history.json"):
        if (a.work / "run" / f).is_file():
            shutil.copy(a.work / "run" / f, a.out / f)
    run(a.out / "export.log", HERE / "export.py", a.out / "best.pt", "--out", a.out / "campplus_ja.onnx",
        "--teacher-name", "ReDimNet2-B6", "--centre-on", a.work / "kd0", gpu=0)
    (a.out / "run.json").write_text(json.dumps({
        "windows": done, "steps": steps, "minutes": round((time.time() - T0) / 60, 1),
        "sha256": hashlib.sha256((a.out / "campplus_ja.onnx").read_bytes()).hexdigest()}, indent=1))
    say((a.out / "run.json").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
