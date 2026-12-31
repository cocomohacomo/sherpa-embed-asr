#!/usr/bin/env python3
"""Checkpoint -> CAM++ ONNX for the engine (+ the trunk / head split).

The trained tensors are written into a copy of the shipped CAM++ graph
(common.write_back), so names, I/O, metadata and the trunk split point stay
the same. Checks:

1. torch student vs exported ONNX on random features (max |diff|),
2. sherpa-onnx's SpeakerEmbeddingExtractor loads it (the engine's host path),
3. scripts/split_campplus_trunk.py --check (the engine's trunk path),
4. graph unchanged: same node list as the original (same speed).

    python scripts/distill/export.py runs/d1/best.pt --out models/campplus_ja_distill.onnx
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_torch, write_back  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "models" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"


def centre(student, base: Path, data: Path, n: int = 3000) -> None:
    """Take the mean voice out of the embedding, inside the model.

    Neither loss sees a part common to every voice (the relational loss centres,
    the rotation carries the teacher's mean along), so the cosine of two different
    voices drifts up (median 0.58 where the shipped model has 0.35) and the
    engine's thresholds on plain cosines (change points, new speakers) stop
    working. The last layer is a BatchNorm without scale: its mean takes the shift.
    """
    import onnx
    from onnx import numpy_helper

    from train_cached import WIN, Fbank

    wav = np.memmap(data / "windows.i16", np.int16, "r").reshape(-1, WIN)
    idx = np.sort(np.random.default_rng(0).choice(len(wav), min(n, len(wav)), replace=False))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    student.to(dev)
    fb = Fbank().to(dev)

    def embed():
        with torch.no_grad():
            return torch.cat([student(fb(torch.from_numpy(wav[idx[i: i + 50]].astype(np.float32) / 32768).to(dev)[:, 16000:48000]))
                              for i in range(0, len(idx), 50)])

    def pairs(e):
        u = torch.nn.functional.normalize(e, dim=-1)
        return float((u @ u.t())[torch.triu(torch.ones(len(u), len(u), device=u.device), 1) > 0].median())

    e = embed()
    # its statistics are loose tensors in the converted module (common.write_back)
    # and stay as shipped in training: find them by value
    stats = {t.name.rsplit(".", 1)[1]: numpy_helper.to_array(t) for t in onnx.load(str(base)).graph.initializer
             if t.name.startswith("xvector.dense.nonlinear.batchnorm.")}
    loose = [t for k, t in [*student.named_buffers(), *student.named_parameters()] if k.startswith("initializers.")]
    mean, var = ([t for t in loose if np.array_equal(t.detach().cpu().numpy(), stats[k])]
                 for k in ("running_mean", "running_var"))
    if len(mean) != 1 or len(var) != 1:
        raise SystemExit("the last BatchNorm's statistics were not found")
    with torch.no_grad():
        mean[0] += e.mean(0) * torch.sqrt(var[0] + 1e-5)
    after = embed()
    print(f"centred on {len(idx)} windows: |mean| {float(e.mean(0).norm()):.2f} -> {float(after.mean(0).norm()):.4f}, "
          f"cosine of two voices (median) {pairs(e):.3f} -> {pairs(after):.3f}")
    if float(after.mean(0).norm()) > 0.01 * float(e.mean(0).norm()):
        raise SystemExit("the shift did not take")
    student.cpu()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split-dir", type=Path, help="also write campplus_trunk/head.onnx here")
    ap.add_argument("--teacher-name", default="ERes2NetV2", help="written into the model's metadata")
    ap.add_argument("--centre-on", type=Path,
                    help="cache_teacher.py's folder: subtract the mean embedding of its windows")
    a = ap.parse_args()
    import onnx
    import onnxruntime as ort

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    student = load_torch(a.base)
    student.load_state_dict(ck["student"])
    student.eval()
    step = ck.get("step", 0)
    if a.centre_on:
        centre(student, a.base, a.centre_on)
    n = write_back(a.base, student, a.out,
                   comment=f"CAM++ zh-cn distilled from {a.teacher_name} on Japanese speech (step {step}); "
                           "sherpa-embed-asr scripts/distill")
    print(f"wrote {a.out} ({n} tensors)")

    x = np.random.default_rng(0).standard_normal((2, 300, 80)).astype(np.float32)
    with torch.no_grad():
        want = student(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    err = float(np.abs(want - got).max())
    print(f"torch vs onnx max|diff| {err:.2e}")
    if err > 1e-3:
        raise SystemExit("export mismatch")

    base_ops = [(nd.op_type, nd.name) for nd in onnx.load(str(a.base)).graph.node]
    out_ops = [(nd.op_type, nd.name) for nd in onnx.load(str(a.out)).graph.node]
    if base_ops != out_ops:
        raise SystemExit("graph differs from the base model")
    print(f"graph unchanged ({len(out_ops)} nodes)")

    import sherpa_onnx

    ex = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(a.out), num_threads=1))
    st = ex.create_stream()
    st.accept_waveform(16000, (0.1 * np.sin(np.arange(32000) * 0.05)).astype(np.float32))
    st.input_finished()
    print(f"sherpa-onnx loads it: dim {ex.dim}, |e| {np.linalg.norm(ex.compute(st)):.2f}")

    if a.split_dir:
        subprocess.run([sys.executable, str(REPO / "scripts" / "split_campplus_trunk.py"), "--model", str(a.out),
                        "--out-dir", str(a.split_dir), "--check"], check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
