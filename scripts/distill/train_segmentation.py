#!/usr/bin/env python3
"""Fine-tune pyannote segmentation-3.0 (the engine's overlap / change model) on
Japanese talk with overlaps. Same architecture: the weights go back into the
shipped ONNX. pyannote community-1's segmentation has the very same weights as
3.0, so there is no better drop-in to take (docs/DIAR_DISTILL.md).

Training data, built on the GPU:
* simulated Japanese conversations from cache_teacher.py's 4 s windows. Who
  speaks when is known; pauses inside a window come from the shipped model on
  the clean window (easy input), then the mixture (hard input) must give the
  same answer. Voices are told apart, and found again, by the cached speaker
  embeddings of the teacher;
* real meetings: AMI (CC-BY-4.0, diarizers-community/ami), so that far-field
  overlap is not forgotten.

    python scripts/distill/train_segmentation.py ami --out /content/ami ihm/train-00000.parquet ...
    python scripts/distill/train_segmentation.py labels --data /content/kd
    python scripts/distill/train_segmentation.py train --data /content/kd --ami /content/ami --out runs/s1
    python scripts/distill/train_segmentation.py export runs/s1/best.pt --out models/segmentation_ja/model.onnx
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import math
import sys
import time
import types
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "models" / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
ROW = 64000
SHIFT, CENTRE = 270, 495
SINC = "/sincnet/conv1d.0/Concat_2_output_0"
CLASS = [0, 1, 2, 4, 3, 5, 6, -1]  # bits of the three voices -> powerset class (all three: none)
PERMS = list(itertools.permutations(range(3)))


def frames(n: int) -> int:
    t = ((n - 251) // 10 + 1) // 3
    return ((t - 4) // 3 - 4) // 3


class Segmenter(torch.nn.Module):
    """src/segmentation.cpp's forward pass."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("sinc", torch.zeros(80, 1, 251))
        self.register_buffer("wav", torch.tensor([1.0, 0.0]))  # scale and offset of the normalised input
        self.conv = torch.nn.ModuleList([torch.nn.Conv1d(80, 60, 5), torch.nn.Conv1d(60, 60, 5)])
        self.norm = torch.nn.ModuleList([torch.nn.InstanceNorm1d(c, affine=True) for c in (80, 60, 60)])
        self.lstm = torch.nn.LSTM(60, 128, 4, batch_first=True, bidirectional=True, dropout=dropout)
        self.lin = torch.nn.ModuleList([torch.nn.Linear(256, 128), torch.nn.Linear(128, 128), torch.nn.Linear(128, 7)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[:, None]
        x = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + 1e-5) * self.wav[0] + self.wav[1]
        x = F.conv1d(x, self.sinc, stride=10).abs()
        x = F.leaky_relu(self.norm[0](F.max_pool1d(x, 3)))
        for c, n in zip(self.conv, self.norm[1:]):
            x = F.leaky_relu(n(F.max_pool1d(c(x), 3)))
        x = self.lstm(x.transpose(1, 2))[0]
        for m in self.lin[:2]:
            x = F.leaky_relu(m(x))
        return F.log_softmax(self.lin[2](x).float(), -1)


def _onnx_names(model) -> dict:
    def by(prefix):
        return sorted((i.name for i in model.graph.initializer if i.name.startswith(prefix)),
                      key=lambda s: int(s.rsplit("_", 1)[1]))

    bias = [i.name for i in model.graph.initializer if list(i.dims) == [7]]
    return {"lstm": by("onnx::LSTM_"), "mat": by("onnx::MatMul_"), "cls_b": bias[0]}


def _gates(w: np.ndarray, order) -> np.ndarray:
    return np.concatenate([w[128 * k: 128 * (k + 1)] for k in order])


def load_segmenter(path: Path, dropout: float = 0.0) -> Segmenter:
    import onnx
    from onnx import numpy_helper as nh

    m = onnx.load(str(path))
    w = {i.name: nh.to_array(i) for i in m.graph.initializer}
    nm = _onnx_names(m)
    one = [nh.to_array(i) for i in m.graph.initializer  # as src/segmentation.cpp: the first two float scalars
           if list(i.dims) == [1] and i.data_type == onnx.TensorProto.FLOAT]
    sd = {"sinc": w[SINC], "wav": np.concatenate(one[:2])}
    for i in range(2):
        sd[f"conv.{i}.weight"], sd[f"conv.{i}.bias"] = w[f"sincnet.conv1d.{i + 1}.weight"], w[f"sincnet.conv1d.{i + 1}.bias"]
        sd[f"lin.{i}.weight"], sd[f"lin.{i}.bias"] = w[nm["mat"][i]].T, w[f"linear.{i}.bias"]
    sd["lin.2.weight"], sd["lin.2.bias"] = w[nm["mat"][2]].T, w[nm["cls_b"]]
    for i in range(3):
        sd[f"norm.{i}.weight"], sd[f"norm.{i}.bias"] = w[f"sincnet.norm1d.{i}.weight"], w[f"sincnet.norm1d.{i}.bias"]
    for k in range(4):
        b, wi, r = (w[n] for n in nm["lstm"][3 * k: 3 * k + 3])
        for d, tail in enumerate(("", "_reverse")):  # ONNX gates i,o,f,c -> torch i,f,c,o
            o = (0, 2, 3, 1)
            sd[f"lstm.weight_ih_l{k}{tail}"], sd[f"lstm.weight_hh_l{k}{tail}"] = _gates(wi[d], o), _gates(r[d], o)
            sd[f"lstm.bias_ih_l{k}{tail}"], sd[f"lstm.bias_hh_l{k}{tail}"] = _gates(b[d][:512], o), _gates(b[d][512:], o)
    s = Segmenter(dropout)
    s.load_state_dict({k: torch.from_numpy(np.array(v)) for k, v in sd.items()})
    return s


def write_segmenter(base: Path, s: Segmenter, out: Path, comment: str) -> None:
    import onnx
    from onnx import numpy_helper as nh

    m = onnx.load(str(base))
    nm = _onnx_names(m)
    sd = {k: v.detach().cpu().float().numpy() for k, v in s.state_dict().items()}
    w = {nm["cls_b"]: sd["lin.2.bias"], nm["mat"][2]: sd["lin.2.weight"].T}
    for i in range(2):
        w[f"sincnet.conv1d.{i + 1}.weight"], w[f"sincnet.conv1d.{i + 1}.bias"] = sd[f"conv.{i}.weight"], sd[f"conv.{i}.bias"]
        w[nm["mat"][i]], w[f"linear.{i}.bias"] = sd[f"lin.{i}.weight"].T, sd[f"lin.{i}.bias"]
    for i in range(3):
        w[f"sincnet.norm1d.{i}.weight"], w[f"sincnet.norm1d.{i}.bias"] = sd[f"norm.{i}.weight"], sd[f"norm.{i}.bias"]
    back = (0, 3, 1, 2)
    for k in range(4):
        b, wi, r = [], [], []
        for tail in ("", "_reverse"):
            wi.append(_gates(sd[f"lstm.weight_ih_l{k}{tail}"], back))
            r.append(_gates(sd[f"lstm.weight_hh_l{k}{tail}"], back))
            b.append(np.concatenate([_gates(sd[f"lstm.bias_{x}_l{k}{tail}"], back) for x in ("ih", "hh")]))
        for n, v in zip(nm["lstm"][3 * k: 3 * k + 3], (b, wi, r)):
            w[n] = np.stack(v)
    for t in m.graph.initializer:
        if t.name in w:
            v = np.ascontiguousarray(w.pop(t.name), dtype=np.float32)
            if list(v.shape) != list(t.dims):
                raise SystemExit(f"{t.name}: {v.shape} for {list(t.dims)}")
            t.CopyFrom(nh.from_array(v, t.name))
    if w:
        raise SystemExit(f"not in the base model: {sorted(w)}")
    m.metadata_props.add(key="comment", value=comment)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out))


# --- real meetings ------------------------------------------------------------------------


def prepare_ami(a) -> None:
    import pyarrow.parquet as pq

    a.out.mkdir(parents=True, exist_ok=True)
    for p in a.parquet:
        f = pq.ParquetFile(p)
        for g in range(f.num_row_groups):
            for i, r in enumerate(f.read_row_group(g).to_pylist()):
                name = f"{a.prefix}{p.stem}_{g}_{i}"
                with wave.open(io.BytesIO(r["audio"]["bytes"]), "rb") as w:
                    if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
                        print(f"{name}: not 16 kHz mono 16-bit, skipped", flush=True)
                        continue
                    pcm = w.readframes(w.getnframes())
                (a.out / f"{name}.i16").write_bytes(pcm)
                (a.out / f"{name}.json").write_text(json.dumps(
                    list(zip(r["timestamps_start"], r["timestamps_end"], r["speakers"]))), encoding="utf-8")
        print(p.name, flush=True)


class Meetings:
    def __init__(self, root: Path, prefix: str) -> None:
        self.rows = []
        for p in sorted(root.glob(f"{prefix}*.i16")):
            t = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
            self.rows.append((np.memmap(p, np.int16, "r"), np.array([x[:2] for x in t]), [x[2] for x in t]))
        if not self.rows:
            raise SystemExit(f"no meetings {root}/{prefix}*")

    def draw(self, rng, n: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        """k crops of n samples; activity (k, frames, 3), -1 where more than three voices are around."""
        f = frames(n)
        c = (np.arange(f) * SHIFT + CENTRE) / SR
        x, y = np.zeros((k, n), np.float32), np.zeros((k, f, 3), np.int8)
        i = 0
        while i < k:
            w, t, who = self.rows[int(rng.integers(len(self.rows)))]
            s = int(rng.integers(0, len(w) - n))
            s0 = s / SR
            near = np.where((t[:, 0] < s0 + n / SR) & (t[:, 1] > s0))[0]
            if not len(near) and rng.random() < 0.9:
                continue
            act: dict = {}
            for j in near:
                act.setdefault(who[j], np.zeros(f, bool))[(c >= t[j, 0] - s0) & (c < t[j, 1] - s0)] = True
            top = sorted(act.values(), key=lambda v: -int(v.sum()))
            for q, v in enumerate(top[:3]):
                y[i, :, q] = v
            for v in top[3:]:
                y[i, v] = -1
            x[i] = w[s: s + n].astype(np.float32) / 32768
            i += 1
        return x, y


# --- simulated Japanese conversations -----------------------------------------------------


def make_labels(a) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = json.loads((a.data / "windows.json").read_text())["n"]
    wav = np.memmap(a.data / "windows.i16", np.int16, "r")[: n * ROW].reshape(n, ROW)
    m = load_segmenter(a.base).to(dev).eval()
    p = np.zeros((n, frames(ROW)), np.uint8)
    one = np.zeros(n, np.float32)
    with torch.no_grad():
        for i in range(0, n, 128):
            y = m(torch.from_numpy(wav[i: i + 128].astype(np.float32) / 32768).to(dev)).exp()
            p[i: i + 128] = ((1 - y[..., 0]) * 255).round().byte().cpu().numpy()
            c = y.argmax(-1)
            sp = (c > 0).sum(1).clamp_min(1)
            one[i: i + 128] = (torch.stack([(c == k).sum(1) for k in (1, 2, 3)]).amax(0) / sp).cpu().numpy()
    np.savez(a.data / "speech.npz", p=p, one=one)
    print(f"{n} windows, one voice in {float((one > 0.97).mean()):.1%}, speech {float((p > 127).mean()):.1%}")


class Talks:
    """Conversations put together from single-voice windows."""

    def __init__(self, data: Path, teacher: str, dev, rows: np.ndarray, wav, emb, p, one) -> None:
        good = rows[(one[rows] > 0.97) & ((p[rows] > 127).mean(1) > 0.4)]
        self.dev, self.rows = dev, good
        self.wav = torch.from_numpy(np.ascontiguousarray(wav[good])).to(dev)
        pt = torch.from_numpy(p[good]).to(dev)
        self.lab = torch.where(pt > 178, 1, torch.where(pt < 77, 0, -1)).to(torch.int8)
        e = F.normalize(torch.from_numpy(emb[good]).to(dev).float(), dim=-1)
        self.near = []
        for i in range(0, len(e), 2048):
            v, j = (e[i: i + 2048] @ e.t()).topk(6)
            for a, b in zip(v.tolist(), j.tolist()):
                self.near.append([q for s, q in zip(a, b) if s > 0.65])
        self.e = e.cpu().numpy()
        w = self.wav.float() / 32768
        self.rms = torch.cat([q.pow(2).mean(1).sqrt() for q in w.split(1024)]).clamp_min(1e-4).cpu().numpy()
        del w

    def draw(self, rng, n: int, k: int):
        dev, f = self.dev, frames(n)
        x = torch.zeros(k, n, device=dev)
        y = torch.zeros(k, f, 3, dtype=torch.int8, device=dev)
        for i in range(k):
            m = int(rng.choice([1, 2, 3], p=[0.12, 0.5, 0.38]))
            who: list[int] = []
            while len(who) < m:
                q = int(rng.integers(len(self.rows)))
                if all(float(self.e[q] @ self.e[o]) < 0.35 for o in who):
                    who.append(q)
            lev = 10 ** (rng.uniform(-10, 0, m) / 20)

            def put(s: int, at: int, ln: int) -> None:
                r = int(rng.choice(self.near[who[s]] or [who[s]]))
                ln = min(ln, ROW, n - at)
                if ln < 1600:
                    return
                o = int(rng.integers(0, ROW - ln + 1))
                seg = self.wav[r, o: o + ln].float() * (0.1 * float(lev[s]) / float(self.rms[r]) / 32768)
                e = min(160, ln // 4)
                ramp = torch.linspace(0, 1, e, device=dev)
                seg[:e] *= ramp
                seg[-e:] *= ramp.flip(0)
                x[i, at: at + ln] += seg
                a0, a1 = max(0, math.ceil((at - CENTRE) / SHIFT)), min(f, math.ceil((at + ln - CENTRE) / SHIFT))
                if a1 <= a0:
                    return
                j = ((torch.arange(a0, a1, device=dev) * SHIFT + CENTRE - at + o - CENTRE) / SHIFT).round().long()
                v = self.lab[r, j.clamp(0, self.lab.shape[1] - 1)]
                old = y[i, a0:a1, s]
                y[i, a0:a1, s] = torch.where((v == 1) | (old == 1), 1, torch.where((v < 0) | (old < 0), -1, 0)).to(torch.int8)

            t, prev = int(rng.uniform(-1.0, 1.0) * SR), -1
            busy = rng.random() < 0.5  # half of the talks are lively
            while t < n:
                s = int(rng.choice([q for q in range(m) if q != prev or m == 1]))
                ln = int(rng.uniform(0.6, 4.0) * SR)
                put(s, max(0, t), ln - max(0, -t))
                if m > 1 and ln > 1.5 * SR and rng.random() < (0.6 if busy else 0.2):
                    o = int(rng.choice([q for q in range(m) if q != s]))
                    put(o, max(0, t + int(rng.uniform(0.2, ln / SR - 0.8) * SR)), int(rng.uniform(0.25, 1.0) * SR))
                t += ln + int((rng.uniform(-1.2, 0.5) if busy else rng.uniform(-0.3, 1.0)) * SR)
                prev = s
        return x, y


# --- training -----------------------------------------------------------------------------


def powerset(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Class per naming of the voices (6, B, F) and the frames that count."""
    table = torch.tensor(CLASS, device=y.device)
    bit = torch.tensor([1, 2, 4], device=y.device)
    v = y.clamp_min(0).long()
    c = torch.stack([table[(v[..., list(p)] * bit).sum(-1)] for p in PERMS])
    return c.clamp_min(0), ((y >= 0).all(-1) & (c[0] >= 0)).float()


def pit_loss(lp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c, w = powerset(y)
    nll = -lp[None].expand(6, -1, -1, -1).gather(-1, c[..., None])[..., 0]
    return ((nll * w).sum(-1) / w.sum(-1).clamp_min(1)).amin(0).mean()


BITS = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]])


def counts(lp: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    ok = (y >= 0).all(-1)
    r = (y == 1) & ok[..., None]
    h = BITS.to(lp.device)[lp.argmax(-1)].bool() & ok[..., None]
    hit = torch.stack([(h[..., list(p)] & r).sum((1, 2)) for p in PERMS]).amax(0).sum()
    nr, nh = r.sum(-1), h.sum(-1)
    lo = torch.minimum(nr, nh).sum()
    return np.array([float(q) for q in (nr.sum(), (nr - nh).clamp_min(0).sum(), (nh - nr).clamp_min(0).sum(), lo - hit,
                                        ((nr > 1) & (nh > 1)).sum(), (nh > 1).sum(), (nr > 1).sum())])


def summary(c: np.ndarray) -> dict:
    p, r = c[4] / max(1, c[5]), c[4] / max(1, c[6])
    return {"err": round(float(c[1:4].sum() / c[0]), 4), "miss": round(float(c[1] / c[0]), 4),
            "fa": round(float(c[2] / c[0]), 4), "conf": round(float(c[3] / c[0]), 4),
            "ov_f1": round(float(2 * p * r / max(1e-9, p + r)), 4)}


def train(a) -> None:
    from train_cached import augment

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    n = json.loads((a.data / "windows.json").read_text())["n"]
    wav = np.memmap(a.data / "windows.i16", np.int16, "r")[: n * ROW].reshape(n, ROW)
    emb = np.load(a.data / f"teacher_{a.teacher}.npy", mmap_mode="r")
    z = np.load(a.data / "speech.npz")
    order = np.random.default_rng(1234).permutation(n)
    vi, ti = np.sort(order[:1000]), np.sort(order[1000: 1000 + a.rows])
    tr = Talks(a.data, a.teacher, dev, ti, wav, emb, z["p"], z["one"])
    va = Talks(a.data, a.teacher, dev, vi, wav, emb, z["p"], z["one"])
    ami = Meetings(a.ami, "train_") if a.ami else None
    print(f"windows {len(tr.rows)} / {len(va.rows)}, meetings {len(ami.rows) if ami else 0}", flush=True)
    aug = types.SimpleNamespace(p_babble=0.0, p_reverb=0.35, p_noise=0.5, p_band=0.15)

    sets = {}
    r, g = np.random.default_rng(5), torch.Generator(dev).manual_seed(5)
    for name, sec in (("ja", 10), ("ja4s", 4)):
        q = [va.draw(r, sec * SR, 32) for _ in range(10)]
        sets[name] = [(augment(x, g, aug), y) for x, y in q]
    if a.ami:
        for k in ("ihm", "sdm"):
            m = Meetings(a.ami, f"validation_{k}")
            sets[k] = [tuple(torch.from_numpy(v).to(dev) for v in m.draw(r, 10 * SR, 32)) for _ in range(10)]

    net = load_segmenter(a.base, a.dropout).to(dev)

    def validate() -> dict:
        net.eval()
        with torch.no_grad():
            out = {k: summary(sum(counts(net(x), y) for x, y in v)) for k, v in sets.items()}
        net.train()
        out["score"] = round(float(np.mean([out[k]["err"] for k in out])), 4)
        return out

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0)
    v = validate()
    best, hist = v["score"], [{"step": 0, **v}]
    print("valid", json.dumps(hist[-1]), flush=True)
    gen = torch.Generator(dev).manual_seed(a.seed + 1)
    t0, run = time.time(), 0.0
    k_ami = int(a.batch * a.ami_share) if ami else 0
    for step in range(1, a.steps + 1):
        sec = float(rng.choice([2.5, 5.0, 10.0], p=[0.25, 0.25, 0.5]))
        ns = int(sec * SR)
        x, y = tr.draw(rng, ns, a.batch - k_ami)
        x = augment(x, gen, aug)
        if k_ami:
            ax, ay = ami.draw(rng, ns, k_ami)
            x, y = torch.cat([x, torch.from_numpy(ax).to(dev)]), torch.cat([y, torch.from_numpy(ay).to(dev)])
        lr = a.lr * min(1.0, step / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for q in opt.param_groups:
            q["lr"] = lr
        loss = pit_loss(net(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)):
            raise SystemExit(f"step {step}: non-finite loss or gradient")
        opt.step()
        run += float(loss)
        if step % 100 == 0:
            print(f"step {step} loss {run / 100:.4f} {(time.time() - t0) / 100:.2f}s/step", flush=True)
            run, t0 = 0.0, time.time()
        if step % a.valid_every == 0 or step == a.steps:
            v = validate()
            hist.append({"step": step, **v})
            print("valid", json.dumps(hist[-1]), flush=True)
            ck = {"net": net.state_dict(), "step": step, "valid": v}
            if v["score"] < best:
                best = v["score"]
                torch.save(ck, a.out / "best.pt")
                print(f"new best {best:.4f}", flush=True)
            torch.save(ck, a.out / "last.pt")
            (a.out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
            t0 = time.time()
    print(f"done: best {best:.4f}", flush=True)


def export(a) -> None:
    import onnxruntime as ort

    s = load_segmenter(a.base).eval()
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
        s.load_state_dict(ck["net"])
        note = f"fine-tuned on Japanese talk with overlaps and AMI (step {ck['step']}); scripts/distill"
    else:
        note = "round trip"
    write_segmenter(a.base, s, a.out, note)
    x = 0.1 * np.random.default_rng(0).standard_normal((2, 160000)).astype(np.float32)
    o = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
    y = o.run(None, {o.get_inputs()[0].name: x[:, None]})[0]
    with torch.no_grad():
        err = float(np.abs(s(torch.from_numpy(x)).numpy() - y).max())
    print(f"wrote {a.out}; torch vs onnx max|diff| {err:.2e}")
    if err > 1e-3:
        raise SystemExit("export mismatch")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ami")
    p.add_argument("parquet", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", default="train_", help="train_ or validation_ihm / validation_sdm")
    p = sub.add_parser("labels")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--base", type=Path, default=BASE)
    p = sub.add_parser("train")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--teacher", default="b6", help="whose cached embeddings tell the voices apart")
    p.add_argument("--ami", type=Path)
    p.add_argument("--ami-share", type=float, default=0.35)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rows", type=int, default=30000)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--valid-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("export")
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"ami": prepare_ami, "labels": make_labels, "train": train, "export": export}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
