#!/usr/bin/env python3
"""CAM++ distillation from cached teacher embeddings, everything on the GPU.

docs/DIAR_DISTILL.md; the losses, the relative learning rate and the training-only
rotation are those of train.py. What differs:

* the teacher does not run here (cache_teacher.py ran it once per 4 s window);
* augmentation and the fbank run on the GPU, so two CPU cores are enough;
* one teacher or several: each has its own rotation, and the relational loss
  matches the mean of their centred similarity matrices.

    python scripts/distill/train_cached.py --data /content/kd --teachers b6 \\
        --sep-set .cache/eval/jvs_spk --out runs/k1 --steps 10000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, freeze_shapes, load_torch, safe_sqrt  # noqa: E402
from train import STUDENT, Rotation, centred_sim, set_train  # noqa: E402

WIN = 64000


class Fbank(torch.nn.Module):
    """common.fbank (kaldi-native-fbank, the engine's options) for a batch."""

    def __init__(self) -> None:
        super().__init__()
        n = 400
        t = torch.arange(n, dtype=torch.float64)
        self.register_buffer("win", (0.5 - 0.5 * torch.cos(2 * math.pi * t / (n - 1))).pow(0.85).float())

        def mel(f):
            return 1127.0 * torch.log(1.0 + f / 700.0)

        lo, hi = mel(torch.tensor(20.0, dtype=torch.float64)), mel(torch.tensor(SR / 2 - 400.0, dtype=torch.float64))
        d = (hi - lo) / 81
        m = mel(torch.arange(257, dtype=torch.float64) * SR / 512)[None]
        left = lo + torch.arange(80, dtype=torch.float64)[:, None] * d
        fb = torch.minimum((m - left) / d, (left + 2 * d - m) / d).clamp_min(0)
        fb[:, 256] = 0
        self.register_buffer("fb", fb.float().t())

    @torch.autocast("cuda", enabled=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = (x.shape[1] + 80) // 160
        # snip_edges=false: frame i is centred on 160 i + 80, edges mirrored
        pad = 120
        right = max(0, (t - 1) * 160 + 400 - pad - x.shape[1])
        x = torch.cat([x[:, :pad].flip(1), x, x[:, x.shape[1] - right:].flip(1)], 1) if right else \
            torch.cat([x[:, :pad].flip(1), x], 1)
        f = x.float().unfold(1, 400, 160)[:, :t]
        f = f - f.mean(-1, keepdim=True)
        f = torch.cat([f[..., :1] * (1 - 0.97), f[..., 1:] - 0.97 * f[..., :-1]], -1)
        p = torch.fft.rfft(f * self.win, n=512).abs().pow(2)
        y = torch.log((p @ self.fb).clamp_min(torch.finfo(torch.float32).eps))
        return y - y.mean(1, keepdim=True)


def _db(g: torch.Generator, n: int, lo: float, hi: float, dev) -> torch.Tensor:
    return torch.rand(n, 1, generator=g, device=dev) * (hi - lo) + lo


def mix_at(x, n, snr):
    px, pn = x.pow(2).mean(1, keepdim=True) + 1e-10, n.pow(2).mean(1, keepdim=True) + 1e-10
    return x + n * torch.sqrt(px / (pn * 10 ** (snr / 10)))


def augment(y: torch.Tensor, g: torch.Generator, a) -> torch.Tensor:
    """Another voice, reverberation, coloured noise, a telephone-like band, level."""
    b, n = y.shape
    dev = y.device

    def on(p):
        return torch.rand(b, 1, generator=g, device=dev) < p

    other = torch.roll(y, int(torch.randint(1, b, (1,), generator=g, device=dev)), 0)
    y = torch.where(on(a.p_babble), mix_at(y, other, _db(g, b, 5, 20, dev)), y)
    nf = 2 ** math.ceil(math.log2(n + SR))
    t = torch.arange(SR, device=dev) / SR
    rt = _db(g, b, 0.15, 0.8, dev)
    h = torch.randn(b, SR, generator=g, device=dev) * torch.exp(-6.9 * t / rt) * _db(g, b, 0.02, 0.12, dev)
    h[:, :32] = 0
    h[:, 0] = 1
    y = torch.where(on(a.p_reverb), torch.fft.irfft(torch.fft.rfft(y, nf) * torch.fft.rfft(h, nf), nf)[:, :n], y)
    fr = torch.fft.rfftfreq(n, 1 / SR, device=dev).clamp_min(20)
    s = torch.fft.rfft(torch.randn(b, n, generator=g, device=dev)) * (fr / 1000) ** (-_db(g, b, 0, 1.2, dev))
    y = torch.where(on(a.p_noise), mix_at(y, torch.fft.irfft(s, n), _db(g, b, 5, 25, dev)), y)
    keep = ((fr > _db(g, b, 50, 300, dev)) & (fr < _db(g, b, 3400, 7600, dev))).float()
    y = torch.where(on(a.p_band), torch.fft.irfft(torch.fft.rfft(y) * (keep + 0.003), n), y)
    peak = y.abs().amax(1, keepdim=True).clamp_min(1e-4)
    return y / peak * _db(g, b, 0.05, 0.95, dev)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--more", type=Path, action="append", default=[],
                    help="another cache_teacher.py folder, for training only (windows also in --data are left out)")
    ap.add_argument("--init", type=Path, help="start from this checkpoint's student instead of the shipped model")
    ap.add_argument("--teachers", default="b6")
    ap.add_argument("--sep-set")
    ap.add_argument("--student", type=Path, default=STUDENT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rows", type=int, default=0, help="use the first N windows only (0 = all)")
    ap.add_argument("--valid-n", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=1e-3, help="relative to each tensor's RMS (train.py)")
    ap.add_argument("--rot-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--crop-sec", default="1.0,1.5,2.0,3.0")
    ap.add_argument("--w-emb", type=float, default=1.0)
    ap.add_argument("--w-rel", type=float, default=10.0)
    ap.add_argument("--p-babble", type=float, default=0.25)
    ap.add_argument("--p-reverb", type=float, default=0.3)
    ap.add_argument("--p-noise", type=float, default=0.4)
    ap.add_argument("--p-band", type=float, default=0.15)
    ap.add_argument("--train-bn", dest="freeze_bn", action="store_false")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast for the student")
    ap.add_argument("--valid-every", type=int, default=500)
    ap.add_argument("--max-minutes", type=float, default=0, help="save and stop after this long (0 = no limit)")
    ap.add_argument("--max-bad-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    names = a.teachers.split(",")

    def folder(d: Path):
        n = json.loads((d / "windows.json").read_text())["n"]
        for k in names:
            n = min(n, int((d / f"teacher_{k}.done").read_text()))
        return np.memmap(d / "windows.i16", np.int16, "r")[: n * WIN].reshape(n, WIN), \
            {k: np.load(d / f"teacher_{k}.npy", mmap_mode="r")[:n] for k in names}

    parts = [folder(d) for d in [a.data, *a.more]]
    if a.rows:
        parts[0] = parts[0][0][: a.rows], {k: v[: a.rows] for k, v in parts[0][1].items()}
    wavs, n = [w for w, _ in parts], len(parts[0][0])
    first = np.cumsum([0] + [len(w) for w in wavs])
    tgt = {k: torch.from_numpy(np.concatenate([t[k] for _, t in parts])).to(dev) for k in names}

    def read(idx: np.ndarray) -> np.ndarray:
        x = np.empty((len(idx), WIN), np.float32)
        for w, lo, hi in zip(wavs, first[:-1], first[1:]):
            m = np.where((idx >= lo) & (idx < hi))[0]
            if len(m):
                x[m] = w[idx[m] - lo]
        return x / 32768

    order = np.random.default_rng(1234).permutation(n)
    vi, ti = np.sort(order[: a.valid_n]), order[a.valid_n:]
    seen = {w.tobytes() for w in wavs[0][:, 30000:30400]} if a.more else set()
    for w, lo in zip(wavs[1:], first[1:]):
        new = [i for i, q in enumerate(w[:, 30000:30400]) if q.tobytes() not in seen]
        print(f"{len(new)} of {len(w)} windows are new", flush=True)
        ti = np.concatenate([ti, lo + np.array(new, dtype=np.int64)])
    fb = Fbank().to(dev)
    student = load_torch(a.student).to(dev)
    if a.init:
        student.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["student"])
    print(f"train {len(ti)} windows, valid {len(vi)}, teachers {names}, safe sqrt {safe_sqrt(student)}, {dev}", flush=True)
    set_train(student, a.freeze_bn)
    amp = a.amp and dev.type == "cuda"

    def load(idx) -> torch.Tensor:
        return torch.from_numpy(read(np.sort(idx))).to(dev, non_blocking=True)

    fast: dict = {}

    def stu(x):
        f = fb(x)
        if f.shape not in fast:
            fast[f.shape] = freeze_shapes(student, f)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            return fast[f.shape](f).float()

    def middle(x, sec):
        c = int(sec * SR)
        return x[:, (WIN - c) // 2: (WIN - c) // 2 + c]

    rots = torch.nn.ModuleDict()
    student.eval()
    with torch.no_grad():
        idx = np.sort(ti[:2048])
        s0 = torch.cat([F.normalize(stu(middle(load(idx[i: i + 64]), 2.0)), dim=-1) for i in range(0, len(idx), 64)]).double()
        for k in names:
            t = tgt[k][torch.from_numpy(idx).to(dev)].double()
            u, _, vt = torch.linalg.svd(s0.t() @ t, full_matrices=False)
            r = (u @ vt).float()
            print(f"{k}: cos {F.cosine_similarity(s0.float() @ r, t.float()).mean():.3f} after Procrustes", flush=True)
            rots[k] = Rotation(r.cpu()).to(dev)
    set_train(student, a.freeze_bn)

    groups = [{"params": [p], "scale": max(float(p.detach().pow(2).mean().sqrt()), 1e-6)}
              for p in student.parameters() if p.requires_grad]
    groups.append({"params": list(rots.parameters()), "scale": a.rot_lr / a.lr})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.0)

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        q = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * q)))

    sep_items, cache = None, {}
    if a.sep_set:
        import evaluate as ev

        sep_items = ev.load_set(a.sep_set)

    def validate() -> dict:
        student.eval()
        out = {}
        g = torch.Generator(dev).manual_seed(7)
        with torch.no_grad():
            tsim = sum(centred_sim(tgt[k][torch.from_numpy(vi).to(dev)]) for k in names) / len(names)
            off = ~torch.eye(len(vi), dtype=torch.bool, device=dev)
            for sec in (1.0, 1.5, 3.0):
                for noisy in (False, True):
                    e = []
                    for i in range(0, len(vi), 100):
                        x = middle(load(vi[i: i + 100]), sec)
                        e.append(stu(augment(x, g, a) if noisy else x))
                    c = torch.corrcoef(torch.stack([centred_sim(torch.cat(e))[off], tsim[off]]))[0, 1]
                    out[f"corr_{sec:g}s{'_aug' if noisy else ''}"] = round(float(c), 4)
        if sep_items:  # evaluate.py's measure, in batches (every piece has the same length)
            from common import read_audio

            spk = [q for _, q in sep_items]
            for sec in (1.5, 1.0):
                if sec not in cache:
                    ps = [ev.pieces(read_audio(f), sec) for f, _ in sep_items]
                    cache[sec] = torch.from_numpy(np.stack([np.pad(p, (0, int(sec * SR) - len(p)), mode="wrap") for p in ps]))
                with torch.no_grad():
                    e = torch.cat([stu(q.to(dev)) for q in cache[sec].split(100)]).cpu().numpy()
                v = ev.separability(e, spk, ev.meetings(spk, 200))
                out[f"sep_{sec:g}s"], out[f"sepfix_{sec:g}s"] = round(v["oracle"], 4), round(v["fixed"], 4)
        set_train(student, a.freeze_bn)
        return out

    def score(v):  # agreement with the teacher on unseen voices, short pieces first
        return (v["corr_1s"] + v["corr_1.5s"] + v["corr_1.5s_aug"]) / 3

    step, best, hist = 0, -1.0, []
    last = a.out / "last.pt"
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    if a.resume and last.is_file():
        ck = torch.load(last, map_location=dev, weights_only=True)
        student.load_state_dict(ck["student"])
        rots.load_state_dict(ck["rots"])
        opt.load_state_dict(ck["opt"])
        step, best, hist = ck["step"], ck["best"], ck["hist"]
        rng = np.random.default_rng(a.seed + step)
        torch.manual_seed(a.seed + step)
        print(f"resumed at step {step}, best {best:.4f}", flush=True)

    def save(p):
        torch.save({"student": student.state_dict(), "rots": rots.state_dict(), "opt": opt.state_dict(),
                    "step": step, "best": best, "hist": hist}, p.with_suffix(".tmp"))
        p.with_suffix(".tmp").replace(p)

    if step == 0:
        v = {"step": 0, **validate()}
        hist.append(v)
        best = score(v)
        print("valid", json.dumps(v), flush=True)
    gen = torch.Generator(dev).manual_seed(a.seed + 1 + step)
    crops = [float(c) for c in a.crop_sec.split(",")]
    from concurrent.futures import ThreadPoolExecutor

    ex = ThreadPoolExecutor(1)

    def draw():
        idx = np.sort(rng.choice(ti, a.batch, replace=False))
        return idx, read(idx)

    nxt = ex.submit(draw)
    t0 = start = time.time()
    run, bad, nrun = np.zeros(2), 0, 0
    while step < a.steps:
        idx, x = nxt.result()
        nxt = ex.submit(draw)
        x = torch.from_numpy(x).to(dev)
        c = int(rng.choice(crops) * SR)
        off = torch.randint(0, WIN - c + 1, (len(x), 1), generator=gen, device=dev)
        y = augment(torch.gather(x, 1, off + torch.arange(c, device=dev)[None]), gen, a)
        for q in opt.param_groups:
            q["lr"] = lr_at(step) * q["scale"]
        s = stu(y)
        ii = torch.from_numpy(idx).to(dev)
        t = {k: tgt[k][ii] for k in names}
        emb = sum((1 - F.cosine_similarity(rots[k](s), t[k])).mean() for k in names) / len(names)
        rel = F.mse_loss(centred_sim(s), sum(centred_sim(t[k]) for k in names) / len(names))
        loss = a.w_emb * emb + a.w_rel * rel
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_([*student.parameters(), *rots.parameters()], 5.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)):
            bad += 1
            print(f"step {step}: non-finite loss or gradient, skipped", flush=True)
            opt.zero_grad(set_to_none=True)
            scaler.update()
            if bad >= a.max_bad_steps:
                raise SystemExit(f"{bad} unusable steps in a row; last good checkpoint: {last}")
            continue
        bad = 0
        scaler.step(opt)
        scaler.update()
        step += 1
        nrun += 1
        run += [float(emb), float(rel)]
        if step % 100 == 0:
            print(f"step {step} lr {lr_at(step):.2e} emb {run[0] / nrun:.4f} rel {run[1] / nrun:.5f} "
                  f"{(time.time() - t0) / nrun:.2f}s/step", flush=True)
            run[:], nrun, t0 = 0, 0, time.time()
        stop = a.max_minutes and time.time() - start > a.max_minutes * 60
        if step % a.valid_every == 0 or step == a.steps or stop:
            v = {"step": step, **validate()}
            hist.append(v)
            print("valid", json.dumps(v), flush=True)
            if score(v) > best:
                best = score(v)
                save(a.out / "best.pt")
                print(f"new best {best:.4f}", flush=True)
            save(last)
            (a.out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
            t0 = time.time()
        if stop:
            break
    print(f"done: step {step}, best {best:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
