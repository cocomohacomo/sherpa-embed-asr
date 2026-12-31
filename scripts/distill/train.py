#!/usr/bin/env python3
"""Distil ERes2NetV2 (teacher) into CAM++ (student) on Japanese speech.

docs/DIAR_DISTILL.md. Both models are the sherpa-onnx ONNX files, turned
into torch modules with onnx2torch; the student starts from the shipped
CAM++ and keeps its graph, so the result drops into the engine (host and
trunk paths) without code changes.

No speaker labels are needed: the student learns to reproduce the
teacher's embedding.

* Long context -> short piece: the teacher sees a clean ``--ctx-sec``
  window; the student sees a short piece of it (``--crop-sec``, the length
  the engine embeds while a meeting runs), with augmentation. It learns to
  say from 1-2 s what the teacher says from 4 s.
* The two models embed into unrelated spaces (cos ~0 at the start), so the
  student is compared through a learnable ROTATION R (orthogonal 192x192,
  started from the Procrustes fit on a few hundred windows, training only,
  not exported). A rotation keeps every cosine, so the student itself takes
  on the teacher's geometry, without first having to turn its whole space
  (matching directly wrecked the shipped geometry in the first steps).
* Losses (weights ``--w-ctx/--w-crop/--w-rel``):
    ctx   1 - cos(R student(piece+aug), teacher(window))
    crop  1 - cos(R student(piece+aug), teacher(piece))
    rel   MSE between the batch similarity matrices after subtracting the
          batch mean (the engine subtracts the meeting mean before it
          compares speakers, so the geometry after centring is what counts)
* Augmentation (student input only): another utterance under it at
  ``--babble-snr`` dB (overlap / background talk), synthetic reverberation,
  additive noise from ``--noise-dir`` (or brown / white noise).

Checkpoints every ``--save-every`` steps (``--resume`` continues); the
validation (speaker separability on a labelled set, scripts/distill/
evaluate.py) picks ``best.pt``. Export with scripts/distill/export.py.

    python scripts/distill/train.py --train train.jsonl --valid valid.jsonl \\
        --sep-set .cache/eval/jvs_spk --out runs/d1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SR, fbank, load_torch, read_audio, safe_sqrt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
STUDENT = REPO / "models" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"


# ---------------------------------------------------------------- data

def read_manifest(path: Path, min_sec: float) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if float(r.get("dur", 1e9)) >= min_sec:
                    rows.append(r)
    if not rows:
        raise SystemExit(f"{path}: no utterance >= {min_sec} s")
    return rows


def rir(rng: np.random.Generator) -> np.ndarray:
    """Exponentially decaying noise, RT60 0.2-0.8 s, direct path first."""
    rt60 = rng.uniform(0.2, 0.8)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    h[: int(0.002 * SR)] = 0.0
    h[0] = 1.0
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


def mix_at(x: np.ndarray, n: np.ndarray, snr_db: float) -> np.ndarray:
    px = np.mean(x ** 2) + 1e-10
    pn = np.mean(n ** 2) + 1e-10
    return x + n * np.sqrt(px / (pn * 10 ** (snr_db / 10)))


class Windows(torch.utils.data.Dataset):
    """One clean ``ctx_sec`` window per utterance (random position)."""

    def __init__(self, rows: list[dict], ctx_sec: float, seed: int = 0) -> None:
        self.rows = rows
        self.n = int(ctx_sec * SR)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> np.ndarray:
        x = read_audio(self.rows[i]["path"])
        if len(x) < self.n:
            x = np.pad(x, (0, self.n - len(x)), mode="wrap")
        for _ in range(4):  # avoid (near) silent windows: no voice to learn from
            a = random.randint(0, len(x) - self.n)
            w = x[a: a + self.n]
            if np.sqrt(np.mean(w ** 2)) > 3e-3:
                break
        x = w
        peak = np.max(np.abs(x)) + 1e-6
        return (x / peak * min(peak, 0.9)).astype(np.float32)


class Collate:
    """Pick one piece length per batch, cut pieces, augment, compute fbank."""

    def __init__(self, args, noise_files: list[str]) -> None:
        self.a = args
        self.noise = noise_files
        self.crops = [float(v) for v in args.crop_sec.split(",")]

    def __call__(self, batch: list[np.ndarray]):
        a = self.a
        rng = np.random.default_rng(random.getrandbits(32))
        crop = int(rng.choice(self.crops) * SR)
        ctx_f, crop_f, aug_f = [], [], []
        for i, x in enumerate(batch):
            s = int(rng.integers(0, len(x) - crop + 1))
            piece = x[s: s + crop]
            y = piece.copy()
            if rng.random() < a.p_babble and len(batch) > 1:
                other = batch[(i + int(rng.integers(1, len(batch)))) % len(batch)]
                o = int(rng.integers(0, len(other) - crop + 1))
                y = mix_at(y, other[o: o + crop], rng.uniform(*a.babble_snr))
            if rng.random() < a.p_reverb:
                y = np.convolve(y, rir(rng))[: len(y)].astype(np.float32)
            if rng.random() < a.p_noise:
                if self.noise:
                    nz = read_audio(self.noise[int(rng.integers(len(self.noise)))])
                    if len(nz) < crop:
                        nz = np.pad(nz, (0, crop - len(nz)), mode="wrap")
                    o = int(rng.integers(0, len(nz) - crop + 1))
                    nz = nz[o: o + crop]
                else:
                    nz = rng.standard_normal(crop).astype(np.float32)
                    if rng.random() < 0.5:
                        nz = np.cumsum(nz)
                        nz -= np.linspace(nz[0], nz[-1], crop)
                y = mix_at(y, nz, rng.uniform(*a.noise_snr))
            y = np.clip(y * rng.uniform(0.3, 1.0), -1.0, 1.0).astype(np.float32)
            ctx_f.append(fbank(x))
            crop_f.append(fbank(piece))
            aug_f.append(fbank(y))
        return (torch.from_numpy(np.stack(ctx_f)), torch.from_numpy(np.stack(crop_f)),
                torch.from_numpy(np.stack(aug_f)))


# ---------------------------------------------------------------- losses

def procrustes(student, teacher, loader, device, n: int, amp: bool) -> torch.Tensor:
    """R (192x192, orthogonal) minimising |S R - T| over ~n windows."""
    ss, tt = [], []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        for ctx, crop, _ in loader:
            ss.append(F.normalize(student(crop.to(device)).float(), dim=-1).cpu())
            tt.append(F.normalize(teacher(ctx.to(device)).float(), dim=-1).cpu())
            if sum(len(x) for x in ss) >= n:
                break
    s, t = torch.cat(ss).double(), torch.cat(tt).double()
    u, _, vt = torch.linalg.svd(s.t() @ t)
    r = (u @ vt).float()
    before = F.cosine_similarity(s, t).mean().item()
    after = F.cosine_similarity(s.float() @ r, t.float()).mean().item()
    print(f"procrustes on {len(s)} windows: cos(student, teacher) {before:.3f} -> {after:.3f}", flush=True)
    return r


class Rotation(torch.nn.Module):
    def __init__(self, r: torch.Tensor) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(r.shape[0], r.shape[1], bias=False)
        torch.nn.utils.parametrizations.orthogonal(self.lin)
        with torch.no_grad():
            self.lin.weight = r.t().contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


def centred_sim(e: torch.Tensor) -> torch.Tensor:
    e = F.normalize(e, dim=-1)
    e = F.normalize(e - e.mean(dim=0, keepdim=True), dim=-1)
    return e @ e.t()


def losses(s: torch.Tensor, t_ctx: torch.Tensor, t_crop: torch.Tensor) -> dict:
    s = s.float()
    out = {
        "ctx": (1 - F.cosine_similarity(s, t_ctx.float(), dim=-1)).mean(),
        "crop": (1 - F.cosine_similarity(s, t_crop.float(), dim=-1)).mean(),
    }
    out["rel"] = F.mse_loss(centred_sim(s), centred_sim(t_ctx.float()))
    return out


# ---------------------------------------------------------------- validation

def set_train(student, freeze_bn: bool) -> None:
    student.train()
    if freeze_bn:  # keep the shipped BatchNorm statistics; scale/shift still learn
        for m in student.modules():
            # OnnxBatchNorm: onnx2torch's functional form (affine-free BatchNorm)
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) or type(m).__name__ == "OnnxBatchNorm":
                m.eval()


def validate(student, teacher, args, device, valid_rows, sep_items, cache, rot=None) -> dict:
    import evaluate as ev

    student.eval()
    out: dict = {}
    if valid_rows:
        rng = random.Random(0)
        cos = []
        crop = int(1.5 * SR)
        for r in valid_rows[: args.valid_n]:
            x = read_audio(r["path"])[: int(args.ctx_sec * SR)]
            if len(x) < crop:
                continue
            s0 = rng.randint(0, len(x) - crop)
            with torch.no_grad():
                t = teacher(torch.from_numpy(fbank(x))[None].to(device))
                s = student(torch.from_numpy(fbank(x[s0: s0 + crop]))[None].to(device))
                if rot is not None:
                    s = rot(s.float())
            cos.append(float(F.cosine_similarity(s, t).item()))
        out["teacher_cos_1.5s"] = float(np.mean(cos)) if cos else float("nan")
    if sep_items:
        def embed(x: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return student(torch.from_numpy(fbank(x))[None].to(device))[0].float().cpu().numpy()

        r = ev.evaluate(embed, sep_items, (0.0, 1.5, 1.0), args.sep_meetings, cache)
        out.update({f"sep_{k}": v["oracle"] for k, v in r.items()})
        out.update({f"sepfix_{k}": v["fixed"] for k, v in r.items()})
    set_train(student, args.freeze_bn)
    return out


def score(v: dict) -> float:
    """Model selection: separability on short pieces first (the live case)."""
    keys = ["sep_1.5s", "sep_1s", "sep_full"]
    if all(k in v for k in keys):
        return 0.5 * v["sep_1.5s"] + 0.3 * v["sep_1s"] + 0.2 * v["sep_full"]
    return v.get("teacher_cos_1.5s", 0.0)


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, required=True, help="jsonl {path, dur} (make_manifest.py)")
    ap.add_argument("--valid", type=Path, help="jsonl held out from training")
    ap.add_argument("--sep-set", help="labelled set for model selection (JVS dir or manifest; keep JVNV for the test)")
    ap.add_argument("--teacher", type=Path, default=REPO / ".cache" / "distill" / "eres2netv2.onnx")
    ap.add_argument("--student", type=Path, default=STUDENT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4, help="relative to each tensor's RMS (see above)")
    ap.add_argument("--rot-lr", type=float, default=1e-4, help="absolute, for the training-only rotation")
    ap.add_argument("--procrustes-n", type=int, default=1024, help="windows for the initial rotation")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--ctx-sec", type=float, default=4.0)
    ap.add_argument("--crop-sec", default="1.0,1.5,2.0,3.0")
    ap.add_argument("--w-ctx", type=float, default=1.0)
    ap.add_argument("--w-crop", type=float, default=0.5)
    ap.add_argument("--w-rel", type=float, default=2.0)
    ap.add_argument("--p-babble", type=float, default=0.3)
    ap.add_argument("--babble-snr", type=float, nargs=2, default=(5.0, 20.0))
    ap.add_argument("--p-reverb", type=float, default=0.3)
    ap.add_argument("--p-noise", type=float, default=0.4)
    ap.add_argument("--noise-snr", type=float, nargs=2, default=(5.0, 25.0))
    ap.add_argument("--noise-dir", type=Path, help="wav/flac noise files (e.g. MUSAN noise); default synthetic")
    ap.add_argument("--train-bn", dest="freeze_bn", action="store_false",
                    help="let BatchNorm statistics follow the (augmented) training batches; default: keep the shipped ones")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (GPUs with tensor cores; off: fp32)")
    ap.add_argument("--max-bad-steps", type=int, default=20, help="stop after this many non-finite losses in a row")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--valid-every", type=int, default=2000)
    ap.add_argument("--valid-n", type=int, default=300)
    ap.add_argument("--sep-meetings", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    # fp16 autocast is opt-in: on the first GPU run (GTX 1060, Pascal) the loss
    # went NaN at the same step for lr 3e-4 and 1e-4 (CAM++ stats pooling takes
    # sqrt(E[x^2] - E[x]^2), which fp16 can drive negative), and Pascal's fp16
    # is slower than fp32 anyway. Use --amp on GPUs with tensor cores.
    amp = dev.type == "cuda" and a.amp

    rows = read_manifest(a.train, a.ctx_sec * 0.75)
    valid_rows = read_manifest(a.valid, 2.0) if a.valid else []
    noise = sorted(str(p) for p in a.noise_dir.rglob("*") if p.suffix.lower() in (".wav", ".flac")) if a.noise_dir else []
    sep_items = None
    if a.sep_set:
        import evaluate as ev

        sep_items = ev.load_set(a.sep_set)
    print(f"train {len(rows)} utt, valid {len(valid_rows)}, noise files {len(noise)}, "
          f"sep set {len(sep_items) if sep_items else 0} clips, device {dev}", flush=True)

    teacher = load_torch(a.teacher).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = load_torch(a.student).to(dev)
    print(f"safe sqrt in {safe_sqrt(student)} student nodes", flush=True)
    set_train(student, a.freeze_bn)
    loader = torch.utils.data.DataLoader(
        Windows(rows, a.ctx_sec, a.seed), batch_size=a.batch, shuffle=True, drop_last=True,
        num_workers=a.workers, collate_fn=Collate(a, noise), persistent_workers=a.workers > 0,
        pin_memory=dev.type == "cuda")
    rot = Rotation(torch.eye(192)).to(dev)
    # Learning rate RELATIVE to each tensor's RMS: the exported graph has
    # BatchNorm folded into the convolutions, so weight scales differ by
    # ~1000x between layers (the first TDNN layer's weights average 5e-4),
    # and one absolute Adam step size wrecks the small ones (lr 1e-4 turned
    # the 1.5 s separability 0.86 -> 0.56 within 5 steps). Per-tensor
    # lr = --lr x RMS keeps every layer's step at the same relative size.
    groups = []
    for p in student.parameters():
        if p.requires_grad:
            groups.append({"params": [p], "scale": max(float(p.detach().pow(2).mean().sqrt()), 1e-6)})
    groups.append({"params": list(rot.parameters()), "weight_decay": 0.0, "scale": a.rot_lr / a.lr})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)

    def lr_at(step: int) -> float:
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        q = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, q))))

    step, best, history = 0, -1.0, []
    last = a.out / "last.pt"
    if a.resume and last.is_file():
        ck = torch.load(last, map_location=dev, weights_only=False)
        student.load_state_dict(ck["student"])
        rot.load_state_dict(ck["rot"])
        opt.load_state_dict(ck["opt"])
        step, best, history = ck["step"], ck["best"], ck.get("history", [])
        random.setstate(ck["py_rng"])
        print(f"resumed at step {step}, best {best:.4f}", flush=True)

    def save(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"student": student.state_dict(), "rot": rot.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                    "history": history, "py_rng": random.getstate(), "args": vars(a)}, tmp)
        tmp.replace(path)

    cache: dict = {}
    if step == 0:
        student.eval()
        r = procrustes(student, teacher, loader, dev, a.procrustes_n, amp)
        with torch.no_grad():
            rot.lin.weight = r.t().contiguous().to(dev)
        set_train(student, a.freeze_bn)
    if step == 0 and (valid_rows or sep_items):
        v = validate(student, teacher, a, dev, valid_rows, sep_items, cache, rot)
        v["step"] = 0
        history.append(v)
        best = score(v)
        print("valid", json.dumps(v), flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    bad_in_row = 0
    t0, run = time.time(), {"ctx": 0.0, "crop": 0.0, "rel": 0.0, "n": 0}
    while step < a.steps:
        for ctx, crop, aug in loader:
            if step >= a.steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step) * g["scale"]
            ctx, crop, aug = ctx.to(dev, non_blocking=True), crop.to(dev, non_blocking=True), aug.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                with torch.no_grad():
                    t_ctx = teacher(ctx)
                    t_crop = teacher(crop) if a.w_crop > 0 else t_ctx
                s = student(aug)
                ls = losses(rot(s.float()), t_ctx, t_crop)
                loss = a.w_ctx * ls["ctx"] + a.w_crop * ls["crop"] + a.w_rel * ls["rel"]
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                # never step on a non-finite loss (it would spread NaN into the
                # weights); a run of them means something is wrong, stop with
                # the last good checkpoint
                bad_in_row += 1
                print(f"step {step}: non-finite loss (ctx {float(ls['ctx']):.4g} crop {float(ls['crop']):.4g} "
                      f"rel {float(ls['rel']):.4g}), batch skipped", flush=True)
                if bad_in_row >= a.max_bad_steps:
                    raise SystemExit(f"{bad_in_row} non-finite losses in a row; last good checkpoint: {last}")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(rot.parameters()), 5.0)
            if not torch.isfinite(gn):
                # with fp16 a few of these are the scaler finding its scale
                bad_in_row += 1
                print(f"step {step}: non-finite gradient, step skipped", flush=True)
                opt.zero_grad(set_to_none=True)
                scaler.update()
                if bad_in_row >= a.max_bad_steps:
                    raise SystemExit(f"{bad_in_row} unusable steps in a row; last good checkpoint: {last}")
                continue
            bad_in_row = 0
            scaler.step(opt)
            scaler.update()
            if not all(torch.isfinite(p).all() for p in student.parameters()):
                raise SystemExit(f"step {step}: non-finite weights after the update; last good checkpoint: {last}")
            step += 1
            for k in ("ctx", "crop", "rel"):
                run[k] += float(ls[k].detach())
            run["n"] += 1
            if step % 50 == 0:
                n = run["n"]
                print(f"step {step} lr {lr_at(step):.2e} ctx {run['ctx']/n:.4f} crop {run['crop']/n:.4f} "
                      f"rel {run['rel']/n:.5f} {(time.time()-t0)/n:.2f}s/step", flush=True)
                t0, run = time.time(), {"ctx": 0.0, "crop": 0.0, "rel": 0.0, "n": 0}
            if step % a.valid_every == 0 or step == a.steps:
                v = validate(student, teacher, a, dev, valid_rows, sep_items, cache, rot)
                v["step"] = step
                history.append(v)
                print("valid", json.dumps(v), flush=True)
                if score(v) > best:
                    best = score(v)
                    save(a.out / "best.pt")
                    print(f"new best {best:.4f}", flush=True)
            if step % a.save_every == 0 or step == a.steps:
                save(last)
    (a.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    if not (a.out / "best.pt").is_file():
        print("WARNING: no validation beat the starting CAM++; best.pt = the last step", flush=True)
        save(a.out / "best.pt")
    print(f"done: step {step}, best {best:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
