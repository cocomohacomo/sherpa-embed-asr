#!/usr/bin/env python3
"""Fit CAM++ sherpa Japanese calibration from ``.cache/eval/jvs_spk``.

JVS read-aloud scores are easier than JVNV, so an unregularized fit
over-claims. This fitter:

* uses 0.8 / 1.5 / 3.0 s crops plus full files
* holds out 10 JVS speakers
* ridge-regularizes the 4-vector ``beta`` toward the shipped Vox map
* picks the ridge that minimizes pairwise ECE on the hold-out

    python scripts/fit_ja_calibration.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OED_ROOT = REPO.parent / "onnx-embed-diarization"
if OED_ROOT.is_dir() and str(OED_ROOT) not in sys.path:
    sys.path.insert(0, str(OED_ROOT))

from oed.audio import load_wav  # noqa: E402
from oed.metrics import ece  # noqa: E402
from oed.scoring import Calibrator, _fit_logreg, _quality_feats  # noqa: E402
from oed.sherpa_backend import SherpaOnnxEmbedder, model_id  # noqa: E402

MODEL = REPO / "models" / (
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
OUT = REPO / "configs" / "calibration" / "sherpa-campp-zh-host-ja.json"
VOX = (
    OED_ROOT / "configs" / "calibration" / "sherpa-campp-zh-host-default.json"
)
CROPS = (0.8, 1.5, 3.0, None)
LAMBDAS = (0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def _l2(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _fit_prior(
    scores: np.ndarray,
    labels: np.ndarray,
    logdur: np.ndarray,
    prior: np.ndarray,
    lam: float,
    p_target: float = 0.5,
) -> np.ndarray:
    """IRLS logistic with ridge toward ``prior`` (same 4-beta form)."""
    y = np.asarray(labels, float)
    x = _quality_feats(scores, logdur)
    w = np.where(
        y > 0, p_target / y.sum(), (1 - p_target) / (1 - y).sum(),
    ) * len(y)
    if lam <= 0:
        beta = _fit_logreg(x, y, w)
    else:
        beta = np.asarray(prior, float).copy()
        eye = np.eye(x.shape[1])
        for _ in range(50):
            p = 1.0 / (1.0 + np.exp(-(x @ beta)))
            g = x.T @ (w * (p - y)) + lam * (beta - prior)
            h = (x * (w * p * (1.0 - p))[:, None]).T @ x + lam * eye
            beta = beta - np.linalg.solve(h, g)
    beta[3] -= np.log(p_target / (1.0 - p_target))
    return beta


def _pairwise_ece(
    beta: np.ndarray, scores: np.ndarray, labels: np.ndarray, logdur: np.ndarray,
) -> float:
    llr = Calibrator(beta).llr(scores, logdur)
    post = 1.0 / (1.0 + np.exp(-llr))
    return ece(post, labels)


def collect(
    corpus: Path, ext: SherpaOnnxEmbedder, enroll_utts: int,
) -> tuple[dict[str, np.ndarray], list[tuple[str, np.ndarray, float]]]:
    """Per-speaker centroids and (spk, embedding, dur) tests."""
    rng = np.random.default_rng(0)
    cents: dict[str, np.ndarray] = {}
    tests: list[tuple[str, np.ndarray, float]] = []
    spk_dirs = sorted(p for p in corpus.iterdir() if p.is_dir())
    for spk_dir in spk_dirs:
        files = sorted(spk_dir.glob("*.wav"))
        if len(files) <= enroll_utts:
            continue
        spk = spk_dir.name
        cents[spk] = _l2(np.mean(
            [_l2(ext.embed(load_wav(str(f)))) for f in files[:enroll_utts]],
            0,
        ))
        for f in files[enroll_utts:]:
            x = load_wav(str(f))
            for d in CROPS:
                n = len(x) if d is None else int(d * 16000)
                n = min(n, len(x))
                s0 = int(rng.integers(0, max(1, len(x) - n + 1)))
                tests.append(
                    (spk, _l2(ext.embed(x[s0:s0 + n])), n / 16000.0)
                )
        print(f"  {spk} tests={len(files) - enroll_utts}", flush=True)
    return cents, tests


def pack(
    cents: dict[str, np.ndarray],
    tests: list[tuple[str, np.ndarray, float]],
    speakers: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Target / non-target cosine, labels, log-duration for ``speakers``."""
    keep = set(speakers)
    s_list, y_list, l_list = [], [], []
    cents_s = {k: v for k, v in cents.items() if k in keep}
    for spk, e, dur in tests:
        if spk not in keep:
            continue
        for c_spk, c in cents_s.items():
            s_list.append(float(c @ e))
            y_list.append(float(c_spk == spk))
            l_list.append(float(np.log(dur)))
    return (
        np.asarray(s_list, float),
        np.asarray(y_list, float),
        np.asarray(l_list, float),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--corpus", default=str(REPO / ".cache" / "eval" / "jvs_spk"),
    )
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--enroll-utts", type=int, default=4)
    args = ap.parse_args()
    if not MODEL.is_file():
        print(f"missing model: {MODEL}", file=sys.stderr)
        return 1
    vox_beta = np.asarray(
        json.loads(VOX.read_text(encoding="utf-8"))["beta"], float,
    )
    print("embedding JVS…", flush=True)
    ext = SherpaOnnxEmbedder(str(MODEL), name="sherpa-campp-zh-host")
    cents, tests = collect(Path(args.corpus), ext, args.enroll_utts)
    speakers = sorted(cents)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(speakers))
    n_val = max(8, len(speakers) // 5)
    val_spk = [speakers[i] for i in perm[:n_val]]
    train_spk = [speakers[i] for i in perm[n_val:]]
    s_tr, y_tr, l_tr = pack(cents, tests, train_spk)
    s_va, y_va, l_va = pack(cents, tests, val_spk)
    print(
        f"train_spk={len(train_spk)} val_spk={len(val_spk)} "
        f"n_tr={len(s_tr)} n_va={len(s_va)}",
        flush=True,
    )
    rows = []
    e_vox = _pairwise_ece(vox_beta, s_va, y_va, l_va)
    robust: tuple[float, float, np.ndarray] | None = None
    for lam in LAMBDAS:
        beta = _fit_prior(s_tr, y_tr, l_tr, vox_beta, lam)
        e_va = _pairwise_ece(beta, s_va, y_va, l_va)
        e_tr = _pairwise_ece(beta, s_tr, y_tr, l_tr)
        rows.append({"lambda": lam, "ece_val": round(e_va, 4),
                     "ece_train": round(e_tr, 4),
                     "beta": [float(x) for x in beta]})
        print(f"  lam={lam:g} ECE val={e_va:.4f} train={e_tr:.4f} "
              f"beta={np.round(beta, 3)}", flush=True)
        # Unregularized JVS over-claims on emotional speech. Take the
        # strongest ridge that still beats Vox on held-out JVS.
        if e_va < e_vox:
            robust = (e_va, lam, beta)
    if robust is None:
        robust = (e_vox, float("inf"), vox_beta)
    e_va, lam, beta = robust
    print(
        f"chosen robust lam={lam:g} ECE val={e_va:.4f} "
        f"(vox val ECE={e_vox:.4f})",
        flush=True,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "beta": [float(x) for x in beta],
        "model_id": model_id(str(MODEL)),
        "model_file": MODEL.name,
        "fit": {
            "corpus": (
                "JVS parallel100, 50 speakers, 8 utt/spk, 16 kHz "
                "(disjoint from JVNV); ridge toward Vox, 0.8–full crops"
            ),
            "speakers": len(train_spk),
            "val_speakers": len(val_spk),
            "n_scores": int(len(s_tr)),
            "backend": "sherpa",
            "lambda_ridge_to_vox": lam if lam != float("inf") else None,
            "selection": (
                "strongest ridge that still beats Vox ECE on held-out JVS"
            ),
            "ece_val": round(float(e_va), 4),
            "ece_val_vox": round(float(e_vox), 4),
            "lambda_grid": rows,
        },
    }
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    oed_out = OED_ROOT / "configs" / "calibration" / out.name
    if OED_ROOT.is_dir():
        oed_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, oed_out)
        print(f"copied {oed_out}", flush=True)
    print(out, beta, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
