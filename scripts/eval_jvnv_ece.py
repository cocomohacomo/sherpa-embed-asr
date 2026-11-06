#!/usr/bin/env python3
"""JVNV identification ECE / Cllr / strict error: Vox vs JA calibration.

Protocol matches onnx-embed-diarization/scripts/eval_jvnv.py (open-set,
3 enrolled + 1 unknown rotated, enroll >=20 s of one regular emotion,
tests = the other emotions). Host CAM++ + sherpa-onnx extractor only.

    python scripts/eval_jvnv_ece.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OED_ROOT = REPO.parent / "onnx-embed-diarization"
if OED_ROOT.is_dir() and str(OED_ROOT) not in sys.path:
    sys.path.insert(0, str(OED_ROOT))
sys.path.insert(0, str(REPO / "python"))

from oed.audio import load_wav  # noqa: E402
from oed.metrics import cllr, ece  # noqa: E402
from oed.profiles import ProfileStore, QualityGate  # noqa: E402
from oed.scoring import Calibrator, DecisionPolicy, decide, posteriors  # noqa: E402
from oed.sherpa_backend import SherpaOnnxEmbedder  # noqa: E402

TAG = "sherpa-campp-zh-host"
MODEL = REPO / "models" / (
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
VOX_CAL = (
    OED_ROOT / "configs" / "calibration" / "sherpa-campp-zh-host-default.json"
)
JA_CAL = REPO / "configs" / "calibration" / "sherpa-campp-zh-host-ja.json"
MANIFEST = REPO / ".cache" / "eval" / "jvnv" / "manifest.json"
EMB_CACHE = REPO / ".cache" / "eval" / "emb" / "jvnv_sherpa_campp_zh.npz"


def _clip_path(entry: dict[str, Any], man_dir: Path) -> Path:
    wav = Path(entry["wav"])
    if wav.is_absolute() and wav.is_file():
        return wav
    for cand in (man_dir / wav, man_dir / "clips" / wav.name, wav):
        if cand.is_file():
            return cand
    raise FileNotFoundError(entry["wav"])


def load_index(manifest: Path) -> list[dict[str, Any]]:
    """Map host JVNV manifest rows to eval_jvnv index fields."""
    man_dir = manifest.parent
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    idx: list[dict[str, Any]] = []
    for row in rows:
        if not row.get("ok", True):
            continue
        key = str(row.get("key") or "")
        parts = key.split("_")
        style = parts[0] if parts else "unknown"
        session = parts[1] if len(parts) > 1 else "regular"
        idx.append(
            {
                "path": str(_clip_path(row, man_dir)),
                "speaker": str(row["spk"]),
                "style": style,
                "session": session,
            }
        )
    return idx


def l2(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalize."""
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def embeddings(idx: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Embed full / 3.0 s / 1.5 s crops; cache on disk."""
    if EMB_CACHE.is_file():
        z = np.load(EMB_CACHE)
        return {k: z[k] for k in z.files}
    if not MODEL.is_file():
        raise FileNotFoundError(MODEL)
    ext = SherpaOnnxEmbedder(str(MODEL), name=TAG)
    rng = np.random.default_rng(0)
    full, c15, c30, dur = [], [], [], []
    for i, row in enumerate(idx):
        x = load_wav(row["path"])
        full.append(ext.embed(x))
        dur.append(len(x) / 16000.0)
        for d, bucket in ((1.5, c15), (3.0, c30)):
            n = int(d * 16000)
            s0 = int(rng.integers(0, max(1, len(x) - n)))
            bucket.append(ext.embed(x[s0 : s0 + n]))
        if (i + 1) % 20 == 0:
            print(f"  embed {i + 1}/{len(idx)}", flush=True)
    out = {
        "full": np.stack(full),
        "1.5": np.stack(c15),
        "3.0": np.stack(c30),
        "dur": np.asarray(dur, np.float64),
    }
    EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EMB_CACHE, **out)
    return out


def run_id(
    idx: list[dict[str, Any]],
    emb: dict[str, np.ndarray],
    cal_path: Path,
) -> dict[str, dict[str, float]]:
    """Open-set identification with one calibration JSON."""
    cal = Calibrator.from_dict(json.loads(cal_path.read_text(encoding="utf-8")))
    spk = np.array([r["speaker"] for r in idx])
    sty = np.array([r["style"] for r in idx])
    ses = np.array([r["session"] for r in idx])
    speakers = sorted(set(spk))
    styles = sorted(set(sty))
    f_full = l2(emb["full"])
    agg: dict[str, dict[str, list[float]]] = {}
    keys = [
        "ece", "cllr", "strict_cov", "strict_err",
        "forced", "closed",
    ]
    for unk in speakers:
        for es in styles:
            enr = [s for s in speakers if s != unk]
            st = ProfileStore(
                main_model=TAG, gate=QualityGate(hard_min_total_sec=1.0),
            )
            for s in enr:
                cand = np.where(
                    (spk == s) & (sty == es) & (ses == "regular")
                )[0]
                sess = st.begin_enrollment(s)
                tot = 0.0
                for i in cand:
                    if tot >= 20.0:
                        break
                    sess.add_embedding(
                        {TAG: f_full[i]}, float(emb["dur"][i]),
                    )
                    tot += float(emb["dur"][i])
                if tot < 1.0:
                    break
                sess.commit()
            if len(st.profiles) < 3:
                continue
            test = np.where(sty != es)[0]
            if test.size == 0:
                continue
            truth = np.where(spk[test] == unk, "unknown", spk[test])
            for d in ("1.5", "3.0", "full"):
                ids, scores = st.score(emb[d][test], TAG)
                dur = (
                    emb["dur"][test]
                    if d == "full"
                    else np.full(len(test), float(d))
                )
                llr = cal.llr(scores, np.log(dur)[:, None])
                post = posteriors(llr, prior_unknown=0.25)
                hyp = np.array(ids + ["unknown"])
                pred = hyp[post.argmax(1)]
                conf = post.max(1)
                ok = pred == truth
                is_enr = truth != "unknown"
                r = agg.setdefault(d, {k: [] for k in keys})
                r["ece"].append(ece(conf, ok))
                r["cllr"].append(
                    cllr(
                        llr.ravel(),
                        (hyp[None, :-1] == truth[:, None]).ravel(),
                    )
                )
                r["forced"].append(float(ok.mean()))
                if is_enr.any():
                    r["closed"].append(float(np.mean(
                        np.array(ids)[scores[is_enr].argmax(1)]
                        == truth[is_enr]
                    )))
                pol = DecisionPolicy.preset("strict")
                n_dec = n_wrong = 0
                for k in range(len(test)):
                    dec = decide(
                        ids, llr[k], post[k], float(dur[k]), 30.0, pol,
                    )
                    if dec.status == "unidentifiable":
                        continue
                    n_dec += 1
                    got = (
                        dec.speaker if dec.status == "identified" else "unknown"
                    )
                    n_wrong += got != truth[k]
                r["strict_cov"].append(n_dec / len(test))
                r["strict_err"].append(n_wrong / max(n_dec, 1))
    return {
        d: {k: round(float(np.mean(v)), 4) for k, v in r.items() if v}
        for d, r in agg.items()
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--vox", default=str(VOX_CAL))
    ap.add_argument("--ja", default=str(JA_CAL))
    ap.add_argument(
        "--out",
        default=str(
            REPO / ".cache" / "eval_gate" / "ja_ece" / "jvnv_ece.json"
        ),
    )
    args = ap.parse_args()
    idx = load_index(Path(args.manifest))
    print(f"JVNV clips={len(idx)} speakers="
          f"{sorted({r['speaker'] for r in idx})}", flush=True)
    print("embedding…", flush=True)
    emb = embeddings(idx)
    out: dict[str, Any] = {"n_clips": len(idx), "model": str(MODEL)}
    for name, path in (("vox", Path(args.vox)), ("ja", Path(args.ja))):
        if not path.is_file():
            print(f"skip {name}: missing {path}", flush=True)
            continue
        print(f"id protocol with {name} ({path.name})…", flush=True)
        out[name] = {"calibration": str(path), "id": run_id(idx, emb, path)}
        print(json.dumps(out[name]["id"], indent=2), flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
