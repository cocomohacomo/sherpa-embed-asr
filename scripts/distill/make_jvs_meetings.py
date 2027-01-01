#!/usr/bin/env python3
"""Development meetings from JVS, so that JVNV stays the untouched final test.

    dev         25 meetings of 2-4 voices, plain reading
    jvs_mono    20 recordings of one voice, plain reading
    style_mono  16 recordings of one voice that changes its tone (falsetto, free sentences)
    style_meet  16 meetings of 3 such voices

One voice must stay one speaker when its tone changes: JVNV's acted speech asks
for that, and plain reading does not show it. Every set draws its own speakers;
the meetings are laid out by scripts/make_ja_meeting_jvnv.py.

    python scripts/prepare_jvs_spk.py --max-speakers 100 --per-speaker 12   # fetches jvs_ver1.zip
    python scripts/distill/make_jvs_meetings.py --zip .cache/eval/jvs_raw/jvs_ver1.zip
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
import wave
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))
from sherpa_embed_asr.audio_io import resample_linear, write_wav  # noqa: E402

PLAIN = (("parallel100", 12),)
STYLE = (("parallel100", 9), ("nonpara30", 4), ("falset10", 4))
# name, meetings, voices of meeting g, turns, clips per voice
SETS = (("dev", 25, lambda g: 2 + g % 3, 18, PLAIN), ("jvs_mono", 20, lambda g: 1, 12, PLAIN),
        ("style_mono", 16, lambda g: 1, 14, STYLE), ("style_meet", 16, lambda g: 3, 20, STYLE))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=REPO / ".cache" / "eval")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--voices", default="", help="only these voices, e.g. 51-100 (jvs051 to jvs100)")
    ap.add_argument("--hold", type=int, default=0,
                    help="keep this many read clips per voice out of the meetings, in <out>/enroll/<voice>/")
    a = ap.parse_args()
    z = zipfile.ZipFile(a.zip)
    files: dict[tuple[str, str], list[str]] = {}
    for n in sorted(z.namelist()):
        q = n.split("/")
        if n.endswith(".wav") and len(q) == 5:  # jvs_ver1/jvs001/parallel100/wav24kHz16bit/x.wav
            files.setdefault((q[1], q[2]), []).append(n)
    names = sorted({s for s, _ in files})
    if a.voices:
        lo, hi = (int(v) for v in a.voices.split("-"))
        names = [s for s in names if lo <= int(s[3:]) <= hi]
    rng = np.random.default_rng(a.seed)
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)

        def copy(n: str, p: Path) -> None:
            p.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(io.BytesIO(z.read(n))) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
                write_wav(p, resample_linear(x, w.getframerate(), 16000), 16000)

        if a.hold:
            pick = np.random.default_rng(a.seed + 1)  # its own: the meetings' draw stays the same without --hold
            for s in names:
                fs = files[(s, "parallel100")]
                held = {str(n) for n in pick.choice(fs, a.hold, replace=False)}
                for n in sorted(held):
                    copy(n, a.out / "enroll" / s / Path(n).name)
                files[(s, "parallel100")] = [n for n in fs if n not in held]

        def clips(s: str, parts) -> list[dict]:
            out = []
            for sub, k in parts:
                fs = files.get((s, sub), [])
                for n in rng.choice(fs, min(k, len(fs)), replace=False) if fs else ():
                    p = t / s / f"{sub}_{Path(n).name}"
                    if not p.is_file():
                        copy(n, p)
                    out.append({"wav": str(p), "spk": s, "text": ""})
            return out

        for name, n, voices, turns, parts in SETS:
            dst = a.out / name
            dst.mkdir(parents=True, exist_ok=True)
            order = [str(s) for s in rng.permutation(names)]
            for g in range(n):
                k = voices(g)
                who = [order[(g * 4 + i) % len(order)] for i in range(k)]
                (t / "man.json").write_text(json.dumps([c for s in who for c in clips(s, parts)]))
                subprocess.run([sys.executable, str(REPO / "scripts" / "make_ja_meeting_jvnv.py"),
                                "--manifest", str(t / "man.json"), "--out-dir", str(t / "m"), "--files", "1",
                                "--turns", str(turns), "--speakers", str(k), "--seed", str(g)],
                               check=True, stdout=subprocess.DEVNULL)
                for x in ("wav", "rttm", "json"):
                    b = (t / "m" / f"meet00.{x}").read_bytes()
                    (dst / f"meet{g:02d}.{x}").write_bytes(b.replace(b"meet00", b"meet%02d" % g) if x == "rttm" else b)
            print(f"{name}: {n} recordings", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
