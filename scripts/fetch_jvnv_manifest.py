#!/usr/bin/env python3
"""Fetch JVNV clips (4 speakers) and pair them with transcripts (Phase 17).

Audio + speaker ids come from the datasets-server mirror
``asahi417/jvnv-emotional-speech-corpus`` (works where the HF CDN is not
reachable); transcripts from ``litagin/jvnv_corpus_v1_no_nv``
(CC BY-SA 4.0). The mirror has no utterance number, so each clip is paired
with the closest *regular* transcript of its style by ASR CER, accepted
only when CER <= 0.35 and 0.2 better than the runner-up.

    python scripts/fetch_jvnv_manifest.py --per-speaker 40
    → .cache/eval/jvnv/clips/*.wav (16 kHz) + .cache/eval/jvnv/manifest.json (wav paths relative to it)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

ROWS = "https://datasets-server.huggingface.co/rows"
MIRROR = {"dataset": "asahi417/jvnv-emotional-speech-corpus", "config": "default", "split": "test"}
TRANSCRIPT = "https://huggingface.co/datasets/litagin/jvnv_corpus_v1_no_nv/resolve/main/transcription_no_nv.csv"


def _get(url: str, tries: int = 6) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:  # noqa: BLE001 — retry transient errors
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"download failed: {url}")


def _load_24bit_48k(path: Path) -> np.ndarray:
    """JVNV wav (24-bit 48 kHz mono) → float32 16 kHz (windowed-sinc FIR)."""
    with wave.open(str(path)) as w:
        raw = w.readframes(w.getnframes())
        width = w.getsampwidth()
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        x = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(x >= 1 << 23, x - (1 << 24), x) / float(1 << 23)
    else:
        x = np.frombuffer(raw, "<i2") / 32768.0
    n = np.arange(-48, 49)
    h = np.sinc(n * 7600 / 24000) * 7600 / 24000 * np.hanning(97)
    h /= h.sum()
    return np.convolve(x, h, "same")[::3].astype(np.float32)


def _rows_from_server() -> list[dict]:
    rows = []
    for off in range(0, 1615, 100):
        d = json.loads(_get(f"{ROWS}?{urllib.parse.urlencode({**MIRROR, 'offset': off, 'length': 100})}", tries=2))
        for r in d["rows"]:
            v = r["row"]
            rows.append(dict(idx=r["row_idx"], spk=v["speaker_id"], style=v["style"], sess=v["session"], src=v["audio"][0]["src"]))
    return rows


def _rows_from_parquet(cache: Path) -> list[dict]:
    """Same rows (same order → same row_idx) from the mirror's parquet shards on huggingface.co."""
    import pyarrow.parquet as pq

    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(5):
        f = cache / f"{i}.parquet"
        if not f.exists():
            f.write_bytes(_get(f"https://huggingface.co/datasets/{MIRROR['dataset']}/resolve/main/data/test-{i:05d}-of-00005.parquet"))
        t = pq.read_table(f, columns=["speaker_id", "style", "session"]).to_pylist()
        for j, v in enumerate(t):
            rows.append(dict(idx=len(rows), spk=v["speaker_id"], style=v["style"], sess=v["session"],
                             src=(lambda f=f, j=j: pq.read_table(f, columns=["audio"]).slice(j, 1).to_pylist()[0]["audio"]["bytes"])))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / ".cache" / "eval" / "jvnv"))
    ap.add_argument("--per-speaker", type=int, default=40)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(parents=True, exist_ok=True)

    tx = {}
    for line in _get(TRANSCRIPT).decode("utf-8").splitlines():
        k, _, t = line.partition("|")
        tx[k] = t
    try:
        rows = _rows_from_server()
    except RuntimeError:
        rows = _rows_from_parquet(out / "parquet")  # datasets-server unreachable (proxy)
    rng = random.Random(args.seed)
    sel = []
    for spk in ("F1", "F2", "M1", "M2"):
        pool = [r for r in rows if r["spk"] == spk and r["sess"] == "regular" and r["style"] in ("anger", "happy", "surprise", "disgust")]
        sel += rng.sample(pool, min(args.per_speaker, len(pool)))

    def fetch(r: dict) -> Path:
        p = out / "raw" / f"{r['idx']:04d}_{r['spk']}_{r['style']}.wav"
        if not p.exists():
            p.write_bytes(r["src"]() if callable(r["src"]) else _get(r["src"]))
        return p

    with cf.ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(fetch, sel))

    from sherpa_embed_asr.cer import character_error_rate
    from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

    eng = SimulateStreamingAsr(AsrHarnessConfig.from_json(REPO / "configs/asr_default.json").resolve(REPO))
    eng.init()
    manifest = []
    for p in sorted(paths):
        idx, spk, style = p.stem.split("_")
        a = _load_24bit_48k(p)
        hyp = eng._run_asr(a)[0]  # noqa: SLF001
        cands = sorted((character_error_rate(t, hyp), k) for k, t in tx.items() if k.startswith(style + "_regular_"))
        (c1, k1), (c2, _) = cands[0], cands[1]
        wav = out / "clips" / f"{idx}_{spk}.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
        manifest.append(dict(wav=wav.relative_to(out).as_posix(), spk=spk, key=k1, text=tx[k1], match_cer=round(c1, 3), ok=c1 <= 0.35 and c2 - c1 >= 0.2))
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{sum(m['ok'] for m in manifest)}/{len(manifest)} clips paired → {out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
