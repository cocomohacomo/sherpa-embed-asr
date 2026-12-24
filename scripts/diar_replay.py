#!/usr/bin/env python3
"""Speaker clustering alone, replayed on recorded voice embeddings.

``record`` runs the Python engine once per meeting and keeps what the clusterer
is given (piece times and embeddings, no audio, no text). ``replay`` labels them
again with other options: seconds per variant instead of a decode of every
meeting. For choosing clustering rules; confirm with eval_native_meeting.py
(docs/DIAR_OVERCOUNT.md).

    python scripts/diar_replay.py record --dir .cache/eval/ja_meet --out .cache/eval/replay
    python scripts/diar_replay.py replay --in .cache/eval/replay --variants "new=;t50=similarity_threshold=0.5"

conf = speech with the wrong speaker / reference speech, live labels as shown
at the time and after the end-of-meeting relabel; off = sum over the meetings
of |speakers found - speakers present|.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))


def record(wav: Path, out: Path, config: str) -> str:
    from sherpa_embed_asr.audio_io import read_wav_mono
    from sherpa_embed_asr.der_eval import parse_rttm
    from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

    dst = out / f"{wav.parent.name}__{wav.stem}.pkl"
    if dst.is_file():
        return f"{dst.name}: kept"
    cfg = AsrHarnessConfig.from_json(REPO / config).resolve(REPO)
    cfg.emit_partials = False
    cfg.parallel_workers = 1
    eng = SimulateStreamingAsr(cfg, on_event=lambda _e: None)
    eng.init()
    calls: list = []
    label = eng.diarizer.label_analyzed

    def keep(a, t0):  # noqa: ANN001, ANN202
        calls.append((t0, a.sample_rate, a.audio.size, a.spans, a.embeddings))
        return label(a, t0)

    eng.diarizer.label_analyzed = keep
    x = read_wav_mono(wav, 16000)
    for i in range(0, x.size, 1600):
        eng.push_pcm(x[i: i + 1600])
    eng.flush()
    dst.write_bytes(pickle.dumps({"set": wav.parent.name, "name": wav.stem, "ref": parse_rttm(wav.with_suffix(".rttm")),
                                  "calls": calls}))
    return f"{dst.name}: {len(calls)} utterances"


def options(text: str) -> dict:
    out = {}
    for kv in filter(None, text.split(",")):
        k, v = kv.split("=")
        out[k] = {"true": True, "false": False}.get(v, None)
        if out[k] is None:
            out[k] = float(v)
    return out


def replay(path: Path, over: dict, config: str) -> dict:
    import numpy as np

    from sherpa_embed_asr.der_eval import score_diarization
    from sherpa_embed_asr.diarization import OnlineSpeakerClusterer
    from sherpa_embed_asr.diarization.options import SegmentAnalysis
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    d = pickle.loads(path.read_bytes())
    cfg = AsrHarnessConfig.from_json(REPO / config).diarization_config()
    for k, v in over.items():
        setattr(cfg, k, type(getattr(cfg, k))(v))
    c = OnlineSpeakerClusterer(cfg)
    live = []
    for t0, sr, n, spans, embs in d["calls"]:
        an = SegmentAnalysis(np.zeros(n, np.float32), sr, spans, embs, [], None, None)
        trim, cfg.trim_silence_db = cfg.trim_silence_db, 0.0  # no audio here
        pieces = c.label_analyzed(an, t0)
        cfg.trim_silence_db = trim
        live += [(t0 + p.start / sr, t0 + p.end / sr, p.speaker) for p in pieces]
        c.maybe_live_relabel(t0 + n / sr)
    done = [(a, b, new) for a, b, _old, new in c.relabel()]
    ref = d["ref"]
    n_ref = len({s for _a, _b, s in ref})

    def score(turns: list) -> tuple[float, int]:
        s = score_diarization(ref, turns)
        return s.confusion, len({t[2] for t in turns})

    (cl, nl), (cr, nr) = score(live), score(done)
    # where the wrong seconds are: by length of the piece, after one-to-one naming by overlap
    from scipy.optimize import linear_sum_assignment

    lens = [0.0] * 8
    for off, turns in ((0, live), (4, done)):
        hs, rs = sorted({t[2] for t in turns}), sorted({t[2] for t in ref})
        ov = [(t, {r: 0.0 for r in rs}) for t in turns]
        for t, o in ov:
            for a, b, s in ref:
                o[s] += max(0.0, min(b, t[1]) - max(a, t[0]))
        M = np.zeros((len(hs), len(rs)))
        for t, o in ov:
            for s, x in o.items():
                M[hs.index(t[2]), rs.index(s)] += x
        name = {hs[i]: rs[j] for i, j in zip(*linear_sum_assignment(-M))}
        for t, o in ov:
            b = sum(t[1] - t[0] >= x for x in (1.0, 2.0, 4.0))
            lens[off + b] += sum(x for s, x in o.items() if s != name.get(t[2]))
    sec = sum(b - a for a, b, _s in ref)
    return {"set": d["set"], "name": d["name"], "sec": sec, "ref": n_ref, "cl": cl, "cr": cr, "nl": nl, "nr": nr, "lens": lens}


def _job(a: tuple) -> dict:
    return replay(*a)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("record", "replay"))
    ap.add_argument("--dir", action="append", type=Path, default=[])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--in", dest="src", type=Path)
    ap.add_argument("--config", default="configs/asr_diarization.json")
    ap.add_argument("--variants", default="new=")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--files", action="store_true", help="a line per meeting too")
    a = ap.parse_args()
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        if a.mode == "record":
            a.out.mkdir(parents=True, exist_ok=True)
            wavs = [w for d in a.dir for w in sorted(d.glob("*.wav"))]
            for line in ex.map(record, wavs, [a.out] * len(wavs), [a.config] * len(wavs)):
                print(line, flush=True)
            return 0
        files = sorted(a.src.glob("*.pkl"))
        rows = []
        for v in a.variants.split(";"):
            name, _, opts = v.partition("=")
            got = list(ex.map(_job, [(f, options(opts), a.config) for f in files]))
            rows += [(name, r) for r in got]
    names = list(dict.fromkeys(n for n, _ in rows))
    sets = list(dict.fromkeys(r["set"] for _, r in rows))
    for s in [*sets, "ALL"]:
        print(f"\n== {s}\n{'variant':24} conf live / relabel    speakers ref / live / relabel   off live / relabel")
        for n in names:
            rs = [r for m, r in rows if m == n and s in (r["set"], "ALL")]
            sec = sum(r["sec"] for r in rs)
            print(f"{n:24} {sum(r['cl'] for r in rs) / sec:.4f} / {sum(r['cr'] for r in rs) / sec:.4f}      "
                  f"{sum(r['ref'] for r in rs):4} / {sum(r['nl'] for r in rs):4} / {sum(r['nr'] for r in rs):4}"
                  f"               {sum(abs(r['nl'] - r['ref']) for r in rs):4} / {sum(abs(r['nr'] - r['ref']) for r in rs):4}")
    print("\nwrong seconds by piece length <1 / 1-2 / 2-4 / 4+ s, live | relabel (share of speech)")
    for n in names:
        rs = [r for m, r in rows if m == n]
        sec = sum(r["sec"] for r in rs)
        v = [sum(r["lens"][i] for r in rs) / sec for i in range(8)]
        print(f"{n:24} " + " ".join(f"{x:.4f}" for x in v[:4]) + " | " + " ".join(f"{x:.4f}" for x in v[4:]))
    if a.files:
        for n, r in rows:
            print(n, r["set"], r["name"], r["ref"], r["nl"], r["nr"], f"{r['cl'] / r['sec']:.3f} {r['cr'] / r['sec']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
