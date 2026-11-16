#!/usr/bin/env python3
"""Deferred speaker labels + asking the user for the chunks that matter
(docs/SPEAKER_HOTWORD_PLAN.md §ACTIVE).

Step 1 (``--prepare``): every meeting goes through the C++ engine once; its
finals (the product's speech pieces) get the reference speaker and a CAM++
embedding of their audio (the engine's model, sherpa-onnx extractor) → cache.

Step 2: policies replay the pieces in time order, as the stream would:

* a piece is shown with a speaker when the labelled speakers' centroids
  (session-centred cosine, the user's labels only) decide it with at least
  ``margin``; otherwise it is shown as "?" (deferred) and decided again
  whenever a label arrives;
* the engine asks the user (one question per ``react`` seconds at most) about
  the piece chosen by the policy; the user answers with the true speaker
  ("a new person" included). Asking is restricted to pieces >= ``min_ask`` s
  (a reliable voice sample, quick to judge);
* at the end every "?" takes the nearest labelled speaker (the transcript).

Policies: ``first`` (the earliest unlabelled long piece far from every
labelled speaker: a new voice), ``uncertain`` (the long piece with the
smallest margin), ``hybrid`` (new voice first, else uncertain), ``random``.

Reported: questions per minute, share of line-time shown with a name, the
accuracy of the names shown, line-time accuracy on screen counting "?" as
not right, final accuracy, and how long a line waits for its name.

    python scripts/study_active_labeling.py --prepare --dir .cache/eval/ja_meet_gate --dir .cache/eval/ja_meet
    python scripts/study_active_labeling.py --dir .cache/eval/ja_meet_gate --dir .cache/eval/ja_meet
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
CACHE = REPO / ".cache" / "eval_gate" / "active_pieces"
EMB_MODEL = REPO / "models" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"


def prepare(wav: Path) -> dict:
    import sherpa_onnx

    from sherpa_embed_asr.audio_io import read_wav
    from sherpa_embed_asr.der import parse_rttm
    from sherpa_embed_asr.native_engine import NativeStreamingAsr
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    ref = parse_rttm(wav.with_suffix(".rttm"))
    cfg = AsrHarnessConfig.from_json(REPO / "configs/asr_diarization.json").resolve(REPO)
    cfg.emit_partials = False
    finals: list[dict] = []
    eng = NativeStreamingAsr(cfg, on_event=lambda e: finals.append(e) if e.get("type") == "final" else None,
                             seibunka=False, correction=False)
    eng.init()
    pcm, sr = read_wav(wav)
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i: i + 1600])
    eng.flush()
    eng.close()
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(EMB_MODEL), num_threads=2))
    pieces = []
    for f in finals:
        a, b = float(f["speech_t0"]), float(f["speech_t1"])
        best, ov = "?", 0.0
        for r0, r1, rs in ref:
            o = min(b, r1) - max(a, r0)
            if o > ov:
                best, ov = rs, o
        x = pcm[int(a * sr): int(b * sr)].astype(np.float32)
        if x.size < sr // 4:
            x = np.pad(x, (0, sr // 4 - x.size))
        st = ext.create_stream()
        st.accept_waveform(sr, x)
        st.input_finished()
        e = np.asarray(ext.compute(st), np.float64)
        e /= np.linalg.norm(e) + 1e-12
        pieces.append({"t0": a, "t1": b, "spk": best, "live": f.get("spk_id"), "emb": e.round(5).tolist()})
    return {"file": f"{wav.parent.name}/{wav.stem}", "sec": pcm.size / sr, "pieces": pieces}


def simulate(m: dict, policy: str, margin: float, react: float, min_ask: float, rng: random.Random,
             far: float) -> dict:
    P = m["pieces"]
    E = np.array([p["emb"] for p in P])
    dur = np.array([p["t1"] - p["t0"] for p in P])
    truth = [p["spk"] for p in P]
    n = len(P)
    label: dict[int, str] = {}  # user's answers: piece -> person
    shown: list[str | None] = [None] * n  # None = "?" (deferred)
    shown_since: list[float] = [0.0] * n
    named_at: list[float | None] = [None] * n
    questions = 0
    events: list[tuple[float, int, str | None]] = []  # (time, piece, shown) for screen accuracy

    def centroids(upto: int):
        mu = (E[:upto] * dur[:upto, None]).sum(0) / max(1e-9, dur[:upto].sum())
        V = E[:upto] - mu
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
        C: dict[str, np.ndarray] = {}
        for i, s in label.items():
            if i < upto:
                C[s] = C.get(s, 0) + dur[i] * V[i]
        for s in C:
            C[s] = C[s] / (np.linalg.norm(C[s]) + 1e-12)
        return mu, C

    def decide(i: int, mu, C, force: bool = False) -> str | None:
        if i in label:
            return label[i]
        if not C:
            return None
        v = E[i] - mu
        v /= np.linalg.norm(v) + 1e-12
        sims = sorted(((float(v @ c), s) for s, c in C.items()), reverse=True)
        if force:
            return sims[0][1]
        if len(sims) == 1:
            return sims[0][1] if sims[0][0] >= far + margin else None
        return sims[0][1] if sims[0][0] - sims[1][0] >= margin and sims[0][0] >= far else None

    next_q = react
    k = 0
    t_end = m["sec"]
    times = sorted({p["t1"] for p in P} | {react * j for j in range(1, int(t_end / react) + 1)})
    for t in times:
        while k < n and P[k]["t1"] <= t + 1e-9:
            k += 1
        mu, C = centroids(k)
        # a question: the user labels one piece
        if t >= next_q - 1e-9 and k:
            next_q += react
            cand = [i for i in range(k) if i not in label and dur[i] >= min_ask]
            pick = None
            if cand:
                def margin_of(i):
                    if not C:
                        return -9.0, -9.0
                    v = E[i] - mu
                    v /= np.linalg.norm(v) + 1e-12
                    s = sorted((float(v @ c) for c in C.values()), reverse=True)
                    return s[0], (s[0] - s[1]) if len(s) > 1 else s[0]
                if policy == "random":
                    pick = rng.choice(cand)
                else:
                    new = [i for i in cand if margin_of(i)[0] < far]
                    unsure = [i for i in cand if shown[i] is None]
                    if policy in ("first", "hybrid") and new:
                        pick = min(new)  # the earliest voice no labelled speaker explains
                    elif policy in ("uncertain", "hybrid") and unsure:
                        pick = min(unsure, key=lambda i: (margin_of(i)[1], -dur[i]))
                    elif policy == "first" and not C:
                        pick = min(cand)
            if pick is not None:
                label[pick] = truth[pick]
                questions += 1
                mu, C = centroids(k)
        for i in range(k):
            s = decide(i, mu, C)
            if s != shown[i] or (i == k - 1 and not events or events[-1][1] != i and shown[i] is None and s is None):
                if s is not None and named_at[i] is None:
                    named_at[i] = t
                shown[i] = s
                events.append((t, i, s))
    # screen accuracy over time (line-time weighted), like eval_user_labeling
    state: list[str | None] = [None] * n
    present = [False] * n
    ok = tot = named_tot = named_ok = 0.0
    ev = sorted(events, key=lambda e: e[0])
    j = 0
    grid = np.arange(0.0, t_end, 1.0)
    for g in grid:
        while j < len(ev) and ev[j][0] <= g:
            state[ev[j][1]] = ev[j][2]
            j += 1
        for i in range(n):
            if P[i]["t1"] > g:
                break
            tot += dur[i]
            if state[i] is not None:
                named_tot += dur[i]
                good = state[i] == truth[i]
                named_ok += dur[i] * good
                ok += dur[i] * good
    mu, C = centroids(n)
    final = [decide(i, mu, C, force=True) for i in range(n)] if C else [None] * n
    fin_ok = float(sum(dur[i] for i in range(n) if final[i] == truth[i]))
    wait = [named_at[i] - P[i]["t1"] for i in range(n) if named_at[i] is not None]
    never = sum(1 for i in range(n) if named_at[i] is None)
    return {"sec": t_end, "q": questions, "ok": ok, "tot": tot, "named_ok": named_ok, "named_tot": named_tot,
            "fin_ok": fin_ok, "fin_tot": float(dur.sum()), "wait": wait, "never": never, "n": n,
            "spk": len(set(truth))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", action="append", type=Path, required=True)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--policies", default="first,uncertain,hybrid,random")
    ap.add_argument("--margins", default="0.05,0.1,0.2")
    ap.add_argument("--react", type=float, default=10.0)
    ap.add_argument("--min-ask", type=float, default=2.0)
    ap.add_argument("--far", type=float, default=0.15, help="below this centred cosine to every labelled speaker: a new voice")
    ap.add_argument("--concat", action="store_true", help="one long meeting: the files back to back (same people)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    wavs = sorted(w for d in a.dir for w in d.glob("meet*.wav"))
    CACHE.mkdir(parents=True, exist_ok=True)
    metas = []
    for w in wavs:
        c = CACHE / f"{w.parent.name}_{w.stem}.json"
        if a.prepare or not c.exists():
            c.write_text(json.dumps(prepare(w)), encoding="utf-8")
        metas.append(json.loads(c.read_text(encoding="utf-8")))
    if a.concat:
        off, allp = 0.0, []
        for m in metas:
            for p in m["pieces"]:
                allp.append({**p, "t0": p["t0"] + off, "t1": p["t1"] + off})
            off += m["sec"]
        metas = [{"file": "concat", "sec": off, "pieces": allp}]
    res = {}
    for pol in a.policies.split(","):
        for mg in (float(x) for x in a.margins.split(",")):
            rng = random.Random(0)
            rows = [simulate(m, pol, mg, a.react, a.min_ask, rng, a.far) for m in metas]
            mins = sum(r["sec"] for r in rows) / 60
            waits = sorted(w for r in rows for w in r["wait"])
            s = {
                "questions_per_min": sum(r["q"] for r in rows) / mins,
                "questions_per_speaker": sum(r["q"] for r in rows) / sum(r["spk"] for r in rows),
                "screen_acc": sum(r["ok"] for r in rows) / sum(r["tot"] for r in rows),
                "shown_share": sum(r["named_tot"] for r in rows) / sum(r["tot"] for r in rows),
                "shown_acc": sum(r["named_ok"] for r in rows) / max(1e-9, sum(r["named_tot"] for r in rows)),
                "final_acc": sum(r["fin_ok"] for r in rows) / sum(r["fin_tot"] for r in rows),
                "wait_median_sec": waits[len(waits) // 2] if waits else None,
                "wait_p90_sec": waits[int(len(waits) * 0.9)] if waits else None,
                "lines_never_named_live": sum(r["never"] for r in rows) / sum(r["n"] for r in rows),
            }
            res[f"{pol}@{mg}"] = s
            print(f"{pol}@{mg}", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()}), flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
