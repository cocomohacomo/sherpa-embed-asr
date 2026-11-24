"""Coverage benchmark: deletions (speech with no text) of the engine, per data set.

Each WAV has a JSON next to it: a list of utterances
``{"start", "end", "text", "oracle"?}`` — ``text`` is the human reference,
``oracle`` (optional) the same model's decode of that utterance alone (what the
engine could have produced; docs/COVERAGE.md §1).

    python benchmark/coverage_bench.py --options "asr_hole_sec=0" \\
        --set stress=/data/stress/*.wav --set meet=/data/meet/*.wav --out run.json

Per set it reports CER / substitution / insertion / deletion rates against the
reference (and the oracle when present), RTF, the process peak RSS, and every
utterance that lost >= 30 % of its oracle (or reference) characters — the
deletion cases, saved in ``--out`` for comparison between runs. Run one
variant per process (peak RSS is per process).
"""

from __future__ import annotations

import argparse
import difflib
import glob
import json
import resource
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "benchmark"), str(REPO / "python")]

from sherpa_embed_asr.cer import character_error_ops, normalize_for_cer  # noqa: E402


def _kept(ref: str, hyp: str) -> int:
    return sum(m.size for m in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_matching_blocks())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=GLOB", help="a data set (repeatable)")
    ap.add_argument("--options", default="", help="extra native engine options (k=v;k=v)")
    ap.add_argument("--field", choices=("raw", "text"), default="raw",
                    help="raw = ASR text of each final; text = after post-processing")
    ap.add_argument("--out", type=Path, help="write the full result (cases included) as JSON")
    ap.add_argument("--no-diarization", action="store_true")
    args = ap.parse_args()

    import zipformer_pipeline as zp

    orig = zp.native_text_options
    zp.native_text_options = lambda o: orig(o) + (";" + args.options if args.options else "")
    pipe = zp.ZipformerRealtimePipeline(device="CPU", root=REPO, enable_diarization=not args.no_diarization)
    pipe.start_warmup().result(timeout=600)

    result = {"options": args.options, "field": args.field, "sets": {}}
    for spec in args.set:
        name, pattern = spec.split("=", 1)
        acc = {"ref": [0, 0, 0, 0], "oracle": [0, 0, 0, 0]}
        wall = dur = 0.0
        cases = []
        for wav in sorted(glob.glob(pattern)):
            rows = json.loads(Path(wav[:-4] + ".json").read_text(encoding="utf-8"))
            t = time.perf_counter()
            segs = pipe.transcribe_file(wav).segments
            wall += time.perf_counter() - t
            import wave

            with wave.open(wav, "rb") as w:
                dur += w.getnframes() / float(w.getframerate())

            def seg_text(s):
                if args.field == "text":
                    return s.text or ""
                return s.raw_text if s.raw_text is not None else (s.text or "")

            hyp = normalize_for_cer("".join(seg_text(s) for s in segs))
            # both texts of every WAV, for offline analysis of the same run
            result.setdefault("hyps", []).append({
                "set": name, "wav": wav,
                "raw": "".join(s.raw_text if s.raw_text is not None else (s.text or "") for s in segs),
                "text": "".join(s.text or "" for s in segs)})
            refs = {"ref": "".join(r["text"] for r in rows)}
            if all("oracle" in r for r in rows):
                refs["oracle"] = "".join(r["oracle"] for r in rows)
            for k, ref in refs.items():
                ref = normalize_for_cer(ref)
                o = character_error_ops(ref, hyp)
                a = acc[k]
                a[0] += len(ref)
                a[1] += o.sub
                a[2] += o.ins
                a[3] += o.delete
            # deletion cases: per utterance, the text of the finals overlapping it
            for r in rows:
                ref = normalize_for_cer(r.get("oracle") or r["text"])
                if not ref:
                    continue
                near = [s for s in segs if min(r["end"], s.end) - max(r["start"], s.start) > 0.05]
                h = normalize_for_cer("".join(seg_text(s) for s in near))
                lost = len(ref) - _kept(ref, h)
                if lost >= max(3, 0.3 * len(ref)):
                    cases.append({"wav": Path(wav).name, "start": r["start"], "end": r["end"],
                                  "ref": ref, "hyp_near": h, "lost": lost})
        sets = {}
        for k, (n, s, i, d) in acc.items():
            if n:
                sets[k] = {"chars": n, "cer": round(100 * (s + i + d) / n, 2), "sub": round(100 * s / n, 2),
                           "ins": round(100 * i / n, 2), "del": round(100 * d / n, 2)}
        sets["rtf"] = round(wall / dur, 4) if dur else None
        sets["cases"] = cases
        result["sets"][name] = sets
        line = f"{name:8s} RTF {sets['rtf']:.3f}"
        for k in ("ref", "oracle"):
            if k in sets:
                m = sets[k]
                line += f" | {k}: CER {m['cer']:.2f} del {m['del']:.2f} ins {m['ins']:.2f} sub {m['sub']:.2f}"
        print(line + f" | cases {len(cases)} ({sum(c['lost'] for c in cases)} chars)", flush=True)
    pipe.close()
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    print(f"peak RSS {result['peak_rss_mb']} MB")
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
