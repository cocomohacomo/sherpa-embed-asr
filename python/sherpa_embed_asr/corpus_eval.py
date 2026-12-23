"""Session-level evaluation on a real Japanese speech corpus (default: the
ReazonSpeech held-out test split on Hugging Face).

Utterances are concatenated into meeting-like sessions (random pauses,
optional background noise) and streamed through :class:`SimulateStreamingAsr`
exactly like a file run, so VAD / early commit / punctuation / numerals /
dictionary are all exercised together.

Usage::

  python -m sherpa_embed_asr.corpus_eval fetch --count 400 --cache .cache/reazon_test
  python -m sherpa_embed_asr.corpus_eval run --cache .cache/reazon_test \\
      --config configs/asr_default.json --snr none,20,10 --out reazon_report.json
  python -m sherpa_embed_asr.corpus_eval run ... --set asr_lead_pad_sec=0 --label no-pad

The audio is fetched through the Hugging Face datasets-server ``rows`` API
(no ``datasets`` dependency); set ``HF_TOKEN`` for gated datasets.
Note: the default Zipformer was trained on ReazonSpeech, but not on this
held-out test split.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .audio_io import read_audio, write_wav
from .cer import character_error_ops, normalize_for_cer
from .eval_common import parse_value

DEFAULT_DATASET = "japanese-asr/ja_asr.reazonspeech_test"
ROWS_API = "https://datasets-server.huggingface.co/rows"
SR = 16000


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------
def _get(url: str, tries: int = 5) -> bytes:
    """GET with retries (the datasets-server answers 502 / 5xx under load)."""
    req = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN", "").strip()
    if token and "huggingface.co" in url:
        req.add_header("Authorization", f"Bearer {token}")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code < 500 or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(2.0 * 2 ** attempt)
    raise RuntimeError("unreachable")


def _to_16k_mono(data: bytes) -> np.ndarray:
    from .audio_io import decode_audio

    pcm, sr, _fmt = decode_audio(bytes(data))
    mono = pcm.mean(axis=1)
    if sr != SR:
        try:
            from math import gcd

            from scipy.signal import resample_poly  # type: ignore

            g = gcd(sr, SR)
            mono = resample_poly(mono.astype(np.float64), SR // g, sr // g)
        except ImportError:
            n = int(round(mono.size * SR / sr))
            mono = np.interp(np.linspace(0, mono.size - 1, n), np.arange(mono.size), mono)
    return np.asarray(mono, dtype=np.float32)


def fetch(
    cache: Path,
    *,
    dataset: str = DEFAULT_DATASET,
    split: str = "test",
    config: str = "default",
    count: int = 400,
    block: int = 20,
    total: Optional[int] = None,
) -> Path:
    """Download ``count`` utterances spread over the split (``block`` consecutive
    rows per offset, so programmes / speakers vary). Idempotent."""
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "manifest.jsonl"
    have = {}
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            have[row["id"]] = row
    request = {"dataset": dataset, "split": split, "config": config, "count": int(count), "block": int(block)}
    meta = cache / "fetch.json"
    complete = len(have) >= count and all((cache / r["path"]).is_file() for r in have.values())
    if complete and meta.is_file():
        try:
            if json.loads(meta.read_text(encoding="utf-8")) == request:
                return manifest  # same request already fetched: no network
        except (OSError, ValueError):
            pass
    try:
        rows = _fetch_rows(cache, have, total=total, **request)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # Hub outage (502/503): a complete cache is still a valid eval set.
        if not complete:
            raise
        print(f"warning: fetch failed ({exc}); using the {len(have)} cached utterances", file=sys.stderr)
        return manifest
    _write_manifest(manifest, rows)
    meta.write_text(json.dumps(request), encoding="utf-8")
    return manifest


def _fetch_rows(
    cache: Path,
    have: dict[str, dict[str, Any]],
    *,
    dataset: str,
    split: str,
    config: str,
    count: int,
    block: int,
    total: Optional[int],
) -> list[dict[str, Any]]:
    manifest = cache / "manifest.jsonl"
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": 0, "length": 1})
    parquet: Optional[_ParquetRows] = None
    try:
        first = json.loads(_get(f"{ROWS_API}?{q}", tries=2))
    except (urllib.error.URLError, TimeoutError, OSError):
        # datasets-server unreachable (e.g. a proxy that only allows huggingface.co):
        # the same rows, in the same order, from the dataset's parquet shards
        parquet = _ParquetRows(cache.parent / (cache.name + "_parquet"), dataset, split)
        first = {"num_rows_total": parquet.total}
    if total is None:
        total = int(first.get("num_rows_total") or 0)
    if total <= 0:
        raise RuntimeError(f"{dataset}: empty split {split!r}")
    n_blocks = max(1, -(-count // block))
    stride = max(block, total // n_blocks)
    rows: list[dict[str, Any]] = []
    for b in range(n_blocks):
        offset = min(b * stride, max(0, total - block))
        length = min(block, count - b * block)
        if length <= 0:
            break
        if parquet is not None:
            items = parquet.rows(offset, length)
        else:
            q = urllib.parse.urlencode(
                {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
            )
            items = json.loads(_get(f"{ROWS_API}?{q}"))["rows"]
        for item in items:
            idx = int(item["row_idx"])
            uid = f"{idx:06d}"
            if uid in have:
                rows.append(have[uid])
                continue
            r = item["row"]
            if "bytes" in r:
                pcm = _to_16k_mono(r["bytes"])
            else:
                audio = r["audio"][0]["src"] if isinstance(r["audio"], list) else r["audio"]["src"]
                pcm = _to_16k_mono(_get(audio))
            path = cache / f"{uid}.wav"
            write_wav(path, pcm, SR, exact=True)  # the same 16-bit samples as the earlier soundfile caches
            rows.append({"id": uid, "path": path.name, "text": r["transcription"], "sec": round(pcm.size / SR, 3)})
            have[uid] = rows[-1]
        _write_manifest(manifest, rows)  # keep progress across failures
    return rows


class _ParquetRows:
    """Rows of a Hub dataset split read from its parquet shards on huggingface.co
    (row_idx = position in the shards concatenated in name order, as datasets-server)."""

    def __init__(self, cache: Path, dataset: str, split: str) -> None:
        cache.mkdir(parents=True, exist_ok=True)
        info = json.loads(_get(f"https://huggingface.co/api/datasets/{dataset}"))
        # after the first request: in an outage the caller gets the network
        # error (and may go on with its cache), pyarrow installed or not
        import pyarrow.parquet as pq

        self._pq = pq
        names = sorted(
            s["rfilename"] for s in info.get("siblings", [])
            if s["rfilename"].endswith(".parquet") and Path(s["rfilename"]).name.startswith(split + "-")
        )
        if not names:
            raise RuntimeError(f"{dataset}: no parquet shards for split {split!r}")
        self.files: list[tuple[Path, int, int]] = []  # (path, first row, rows)
        start = 0
        for name in names:
            path = cache / Path(name).name
            if not path.is_file():
                tmp = path.with_suffix(".part")
                tmp.write_bytes(_get(f"https://huggingface.co/datasets/{dataset}/resolve/main/{name}"))
                tmp.replace(path)
            n = pq.ParquetFile(path).metadata.num_rows
            self.files.append((path, start, n))
            start += n
        self.total = start

    def rows(self, offset: int, length: int) -> list[dict[str, Any]]:
        out = []
        for path, first, n in self.files:
            lo, hi = max(offset, first), min(offset + length, first + n)
            if lo >= hi:
                continue
            table = self._pq.read_table(path).slice(lo - first, hi - lo).to_pylist()
            for k, r in enumerate(table):
                out.append({"row_idx": lo + k, "row": {"bytes": r["audio"]["bytes"], "transcription": r["transcription"]}})
        return out


def _write_manifest(manifest: Path, rows: list[dict[str, Any]]) -> None:
    with manifest.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------
@dataclass
class Session:
    name: str
    audio: np.ndarray
    spans: list[tuple[float, float, str]]  # (t0, t1, reference text)

    @property
    def text(self) -> str:
        return "".join(t for _, _, t in self.spans)


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Brownish room noise, unit RMS (y[n] = 0.97 y[n-1] + x[n])."""
    white = rng.standard_normal(n)
    try:
        from scipy.signal import lfilter  # type: ignore

        x = lfilter([1.0], [1.0, -0.97], white)
    except ImportError:  # numpy only (slow, fine for tests)
        x = np.empty_like(white)
        acc = 0.0
        for i, w in enumerate(white):
            acc = 0.97 * acc + w
            x[i] = acc
    return (x / (np.sqrt(np.mean(x ** 2)) + 1e-12)).astype(np.float32)


def build_sessions(
    cache: Path,
    *,
    per_session: int = 40,
    gap: tuple[float, float] = (0.3, 1.2),
    snr_db: Optional[float] = None,
    seed: int = 0,
) -> list[Session]:
    """Concatenate cached utterances (manifest order) into sessions."""
    rows = [json.loads(x) for x in (cache / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = np.random.default_rng(seed)
    out: list[Session] = []
    for s in range(0, len(rows), per_session):
        chunk = rows[s : s + per_session]
        parts: list[np.ndarray] = []
        spans: list[tuple[float, float, str]] = []
        t = 0.0
        for row in chunk:
            pcm, _ = read_audio(cache / row["path"])
            pause = np.zeros(int(rng.uniform(*gap) * SR), np.float32)
            parts += [pcm, pause]
            spans.append((t, t + pcm.size / SR, row["text"]))
            t += (pcm.size + pause.size) / SR
        audio = np.concatenate(parts)
        speech = np.concatenate([p for p in parts[::2]])
        level = float(np.sqrt(np.mean(speech[np.abs(speech) > 1e-3] ** 2))) if speech.size else 0.1
        if snr_db is None:
            audio = audio + 1e-4 * _noise(audio.size, rng)  # no digital silence
        else:
            audio = audio + _noise(audio.size, rng) * level / (10 ** (snr_db / 20))
        peak = float(np.abs(audio).max())
        if peak > 1.0:
            audio = audio / peak
        out.append(Session(f"s{len(out):02d}", audio.astype(np.float32), spans))
    return out


# ---------------------------------------------------------------------------
# run + metrics
# ---------------------------------------------------------------------------
def _boundary_stats(ref: str, hyp: str) -> dict[str, dict[str, int]]:
    """Mark agreement on matched character runs (、 and 。/？)."""
    from .punct_model import ll_boundaries

    rp, rl = ll_boundaries(ref)
    hp, hl = ll_boundaries(hyp)
    st = {"comma": [0, 0, 0], "period": [0, 0, 0]}  # tp fp fn
    sm = difflib.SequenceMatcher(None, rp, hp, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):  # the mark after a matched char (run end included)
            for name, pred in (("comma", lambda x: x == 1), ("period", lambda x: x >= 2)):
                r, h = pred(rl[a + k]), pred(hl[b + k])
                st[name][0] += r and h
                st[name][1] += h and not r
                st[name][2] += r and not h
    return {k: {"tp": v[0], "fp": v[1], "fn": v[2]} for k, v in st.items()}


def run_session(session: Session, cfg: Any, punct: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Stream one session through the pipeline; return finals + timing.

    ``punct``: attribute overrides for the loaded punctuation model.
    """
    from .pipeline import SimulateStreamingAsr

    finals: list[dict[str, Any]] = []
    eng = SimulateStreamingAsr(config=cfg, on_event=lambda e: e.get("type") == "final" and finals.append(e))
    eng.init()
    for k, v in (punct or {}).items():
        if eng._punct_model is not None:  # noqa: SLF001
            setattr(eng._punct_model, k, v)  # noqa: SLF001
    try:
        t0 = time.perf_counter()
        for i in range(0, session.audio.size, 1600):
            eng.push_pcm(session.audio[i : i + 1600])
        eng.flush()
        wall = time.perf_counter() - t0
        m = eng.metrics
    finally:
        close = getattr(eng, "close", None)
        if close is not None:  # a native engine holds ~300+ MB until closed
            close()
    return {
        "finals": finals,
        "wall_sec": wall,
        "asr_wall_sec": float(m.wall_sec_total),
        "partial_wall_sec": float(getattr(m, "partial_wall_sec", 0.0)),
    }


def score_session(session: Session, finals: list[dict[str, Any]]) -> dict[str, Any]:
    hyp = "".join(str(e.get("text") or "") for e in finals)
    ops = character_error_ops(normalize_for_cer(session.text), normalize_for_cer(hyp))
    # Finals with no reference speech under them (noise / silence heard as
    # words): speech span overlaps references by < 30 %.
    phantom = []
    for e in finals:
        a = float(e.get("speech_t0", e.get("t0", 0.0)))
        b = float(e.get("speech_t1", e.get("t1", 0.0)))
        if b <= a or not normalize_for_cer(str(e.get("text") or "")):
            continue
        ov = sum(max(0.0, min(b, t1) - max(a, t0)) for t0, t1, _ in session.spans)
        if ov < 0.3 * (b - a):
            phantom.append(str(e.get("text")))
    frag = sum(1 for e in finals if 0 < len(normalize_for_cer(str(e.get("text") or ""))) <= 3)
    return {
        "ref_chars": ops.ref_chars,
        "sub": ops.sub,
        "ins": ops.ins,
        "del": ops.delete,
        "finals": len(finals),
        "fragments": frag,
        "phantom_finals": len(phantom),
        "phantom_examples": phantom[:5],
        "marks": _boundary_stats(session.text, hyp),
    }


def _summary(scores: list[dict[str, Any]], audio_sec: float, wall: float, asr_wall: float) -> dict[str, Any]:
    tot = {k: sum(s[k] for s in scores) for k in ("ref_chars", "sub", "ins", "del", "finals", "fragments", "phantom_finals")}
    marks: dict[str, dict[str, float]] = {}
    for name in ("comma", "period"):
        tp = sum(s["marks"][name]["tp"] for s in scores)
        fp = sum(s["marks"][name]["fp"] for s in scores)
        fn = sum(s["marks"][name]["fn"] for s in scores)
        p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
        marks[name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(1e-9, p + r), 4)}
    err = tot["sub"] + tot["ins"] + tot["del"]
    return {
        **tot,
        "cer": round(err / max(1, tot["ref_chars"]), 4),
        "marks": marks,
        "audio_sec": round(audio_sec, 1),
        "rtf": round(wall / max(1e-9, audio_sec), 4),
        "asr_rtf": round(asr_wall / max(1e-9, audio_sec), 4),
    }


def evaluate(
    cache: Path,
    cfg: Any,
    *,
    snr_db: Optional[float] = None,
    per_session: int = 40,
    seed: int = 0,
    dump: Optional[Path] = None,
    punct: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    sessions = build_sessions(cache, per_session=per_session, snr_db=snr_db, seed=seed)
    if dump is not None:
        dump.mkdir(parents=True, exist_ok=True)
    scores, audio, wall, asr = [], 0.0, 0.0, 0.0
    examples: list[str] = []
    for s in sessions:
        r = run_session(s, cfg, punct)
        sc = score_session(s, r["finals"])
        scores.append(sc)
        if dump is not None:
            keep = ("text", "raw_text", "t0", "t1", "speech_t0", "speech_t1", "chars", "spk_id")
            (dump / f"{s.name}.json").write_text(
                json.dumps(
                    {"spans": s.spans, "finals": [{k: e.get(k) for k in keep} for e in r["finals"]]},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        examples += sc["phantom_examples"]
        audio += s.audio.size / SR
        wall += r["wall_sec"]
        asr += r["asr_wall_sec"]
    out = _summary(scores, audio, wall, asr)
    out["phantom_examples"] = examples[:10]
    out["sessions"] = len(sessions)
    return out


def gate(report: list[dict[str, Any]], limits: dict[str, Any]) -> list[str]:
    """Failures of ``report`` (``run --out``) against ``limits`` (by SNR)."""
    failures: list[str] = []
    for snr_key, lim in limits.get("by_snr", {}).items():
        want = None if snr_key in ("none", "clean") else float(snr_key)
        rows = [r for r in report if r.get("snr_db") == want]
        if not rows:
            failures.append(f"SNR {snr_key}: no result in the report")
            continue
        r = rows[-1]
        f1 = r["marks"]["period"]["f1"]
        if "cer_max" in lim and r["cer"] > lim["cer_max"]:
            failures.append(f"SNR {snr_key}: CER {r['cer'] * 100:.2f}% > {lim['cer_max'] * 100:.2f}%")
        if "period_f1_min" in lim and f1 < lim["period_f1_min"]:
            failures.append(f"SNR {snr_key}: 「。」 F1 {f1 * 100:.1f}% < {lim['period_f1_min'] * 100:.1f}%")
        if "phantom_max" in lim and r["phantom_finals"] > lim["phantom_max"]:
            failures.append(f"SNR {snr_key}: phantom finals {r['phantom_finals']} > {lim['phantom_max']}")
    return failures


_parse_value = parse_value  # back-compat name


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download utterances into a cache folder")
    f.add_argument("--cache", type=Path, required=True)
    f.add_argument("--dataset", default=DEFAULT_DATASET)
    f.add_argument("--split", default="test")
    f.add_argument("--count", type=int, default=400)
    f.add_argument("--block", type=int, default=20, help="consecutive rows per offset")
    r = sub.add_parser("run", help="stream sessions through the pipeline and score them")
    r.add_argument("--cache", type=Path, required=True)
    r.add_argument("--config", default="configs/asr_default.json")
    r.add_argument("--root", type=Path, default=None)
    r.add_argument("--snr", default="none", help="comma list: none / dB values, e.g. none,20,10")
    r.add_argument("--per-session", type=int, default=40)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config field")
    r.add_argument("--punct-set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a punctuation-model parameter (e.g. period_threshold=1)")
    r.add_argument("--label", default="")
    r.add_argument("--out", type=Path, default=None, help="append results to this JSON file")
    r.add_argument("--dump", type=Path, default=None, help="write finals per session (JSON) under this folder")
    g = sub.add_parser("gate", help="fail (exit 1) when a report is worse than the limits")
    g.add_argument("--report", type=Path, required=True)
    g.add_argument("--limits", type=Path, default=Path("configs/ci_quality_gate.json"))
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        limits = json.loads(args.limits.read_text(encoding="utf-8"))
        for r in report:
            snr = "none" if r.get("snr_db") is None else r["snr_db"]
            print(f"SNR {snr}: CER {r['cer'] * 100:.2f}%  「。」 F1 {r['marks']['period']['f1'] * 100:.1f}%  "
                  f"phantom {r['phantom_finals']}  RTF {r['rtf']:.3f}")
        failures = gate(report, limits)
        for f in failures:
            print("FAIL", f)
        print("quality gate:", "FAILED" if failures else "passed")
        return 1 if failures else 0

    if args.cmd == "fetch":
        m = fetch(args.cache, dataset=args.dataset, split=args.split, count=args.count, block=args.block)
        rows = m.read_text(encoding="utf-8").splitlines()
        sec = sum(json.loads(x)["sec"] for x in rows)
        print(f"{len(rows)} utterances, {sec / 60:.1f} min → {m}")
        return 0

    from .eval_common import apply_overrides, config_path
    from .install_root import discover_install_root
    from .pipeline import AsrHarnessConfig

    root = Path(args.root) if args.root else discover_install_root()
    cfg_path = config_path(args.config, root)
    if not cfg_path.is_file():
        ap.error(f"config not found: {cfg_path}")
    results = []
    for snr_raw in args.snr.split(","):
        snr = None if snr_raw.strip().lower() in ("none", "clean", "") else float(snr_raw)
        cfg = AsrHarnessConfig.from_json(cfg_path)
        cfg.emit_partials = False
        try:
            apply_overrides(cfg, args.set)
        except ValueError as exc:
            ap.error(str(exc))
        cfg = cfg.resolve(root)
        dump = None if args.dump is None else args.dump / f"{args.label or 'run'}_snr{snr_raw.strip()}"
        punct = {k: _parse_value(v) for k, _, v in (kv.partition("=") for kv in args.punct_set)}
        res = evaluate(
            args.cache, cfg, snr_db=snr, per_session=args.per_session, seed=args.seed, dump=dump, punct=punct
        )
        res.update(label=args.label, config=cfg_path.name, overrides=args.set, snr_db=snr)
        results.append(res)
        p, c = res["marks"]["period"], res["marks"]["comma"]
        print(
            f"[{args.label or cfg_path.stem}] SNR={snr_raw:>4}  CER {res['cer'] * 100:5.2f}% "
            f"(置換 {res['sub']} 挿入 {res['ins']} 脱落 {res['del']} / {res['ref_chars']} 字)  "
            f"「。」P/R {p['precision'] * 100:3.0f}/{p['recall'] * 100:3.0f}%  「、」F1 {c['f1'] * 100:3.0f}%  "
            f"断片 {res['fragments']}  発話外の確定 {res['phantom_finals']}  RTF {res['rtf']:.3f}",
            flush=True,
        )
    if args.out:
        old = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else []
        args.out.write_text(json.dumps(old + results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
