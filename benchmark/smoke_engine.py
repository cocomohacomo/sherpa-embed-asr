"""Engine smoke check for a distro / checkout (no UI).

Resolves the engine the bench app would use (``--engine auto``: the C++
library when found, else Python), loads it with a shipped config and
transcribes a short fixture. Exit 0 = the engine loaded and produced text.

  python benchmark/smoke_engine.py [--root DIR] [--engine auto|native|python]
                                   [--config configs/asr_default.json]
                                   [--wav testdata/fixtures/ja_synth_5s.wav]
                                   [--load-only]

Used by scripts/windows/pack_distro.ps1 on the packed folder (embedded
Python, DLLs in bin\\), so a broken package fails at pack time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_BENCH = Path(__file__).resolve().parent
_ROOT = _BENCH.parent
for _p in (_ROOT / "python", _BENCH):
    if _p.is_dir():
        sys.path.insert(0, str(_p))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=_ROOT)
    ap.add_argument("--engine", default=os.environ.get("ASR_ENGINE", "auto"))
    ap.add_argument("--config", default="configs/asr_default.json")
    ap.add_argument("--wav", default="testdata/fixtures/ja_synth_5s.wav")
    ap.add_argument("--expect-seibunka", action="store_true",
                    help="fail unless the 正文化 stage is active and normalizes every final (native engine)")
    ap.add_argument("--expect-textcore", action="store_true",
                    help="fail unless the text core (正文化 + homophone choices, no recognizer) works on this tree")
    ap.add_argument("--load-only", action="store_true", help="only find / load the C++ library (no models)")
    args = ap.parse_args(argv)
    root = args.root.resolve()
    os.environ["SHERPA_EMBED_ASR_ROOT"] = str(root)

    from sherpa_embed_asr.native_engine import find_library, load_library, resolve_engine

    kind, why = resolve_engine(args.engine, root)
    out: dict = {"engine": kind, "reason": why}
    if args.load_only:
        lib = find_library(root)
        if lib is None:
            print(json.dumps({**out, "ok": False, "error": "C++ library not found"}, ensure_ascii=False))
            return 1
        version = load_library(lib).asr_version().decode("utf-8")
        print(json.dumps({**out, "ok": True, "library": str(lib), "version": version}, ensure_ascii=False))
        return 0

    if args.expect_textcore:
        # the text core of the package (docs/HOMOPHONE.md): the compound is decided, a homophone is
        # asked ([内輪/うちわ/団扇/other]), a pick changes the final
        from sherpa_embed_asr.textcore import TextCore

        try:
            with TextCore(root) as core:
                a = core.normalize("もう何度も夫婦げんかして、どうするんだ。")
                b = core.normalize("あおぐね、うちわで。")
                ups = core.choose(b["choices"][0]["id"], "団扇") if b["choices"] else []
            core_ok = "夫婦喧嘩" in a["text"] and len(b["choices"]) == 1 and bool(ups) and "団扇" in ups[0]["text"]
            out["textcore"] = {"ok": core_ok, "text": a["text"], "marked": b["marked"]}
        except Exception as exc:  # noqa: BLE001 — reported, not raised
            core_ok = False
            out["textcore"] = {"ok": False, "error": str(exc)}
        if not core_ok:
            out["ok"] = False
            print(json.dumps(out, ensure_ascii=False))
            return 1

    if kind == "python":
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

        ensure_native_isolation()
    from sherpa_embed_asr.audio_io import read_wav_mono
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg = AsrHarnessConfig.from_json(root / args.config).resolve(root)
    cfg.emit_partials = False
    events: list[dict] = []
    if kind == "native":
        from sherpa_embed_asr.native_engine import NativeStreamingAsr

        eng = NativeStreamingAsr(cfg, on_event=events.append, root=root)
    else:
        from sherpa_embed_asr.pipeline import SimulateStreamingAsr

        eng = SimulateStreamingAsr(config=cfg, on_event=events.append)
    t0 = time.monotonic()
    eng.init()
    load = time.monotonic() - t0
    pcm = read_wav_mono(root / args.wav, cfg.sample_rate)
    t1 = time.monotonic()
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i : i + 1600])
    eng.flush()
    wall = time.monotonic() - t1
    status: dict = {}
    if kind == "native":
        eng.wait_text(timeout=120.0)
        status = eng.text_status()
    eng.close()
    finals = [e for e in events if e["type"] == "final"]
    text = "".join(e["text"] for e in finals)
    audio = pcm.size / float(cfg.sample_rate)
    ok = bool(text.strip())
    out.update(text=text, provider=eng.provider_used, load_sec=round(load, 2),
               rtf=round(wall / audio, 3) if audio else None)
    if status:
        normalized = [e for e in events if e["type"] == "normalized"]
        out.update(seibunka=bool(status.get("seibunka")), normalized_text="".join(e["text"] for e in normalized),
                   text_cpu_sec=round(float(status.get("cpu_sec", 0.0)), 2))
        if args.expect_seibunka:
            ok = ok and out["seibunka"] and len(normalized) == len(finals)
    elif args.expect_seibunka:
        ok = False
    out["ok"] = ok
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    raise SystemExit(main())
