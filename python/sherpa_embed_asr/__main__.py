"""``python -m sherpa_embed_asr audio.wav [--diarization] [--format srt]``:
transcribe audio files with the simple API (docs/PYTHON_API.md)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sherpa_embed_asr", description=__doc__.splitlines()[0])
    p.add_argument("audio", nargs="+", help="audio files (WAV, FLAC, MP3, Ogg Vorbis, AIFF, CAF; M4A / AAC on Windows)")
    p.add_argument("-d", "--diarization", action="store_true", help="speaker diarization (who spoke)")
    p.add_argument("-n", "--speakers", type=int, default=0, help="expected number of speakers (0 = find out)")
    p.add_argument("-f", "--format", choices=("txt", "srt", "vtt", "json"), default="txt")
    p.add_argument("-o", "--out", type=Path, help="output file, or a directory for several inputs (default: stdout)")
    p.add_argument("--hotwords", default="", help="comma-separated terms to favour")
    p.add_argument("--language", default=None, help="language profile (default ja; docs/MULTILINGUAL.md)")
    p.add_argument("--root", default=None, help="install root (models, configs)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="more settings (docs/CONFIG.md), repeatable")
    a = p.parse_args(argv)

    many = len(a.audio) > 1 or (a.out is not None and a.out.is_dir())
    outs = [a.out / (Path(path).stem + "." + a.format) if many else a.out for path in a.audio] if a.out else []
    names = [os.path.normcase(o) for o in outs]
    twice = [str(o) for o, n in zip(outs, names) if names.count(n) > 1]
    if twice:  # before the models load: a result would overwrite another one
        p.error(f"several inputs would write {twice[0]}: rename them or run them one by one")

    from .api import Transcriber

    options = {}
    for kv in a.set:
        key, sep, value = kv.partition("=")
        if not sep:
            p.error(f"--set {kv!r}: expected KEY=VALUE")
        options[key.strip()] = value.strip()
    hot = [t.strip() for t in a.hotwords.split(",") if t.strip()]
    render = {"txt": lambda t: t.to_text(), "srt": lambda t: t.to_srt(), "vtt": lambda t: t.to_vtt(),
              "json": lambda t: t.to_json(indent=1) + "\n"}[a.format]
    with Transcriber(diarization=a.diarization, num_speakers=a.speakers, language=a.language,
                     hotwords=hot or None, partials=False, root=a.root, options=options) as asr:
        for i, path in enumerate(a.audio):
            text = render(asr.transcribe(path))
            if a.out is None:
                if len(a.audio) > 1:
                    sys.stdout.write(f"# {path}\n")
                sys.stdout.write(text)
                continue
            out = outs[i]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"{path} -> {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
