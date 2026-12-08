"""One entry point for every evaluation command.

    python -m sherpa_embed_asr.eval <command> [options]   (or: sherpa-embed-asr-eval)

=============  ==============================================  =====================================
command        what it measures                                 former entry (still works)
=============  ==============================================  =====================================
rtf            one WAV: events + RTF summary                    ``python -m sherpa_embed_asr.harness``
cer            CER / RTF gate on JSUT / CV-JA (or text files)  ``python -m sherpa_embed_asr.cer_eval``
der            DER (+ combined RTF) vs RTTM / reference.json    ``python -m sherpa_embed_asr.der_eval``
corpus         ReazonSpeech sessions: fetch / run / gate        ``python -m sherpa_embed_asr.corpus_eval``
meeting        JA meeting set: DER / cpCER / latency            ``scripts/eval_ja_meeting.py``
compare-suite  same WAV through whisper-diarization-suite      ``python -m sherpa_embed_asr.compare_suite``
consistency    meeting set: labels vs the text they carry       (new; was a one-off script)
boundaries     text doubled across piece / commit boundaries   (new; was a one-off script)
errors         CER errors by kind (reading-based)               (new; was a one-off script)
speakers       speaker separability of embedding models         (new; was a one-off script)
=============  ==============================================  =====================================

The last four are diagnostics (:mod:`sherpa_embed_asr.diagnostics`): where
errors come from rather than how many. Data sets default to
``<root>/.cache/eval/<name>`` (docs/EVAL.md).

Engine-backed commands share ``--root`` / ``--config`` / ``--provider`` and
``--set KEY=VALUE`` (any ``AsrHarnessConfig`` field; see
:mod:`sherpa_embed_asr.eval_common`). ``<command> --help`` lists the rest.
"""

from __future__ import annotations

import importlib
import sys
from typing import Callable, Optional

# command → (module, one-line help)
COMMANDS: dict[str, tuple[str, str]] = {
    "rtf": ("harness", "stream one WAV, print events and the RTF summary"),
    "cer": ("cer_eval", "CER / RTF gate on an online corpus (or --ref/--hyp text)"),
    "der": ("der_eval", "diarization error rate vs RTTM / reference.json"),
    "corpus": ("corpus_eval", "ReazonSpeech session eval: fetch / run / gate"),
    "meeting": ("meeting_eval", "JA meeting set: DER, cpCER, finalization latency"),
    "compare-suite": ("compare_suite", "same WAV through whisper-diarization-suite"),
    "consistency": ("diagnostics.consistency", "meeting set: mixed finals, wrong labels, phantom speakers"),
    "boundaries": ("diagnostics.boundaries", "ReazonSpeech: text doubled across decoding boundaries"),
    "errors": ("diagnostics.errors", "CER errors of corpus run --dump by kind (readings: models/seibunka)"),
    "speakers": ("diagnostics.speakers", "speaker separability of embedding models (d', clustering)"),
}
ALIASES = {"harness": "rtf", "compare": "compare-suite", "reazon": "corpus"}


def _usage() -> str:
    width = max(map(len, COMMANDS))
    lines = [
        "usage: python -m sherpa_embed_asr.eval <command> [options]",
        "",
        "commands:",
        *(f"  {name.ljust(width)}  {help_}" for name, (_, help_) in COMMANDS.items()),
        "",
        "<command> --help shows the options of one command.",
    ]
    return "\n".join(lines)


def resolve(command: str) -> Callable[[Optional[list[str]]], int]:
    """``main`` of the module behind ``command`` (KeyError if unknown)."""
    name = ALIASES.get(command, command)
    module, _ = COMMANDS[name]
    return importlib.import_module(f"{__package__}.{module}").main


def main(argv: Optional[list[str]] = None) -> int:
    # Before a subcommand imports sherpa_onnx or loads the C++ library.
    # Corpus fetch decodes audio (native DLL, older ORT on PATH) and run
    # then imports the wheel, which needs that ORT's API.
    try:
        from .dll_guard import ensure_native_isolation

        ensure_native_isolation()
    except Exception:  # noqa: BLE001 — non-Windows, or the wheel is not installed
        pass
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(_usage())
        return 0 if args else 2
    command, rest = args[0], args[1:]
    try:
        entry = resolve(command)
    except KeyError:
        print(f"unknown command: {command}\n\n{_usage()}", file=sys.stderr)
        return 2
    # argparse in the sub-command names itself after sys.argv[0].
    prog = sys.argv[0]
    sys.argv[0] = f"sherpa_embed_asr.eval {command}"
    try:
        return int(entry(rest) or 0)
    finally:
        sys.argv[0] = prog


if __name__ == "__main__":
    raise SystemExit(main())
