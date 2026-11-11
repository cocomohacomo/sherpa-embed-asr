"""Shared pieces of the 正文化 distillation pipeline (docs/COLAB_DISTILL.md).

The student is trained on exactly the messages ``scripts/eval_seibunka.py``
sends at evaluation time (system prompt + few-shot + the input), so the
evaluation measures what was trained. The guard is the same one the eval
applies: an output that rewrites > 30 % of the characters, or whose kana
reading drifts > 25 %, changed what the speaker said and is not kept.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

REPO = Path(__file__).resolve().parents[1]


def _paths() -> None:
    import sys

    for p in (REPO / "python", REPO / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def prompt_parts(prompt: str = "narrow") -> tuple[str, list[tuple[str, str]]]:
    _paths()
    from eval_seibunka import FEW_SHOT, SYSTEM

    return SYSTEM[prompt], list(FEW_SHOT)


def build_messages(text: str, prompt: str = "narrow") -> list[dict]:
    """The chat the student sees (identical to eval_seibunka.py)."""
    system, shots = prompt_parts(prompt)
    msgs = [{"role": "system", "content": system}]
    for q, a in shots:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": text})
    return msgs


def guard(src: str, out: str) -> str | None:
    """None when ``out`` keeps the content of ``src``; else the reason."""
    _paths()
    from eval_context_correction import edit_distance, reading
    from sherpa_embed_asr.cer import normalize_for_cer

    ni, no = normalize_for_cer(src), normalize_for_cer(out)
    if not no:
        return "empty"
    if edit_distance(ni, no) > 0.30 * max(1, len(ni)):
        return "rewrite>30%"
    ri, ro = reading(ni), reading(no)
    if edit_distance(ri, ro) > 0.25 * max(1, len(ri)):
        return "reading_drift"
    return None


def read_inputs(path: Path) -> Iterator[str]:
    """Sentences from .txt (one per line), .jsonl ({"text"} / {"before"} /
    {"hyp"}), an eval_engine_correction.py dump (.json with "rows" of
    "before") or an eval_context_correction.decode_corpus cache
    (``<tag>_asr.json``: a list of rows with "hyp")."""
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        for r in (data["rows"] if isinstance(data, dict) else data):
            yield r.get("before") or r.get("hyp") or ""
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if path.suffix == ".jsonl":
            o = json.loads(line)
            yield o.get("text") or o.get("before") or o.get("hyp") or ""
        else:
            yield line


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut by a runtime disconnect
    return rows
