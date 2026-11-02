"""Settings schema shared by the Python harness and the C++ engine.

``config_schema.json`` (next to this file) lists every engine setting once:
canonical ``key`` (= :class:`~sherpa_embed_asr.pipeline.AsrHarnessConfig`
field), the ``json`` paths it is read from in ``configs/*.json``, the C++
option name (``native``) and the C ``AsrConfig`` field (``struct``). The C++
build embeds the same file (CMake), so both sides read a config file the
same way; ``python/tests/test_config_parity.py`` checks it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

SCHEMA_PATH = Path(__file__).with_name("config_schema.json")
MISSING = object()


@lru_cache(maxsize=1)
def entries() -> tuple[dict[str, Any], ...]:
    data = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return tuple(data["entries"])


def python_entries() -> list[dict[str, Any]]:
    return [e for e in entries() if e.get("python", True)]


def lookup(data: dict[str, Any], paths: Iterable[str]) -> Any:
    """First present value among dotted ``paths`` (``vad.threshold``)."""
    for path in paths:
        node: Any = data
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                node = MISSING
                break
            node = node[part]
        if node is not MISSING:
            return node
    return MISSING


def native_name(key: str) -> str:
    """C++ option name for a canonical key (or the key itself)."""
    for e in entries():
        if e["key"] == key:
            return str(e.get("native") or key)
    return key
