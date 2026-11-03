"""Settings schema shared by the Python harness and the C++ engine.

``config_schema.json`` (next to this file) lists every engine setting once:
canonical ``key`` (= :class:`~sherpa_embed_asr.pipeline.AsrHarnessConfig`
field), the ``json`` paths it is read from in ``configs/*.json``, the C++
option name (``native``), the C ``AsrConfig`` field (``struct``) and the
product ``default``. The C++ build embeds the same file (CMake), so both
sides read a config file the same way and start from the same defaults;
``python/tests/test_config_parity.py`` checks it.

Defaults live only here: :class:`AsrHarnessConfig` takes them through
:func:`schema_defaults`, components (``DiarizationConfig``, ``TurnOptions``)
through :func:`default`, the C++ engine and its components through
``SchemaDefault*`` (``config.hpp``). ``configs/*.json`` list only overrides.
Run ``python -m sherpa_embed_asr.config_schema`` for the table of settings.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional, TypeVar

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


def entry(name: str) -> dict[str, Any]:
    """Schema entry by canonical key, else by C++ option name."""
    for e in entries():
        if e["key"] == name:
            return e
    for e in entries():
        if e.get("native") == name:
            return e
    raise KeyError(f"config_schema.json has no setting {name!r}")


def default(name: str) -> Any:
    """Product default of a setting (canonical key or C++ option name)."""
    e = entry(name)
    if "default" not in e:
        raise KeyError(f"config_schema.json: {name!r} has no default")
    return e["default"]


def coerce(value: Any, hint: Any, key: str) -> Any:
    """JSON value → a dataclass field type (``Optional[X]`` keeps None)."""
    import typing

    args = typing.get_args(hint)
    if args and type(None) in args:
        if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "null", "off")):
            return None
        hint = next(a for a in args if a is not type(None))
    try:
        if hint is bool:
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if hint is int:
            return int(value)
        if hint is float:
            return float(value)
        if hint is str:
            return str(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"config {key!r}: cannot read {value!r} as {getattr(hint, '__name__', hint)}") from exc
    return value


T = TypeVar("T")


def schema_defaults(cls: T) -> T:
    """Class decorator (apply below ``@dataclass``): every annotated field
    that is a schema key gets the schema default. A literal default on such
    a field is an error, so the value cannot drift from the schema."""
    import typing

    hints = typing.get_type_hints(cls)
    keys = {e["key"] for e in entries()}
    for name in cls.__dict__.get("__annotations__", {}):
        if name not in keys:
            continue
        if name in cls.__dict__:
            raise TypeError(f"{cls.__name__}.{name}: default belongs in config_schema.json, not the class")
        setattr(cls, name, coerce(default(name), hints[name], name))
    return cls


def table() -> str:
    """Markdown table of every setting (docs/CONFIG.md)."""

    def show(v: Any) -> str:
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if v == "":
            return '""'
        return str(v)

    rows = [
        "| 設定ファイル（configs/*.json） | Python（AsrHarnessConfig） | C++（options / AsrConfig） | 既定 |",
        "|---|---|---|---|",
    ]
    for e in entries():
        py = e["key"] if e.get("python", True) else "—"
        cpp = e.get("native") or (f"AsrConfig.{e['struct']}" if e.get("struct") else "—")
        rows.append(f"| `{'` / `'.join(e['json'])}` | {py} | {cpp} | `{show(e.get('default'))}` |")
    return "\n".join(rows) + "\n"


def native_name(key: str) -> str:
    """C++ option name for a canonical key (or the key itself)."""
    for e in entries():
        if e["key"] == key:
            return str(e.get("native") or key)
    return key


def _main(argv: Optional[list[str]] = None) -> int:
    print(table(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
