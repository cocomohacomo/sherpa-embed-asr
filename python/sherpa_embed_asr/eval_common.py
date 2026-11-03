"""Shared plumbing of the evaluation commands (config, overrides, output).

Every eval command (``rtf`` / ``cer`` / ``der`` / ``corpus`` / ``meeting``;
see :mod:`sherpa_embed_asr.eval`) resolves its engine config the same way:

1. ``--config`` (relative to ``--root``); a config that was named but does
   not exist is an error — it used to fall back to the defaults silently,
   so a typo measured a different configuration;
2. ``--provider`` and ``--set KEY=VALUE`` overrides, type-checked against
   :class:`~sherpa_embed_asr.pipeline.AsrHarnessConfig` (unknown keys fail);
3. ``resolve(root)`` → absolute model paths.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import typing
from pathlib import Path
from typing import Any, Iterable, Optional

DEFAULT_CONFIG = Path("configs/asr_default.json")


def parse_value(text: str) -> Any:
    """``--set`` value: int / float / bool / null, else the string."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None, "null": None}.get(text.strip().lower(), text)


def apply_overrides(cfg: Any, overrides: Iterable[str]) -> list[str]:
    """Apply ``KEY=VALUE`` strings to a harness config (in place).

    Values are coerced to the field type (``"0"`` → ``False`` for a bool
    field, ``"2"`` → ``2.0`` for a float). Returns the applied keys.
    """
    from .pipeline import _coerce

    fields = {f.name for f in dataclasses.fields(cfg) if f.init}
    hints = typing.get_type_hints(type(cfg))
    applied: list[str] = []
    for item in overrides:
        key, sep, raw = str(item).partition("=")
        key = key.strip()
        if not sep or not key:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        if key not in fields or key == "polish":
            raise ValueError(f"--set: unknown config field {key!r}")
        hint = hints[key]
        # str fields keep the text as written ("none" is a valid value).
        value = raw if hint is str else _coerce(parse_value(raw), hint, key)
        setattr(cfg, key, value)
        applied.append(key)
    return applied


# Evaluation data (downloads, generated meeting sets) lives under the root,
# never in /tmp: <root>/.cache/eval/<name> (gitignored). docs/EVAL.md.
EVAL_DATA = Path(".cache") / "eval"


def data_dir(root: Path | str, name: str) -> Path:
    """Default folder of one evaluation data set (``jvnv``, ``ja_meet`` …)."""
    return Path(root) / EVAL_DATA / name


def config_path(config: Optional[Path | str], root: Path) -> Path:
    """``config`` relative to ``root`` (absolute paths unchanged)."""
    path = Path(config) if config else DEFAULT_CONFIG
    if path.is_absolute():
        return path
    under_root = root / path
    return under_root if under_root.exists() or not path.exists() else path


def load_harness_config(
    config: Optional[Path | str],
    root: Path,
    *,
    provider: Optional[str] = None,
    overrides: Iterable[str] = (),
    resolve: bool = True,
    **fields: Any,
):
    """Config for an eval run (see the module docstring for the order).

    ``config=None`` means the default ``configs/asr_default.json``; when even
    that is missing (a bare checkout) the dataclass defaults are used.
    ``fields`` are fixed settings of the command (e.g. ``emit_partials``);
    ``--set`` overrides are applied after them.
    """
    from .pipeline import AsrHarnessConfig

    path = config_path(config, root)
    if path.is_file():
        cfg = AsrHarnessConfig.from_json(path)
    elif config is not None:
        raise FileNotFoundError(f"config not found: {path}")
    else:
        cfg = AsrHarnessConfig()
    for key, value in fields.items():
        setattr(cfg, key, value)
    if provider:
        cfg.provider = provider
    apply_overrides(cfg, overrides)
    return cfg.resolve(root) if resolve else cfg


def add_config_args(parser: argparse.ArgumentParser, *, root_default: Optional[Path] = None) -> None:
    """``--root`` / ``--config`` / ``--provider`` / ``--set`` (shared)."""
    parser.add_argument(
        "--root",
        type=Path,
        default=root_default if root_default is not None else Path.cwd(),
        help="repo / distro root for relative model and config paths",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"engine JSON config (default {DEFAULT_CONFIG.as_posix()})",
    )
    parser.add_argument("--provider", default=None, help='override provider, e.g. "cpu"')
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one config field (repeatable), e.g. --set early_commit_sec=6",
    )


def write_json(path: Optional[Path], obj: Any) -> None:
    """Write ``obj`` as UTF-8 JSON (parent folders created)."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {path}", file=sys.stderr)
