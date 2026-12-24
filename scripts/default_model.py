#!/usr/bin/env python3
"""The default speech model, for shell scripts and workflows: read from
python/sherpa_embed_asr/config_schema.json, the one place that names it.

    python3 scripts/default_model.py dir      # models/<name>
    python3 scripts/default_model.py name     # <name>
    python3 scripts/default_model.py files    # encoder decoder joiner tokens, one per line

Standard library only (runs before anything is installed). Python code uses
sherpa_embed_asr.install_root.asr_model_dir / ASR_MODEL_FILES, PowerShell scripts\\windows\\default_model.ps1.
"""

import json
import sys
from pathlib import Path

SCHEMA = Path(__file__).resolve().parents[1] / "python" / "sherpa_embed_asr" / "config_schema.json"


def main() -> int:
    d = {e["key"]: e.get("default") for e in json.loads(SCHEMA.read_text(encoding="utf-8"))["entries"]}
    out = {"dir": [d["model_dir"]], "name": [d["model_dir"].rsplit("/", 1)[-1]],
           "files": [d[k] for k in ("encoder", "decoder", "joiner", "tokens")]}
    if len(sys.argv) != 2 or sys.argv[1] not in out:
        print(__doc__, file=sys.stderr)
        return 2
    sys.stdout.buffer.write(("\n".join(out[sys.argv[1]]) + "\n").encode())  # no \r\n on Windows
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
