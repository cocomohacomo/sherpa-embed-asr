"""JSON rows → offline HTML report for the distro benchmark UI."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def write_html_report(
    rows: list[dict[str, Any]],
    out: Path,
    source_wav: str = "",
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row.keys()})
    head = "".join(f"<th>{html.escape(k)}</th>" for k in keys)
    body_rows = []
    for row in rows:
        cells = "".join(
            f"<td>{html.escape('' if row.get(k) is None else str(row.get(k)))}</td>"
            for k in keys
        )
        body_rows.append(f"<tr>{cells}</tr>")
    body = "\n".join(body_rows)
    payload = html.escape(json.dumps(rows, ensure_ascii=False, indent=2))
    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="utf-8"/>
  <title>sherpa-embed-asr benchmark</title>
  <style>
    body {{ font-family: "Segoe UI", "Hiragino Sans", sans-serif;
           margin: 2rem; background: #f7f5f1; color: #1b1b1b; }}
    h1 {{ font-size: 1.4rem; }}
    table {{ border-collapse: collapse; width: 100%; background: #fff; }}
    th, td {{ border: 1px solid #ccc; padding: 0.4rem 0.6rem;
              font-size: 0.85rem; vertical-align: top; }}
    th {{ background: #ebe6dc; }}
    pre {{ background: #fff; border: 1px solid #ddd; padding: 1rem;
           overflow: auto; }}
  </style>
</head>
<body>
  <h1>sherpa-embed-asr × suite 比較レポート</h1>
  <p>WAV: {html.escape(source_wav)}</p>
  <p>基準: whisper-diarization-suite / 本ライブラリ: Zipformer simulate-streaming</p>
  <table>
    <thead><tr>{head}</tr></thead>
    <tbody>
{body}
    </tbody>
  </table>
  <h2>Raw JSON</h2>
  <pre>{payload}</pre>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
