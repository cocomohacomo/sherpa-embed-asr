"""ベンチマークアプリの画面（1 枚の HTML。実行機はオフラインなので外部の読み込みは無い）。

CSS / HTML / JS は page_assets/ の実ファイル（エディタで扱えるように Python の文字列から分離）。
オフライン制約: 外部 URL / CDN は入れない（テストが http:// を禁止する）。
"""
from __future__ import annotations

from pathlib import Path

_ASSETS = Path(__file__).resolve().parent / "page_assets"


def _read(name: str) -> str:
    return (_ASSETS / name).read_text(encoding="utf-8")


_CSS = _read("page.css")
_BODY = _read("body.html")
_JS = _read("page.js")

PAGE = (
    "<!doctype html>\n"
    '<html lang="ja">\n'
    "<head>\n"
    '<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
    "<title>sherpa-embed-asr ベンチマーク</title>\n"
    "<style>"
    + _CSS
    + "</style>\n"
    "</head>\n"
    "<body>"
    + _BODY
    + '<script>\n"use strict";\n'
    + _JS
    + "\n</script>\n</body>\n</html>\n"
)
