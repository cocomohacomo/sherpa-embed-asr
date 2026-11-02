"""corpus_eval.fetch: a complete cache needs no network (CI on Hub outages)."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from sherpa_embed_asr import corpus_eval


def _cache(tmp: str, n: int) -> Path:
    root = Path(tmp)
    rows = []
    for i in range(n):
        (root / f"{i:06d}.wav").write_bytes(b"RIFF")
        rows.append({"id": f"{i:06d}", "path": f"{i:06d}.wav", "text": "あ", "sec": 1.0})
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root


def _outage(url: str, tries: int = 5) -> bytes:
    raise urllib.error.HTTPError(url, 503, "Service Temporarily Unavailable", None, None)


class FetchCacheTests(unittest.TestCase):
    def test_same_request_uses_the_cache_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _cache(tmp, 4)
            req = {"dataset": corpus_eval.DEFAULT_DATASET, "split": "test", "config": "default", "count": 4, "block": 2}
            (root / "fetch.json").write_text(json.dumps(req), encoding="utf-8")
            with mock.patch.object(corpus_eval, "_get", side_effect=AssertionError("network used")):
                self.assertEqual(corpus_eval.fetch(root, count=4, block=2), root / "manifest.jsonl")

    def test_outage_with_a_complete_cache_is_a_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _cache(tmp, 4)  # cache made before fetch.json existed
            with mock.patch.object(corpus_eval, "_get", side_effect=_outage):
                self.assertEqual(corpus_eval.fetch(root, count=4, block=2), root / "manifest.jsonl")

    def test_outage_with_an_incomplete_cache_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _cache(tmp, 2)
            with mock.patch.object(corpus_eval, "_get", side_effect=_outage):
                with self.assertRaises(urllib.error.HTTPError):
                    corpus_eval.fetch(root, count=4, block=2)


if __name__ == "__main__":
    unittest.main()
