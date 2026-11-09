#!/usr/bin/env python3
"""Minimal llama-server stand-in for tests (GET /health, POST /v1/chat/completions).

The engine starts it exactly like llama-server (``-m MODEL --port P ...``).
FAKE_LLM_MODE=echo (default): the reply is the user text with the first
character of every 【】 span replaced by 〇 (deterministic, no model needed).
FAKE_LLM_MODE=llama: real inference on the -m GGUF through llama-cpp-python.
"""

from __future__ import annotations

import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _arg(name: str, default: str = "") -> str:
    argv = sys.argv[1:]
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


MODEL = _arg("-m")
PORT = int(_arg("--port", "18770"))
MODE = os.environ.get("FAKE_LLM_MODE", "echo")
_LLM = None
if MODE == "llama":
    from llama_cpp import Llama

    _LLM = Llama(model_path=MODEL, n_ctx=2048, n_threads=int(_arg("-t", "1")), verbose=False)


def _reply(messages: list[dict], max_tokens: int) -> str:
    if _LLM is not None:
        r = _LLM.create_chat_completion(messages=messages, max_tokens=max_tokens, temperature=0.0)
        return r["choices"][0]["message"]["content"] or ""
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    return re.sub(r"【(.*?)】", lambda m: "〇" + m.group(1)[1:], user)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:  # quiet
        pass

    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        self._send(200 if self.path == "/health" else 404, {"status": "ok"})

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(n).decode("utf-8"))
        text = _reply(req.get("messages", []), int(req.get("max_tokens", 256)))
        self._send(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}}]})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
