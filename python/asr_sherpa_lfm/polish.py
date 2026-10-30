"""Phase 4 async LFM3 text polish (off Zipformer hot path).

Runs LiquidAI/LFM3-1.7B GGUF via official ``llama-server`` (≥b11938;
arch ``lfm3``), with ``llama-cli`` / ``llama-cpp-python`` fallbacks.
See docs/PHASE4_LFM3_POLISH.md.
"""

from __future__ import annotations

import json
import os
import queue
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .metrics import rss_bytes

PolishDone = Callable[[dict[str, Any]], None]

_LEVEL_SYSTEM = {
    "a": (
        "あなたは日本語音声認識の軽い校正者です。"
        "句読点と仮名・漢字の表記を整えるだけにし、意味・語順・固有名詞は変えません。"
        "校正後の本文だけを出力し、説明は書かないでください。"
    ),
    "b": (
        "あなたは日本語音声認識の校正者です。"
        "文法・敬語・明らかな聞き間違いを直し、意味は保ちます。"
        "校正後の本文だけを出力し、説明は書かないでください。"
    ),
    "c": (
        "あなたは日本語音声認識結果のリライト担当です。"
        "読みやすさのために言い回しを整えてよいが、話者と事実は変えません。"
        "リライト後の本文だけを出力し、説明は書かないでください。"
    ),
}

# Official binary that first shipped LFM3 arch support.
_MIN_LLAMA_BUILD = 11938
_THINK_CLOSE = re.compile(
    r"</(?:think|thinking|redacted[_-]thinking)>",
    re.IGNORECASE,
)
_THINK_BLOCK = re.compile(
    r"<think\b[^>]*>.*?</(?:think|thinking|redacted[_-]thinking)>",
    re.IGNORECASE | re.DOTALL,
)
_BANNER_LINE = re.compile(
    r"^(?:Loading model|build\s*:|model\s*:|ftype\s*:|"
    r"modalities\s*:|using custom|available commands|"
    r"/exit|/regen|/clear|/read|/glob|\[ Prompt:|Exiting|"
    r"▄|█|▀|\[Start thinking\])",
    re.IGNORECASE,
)


@dataclass
class PolishConfig:
    """LFM3 polish knobs (JSON ``polish`` object + top-level level)."""

    family: str = "lfm3"
    runtime: str = "gguf"
    model_id: str = "LiquidAI/LFM3-1.7B"
    gguf_path: str = "models/polish/LFM3-1.7B-Q4_K_M.gguf"
    # Empty → auto-discover tools/llama.cpp/llama-server(.exe)
    llama_cli_path: str = ""
    llama_server_path: str = ""
    residency: str = "lazy_unload"
    n_threads: int = 2
    n_ctx: int = 2048
    max_tokens: int = 256
    idle_unload_sec: float = 45.0
    # Soft RSS ceiling before load; 0 disables. Exceed → skip request.
    max_rss_bytes: int = 0
    temperature: float = 0.2
    # Server / CLI timeouts.
    server_ready_sec: float = 120.0
    request_timeout_sec: float = 180.0
    server_host: str = "127.0.0.1"
    server_port: int = 0  # 0 = ephemeral

    @classmethod
    def from_json_obj(
        cls,
        data: dict[str, Any] | None,
        *,
        residency: str = "lazy_unload",
    ) -> "PolishConfig":
        data = data or {}
        return cls(
            family=str(data.get("family", cls.family)),
            runtime=str(data.get("runtime", cls.runtime)),
            model_id=str(data.get("model_id", cls.model_id)),
            gguf_path=str(
                data.get(
                    "gguf_path",
                    data.get("gguf_file", cls.gguf_path),
                )
            ),
            llama_cli_path=str(
                data.get("llama_cli_path", cls.llama_cli_path)
            ),
            llama_server_path=str(
                data.get("llama_server_path", cls.llama_server_path)
            ),
            residency=str(data.get("residency", residency)),
            n_threads=int(data.get("n_threads", cls.n_threads)),
            n_ctx=int(data.get("n_ctx", cls.n_ctx)),
            max_tokens=int(data.get("max_tokens", cls.max_tokens)),
            idle_unload_sec=float(
                data.get("idle_unload_sec", cls.idle_unload_sec)
            ),
            max_rss_bytes=int(data.get("max_rss_bytes", cls.max_rss_bytes)),
            temperature=float(data.get("temperature", cls.temperature)),
            server_ready_sec=float(
                data.get("server_ready_sec", cls.server_ready_sec)
            ),
            request_timeout_sec=float(
                data.get(
                    "request_timeout_sec",
                    data.get("cli_timeout_sec", cls.request_timeout_sec),
                )
            ),
            server_host=str(data.get("server_host", cls.server_host)),
            server_port=int(data.get("server_port", cls.server_port)),
        )

    def resolve(self, root: Path) -> "PolishConfig":
        path = Path(self.gguf_path)
        if not path.is_absolute():
            if path.parent == Path("."):
                path = root / "models" / "polish" / path.name
            else:
                path = root / path
        cli = _resolve_bin(
            self.llama_cli_path,
            root,
            ("llama-cli.exe", "llama-cli"),
        )
        server = _resolve_bin(
            self.llama_server_path,
            root,
            ("llama-server.exe", "llama-server"),
        )
        return PolishConfig(
            family=self.family,
            runtime=self.runtime,
            model_id=self.model_id,
            gguf_path=str(path.resolve()),
            llama_cli_path=cli,
            llama_server_path=server,
            residency=self.residency,
            n_threads=self.n_threads,
            n_ctx=self.n_ctx,
            max_tokens=self.max_tokens,
            idle_unload_sec=self.idle_unload_sec,
            max_rss_bytes=self.max_rss_bytes,
            temperature=self.temperature,
            server_ready_sec=self.server_ready_sec,
            request_timeout_sec=self.request_timeout_sec,
            server_host=self.server_host,
            server_port=self.server_port,
        )


@dataclass
class _Job:
    text: str
    level: str
    context: str
    t0: float
    t1: float
    on_done: Optional[PolishDone]


def _resolve_bin(
    configured: str,
    root: Path,
    names: tuple[str, ...],
) -> str:
    if configured:
        p = Path(configured)
        if not p.is_absolute():
            p = root / p
        return str(p.resolve()) if p.is_file() else configured
    found = find_llama_bin(root, names)
    return str(found) if found is not None else ""


def find_llama_bin(
    root: Path | None,
    names: tuple[str, ...],
) -> Optional[Path]:
    """Locate a llama.cpp binary under tools/ or PATH."""
    env_map = {
        "llama-server.exe": "ASR_LLAMA_SERVER",
        "llama-server": "ASR_LLAMA_SERVER",
        "llama-cli.exe": "ASR_LLAMA_CLI",
        "llama-cli": "ASR_LLAMA_CLI",
    }
    for name in names:
        env = os.environ.get(env_map.get(name, ""), "").strip()
        if env:
            p = Path(env)
            if p.is_file():
                return p.resolve()
    roots: list[Path] = []
    if root is not None:
        roots.append(root)
    cwd = Path.cwd()
    roots.extend([cwd, cwd.parent])
    for base in roots:
        for name in names:
            cand = base / "tools" / "llama.cpp" / name
            if cand.is_file():
                return cand.resolve()
    for name in names:
        which = _which(name)
        if which is not None:
            return which
    return None


def find_llama_cli(root: Path | None = None) -> Optional[Path]:
    """Locate ``llama-cli`` under tools/ or PATH."""
    return find_llama_bin(root, ("llama-cli.exe", "llama-cli"))


def find_llama_server(root: Path | None = None) -> Optional[Path]:
    """Locate ``llama-server`` under tools/ or PATH."""
    return find_llama_bin(root, ("llama-server.exe", "llama-server"))


def _which(name: str) -> Optional[Path]:
    path = os.environ.get("PATH", "")
    for part in path.split(os.pathsep):
        if not part:
            continue
        cand = Path(part) / name
        if cand.is_file():
            return cand.resolve()
    return None


def _llama_cpp_importable() -> bool:
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        return False
    return True


def _pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@dataclass
class Lfm3PolishWorker:
    """Background queue + lazy GGUF load/unload for LFM3 polish."""

    config: PolishConfig
    _queue: queue.Queue = field(default_factory=queue.Queue, init=False)
    _thread: Optional[threading.Thread] = field(
        default=None, init=False, repr=False
    )
    _stop: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )
    _llm: Any = field(default=None, init=False, repr=False)
    _server: Optional[subprocess.Popen[Any]] = field(
        default=None, init=False, repr=False
    )
    _server_port: int = field(default=0, init=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _last_used: float = field(default=0.0, init=False)
    _backend: str = field(default="none", init=False)

    def available(self) -> bool:
        """True when GGUF exists and a runner is present."""
        if self.config.family.lower() != "lfm3":
            return False
        if self.config.runtime.lower() != "gguf":
            return False
        if not Path(self.config.gguf_path).is_file():
            return False
        if self._server_bin() is not None:
            return True
        if self._cli_bin() is not None:
            return True
        return _llama_cpp_importable()

    def _server_bin(self) -> Optional[Path]:
        if self.config.llama_server_path:
            p = Path(self.config.llama_server_path)
            if p.is_file():
                return p
        return find_llama_server()

    def _cli_bin(self) -> Optional[Path]:
        if self.config.llama_cli_path:
            p = Path(self.config.llama_cli_path)
            if p.is_file():
                return p
        return find_llama_cli()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="lfm3-polish",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=60.0)
            self._thread = None
        self.unload()

    def unload(self) -> None:
        with self._lock:
            self._llm = None
            self._stop_server_locked()
            if self._backend != "none":
                # Keep last known backend label for events after unload.
                pass

    def _stop_server_locked(self) -> None:
        proc = self._server
        self._server = None
        self._server_port = 0
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=8.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def flush(self, timeout: float = 120.0) -> None:
        """Block until the queue drains (best-effort)."""
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if self._queue.empty():
                return
            time.sleep(0.05)

    def request(
        self,
        text: str,
        level: str,
        *,
        context: str = "",
        t0: float = 0.0,
        t1: float = 0.0,
        on_done: Optional[PolishDone] = None,
    ) -> bool:
        """Enqueue polish. Returns False if unavailable / empty text."""
        level = (level or "a").lower()
        if level not in _LEVEL_SYSTEM:
            level = "a"
        text = (text or "").strip()
        if not text:
            return False
        if not self.available():
            return False
        self.start()
        self._queue.put(
            _Job(
                text=text,
                level=level,
                context=context or "",
                t0=t0,
                t1=t1,
                on_done=on_done,
            )
        )
        return True

    def _check_rss(self) -> None:
        if self.config.max_rss_bytes <= 0:
            return
        cur = rss_bytes()
        if cur and cur > self.config.max_rss_bytes:
            raise RuntimeError(
                f"RSS {cur} exceeds polish max_rss_bytes "
                f"{self.config.max_rss_bytes}; skip load"
            )

    def _ensure_server(self) -> int:
        with self._lock:
            if self._server is not None and self._server.poll() is None:
                return self._server_port
            self._check_rss()
            bin_path = self._server_bin()
            if bin_path is None:
                raise RuntimeError("llama-server binary not found")
            port = self.config.server_port or _pick_free_port(
                self.config.server_host
            )
            cmd = [
                str(bin_path),
                "-m",
                self.config.gguf_path,
                "--host",
                self.config.server_host,
                "--port",
                str(port),
                "-c",
                str(self.config.n_ctx),
                "-t",
                str(self.config.n_threads),
                "--jinja",
                "--reasoning",
                "off",
                "--no-reasoning-preserve",
                "--log-disable",
            ]
            self._server = subprocess.Popen(
                cmd,
                cwd=str(bin_path.parent),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._server_port = port
            self._backend = "llama_server_gguf"
        self._wait_server_ready(port)
        return port

    def _wait_server_ready(self, port: int) -> None:
        url = f"http://{self.config.server_host}:{port}/health"
        deadline = time.perf_counter() + self.config.server_ready_sec
        last_err = ""
        while time.perf_counter() < deadline:
            with self._lock:
                proc = self._server
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early (code {proc.returncode}); "
                    f"need ≥b{_MIN_LLAMA_BUILD} for LFM3"
                )
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
            time.sleep(0.25)
        raise RuntimeError(
            f"llama-server not ready on {url}: {last_err}"
        )

    def _ensure_llm(self) -> Any:
        with self._lock:
            if self._llm is not None:
                return self._llm
            self._check_rss()
            from llama_cpp import Llama

            self._llm = Llama(
                model_path=self.config.gguf_path,
                n_ctx=self.config.n_ctx,
                n_threads=self.config.n_threads,
                verbose=False,
            )
            self._backend = "llama_cpp_gguf"
            self._last_used = time.perf_counter()
            return self._llm

    def _run(self) -> None:
        while not self._stop.is_set():
            timeout = max(0.5, float(self.config.idle_unload_sec) / 3.0)
            try:
                job = self._queue.get(timeout=timeout)
            except queue.Empty:
                self._maybe_unload_idle()
                continue
            if job is None:
                break
            assert isinstance(job, _Job)
            try:
                polished = self._generate(job)
                event = {
                    "type": "polished",
                    "level": job.level,
                    "original": job.text,
                    "text": polished,
                    "t0": job.t0,
                    "t1": job.t1,
                    "backend": self._backend,
                    "model_id": self.config.model_id,
                    "family": self.config.family,
                }
            except Exception as exc:  # noqa: BLE001 — fail-open
                event = {
                    "type": "polished",
                    "level": job.level,
                    "original": job.text,
                    "text": job.text,
                    "t0": job.t0,
                    "t1": job.t1,
                    "backend": self._backend,
                    "error": f"{type(exc).__name__}:{exc}",
                }
            if job.on_done is not None:
                try:
                    job.on_done(event)
                except Exception:
                    pass
            self._last_used = time.perf_counter()
            self._queue.task_done()
        self.unload()

    def _maybe_unload_idle(self) -> None:
        if self.config.residency != "lazy_unload":
            return
        if self._last_used <= 0:
            return
        if (time.perf_counter() - self._last_used) < self.config.idle_unload_sec:
            return
        with self._lock:
            idle = self._llm is not None or self._server is not None
        if idle:
            self.unload()

    def _generate(self, job: _Job) -> str:
        system = _LEVEL_SYSTEM[job.level]
        user = job.text
        if job.context.strip():
            user = (
                f"直前の文脈:\n{job.context.strip()}\n\n"
                f"認識結果:\n{job.text}"
            )
        errors: list[str] = []
        if self._server_bin() is not None:
            try:
                return self._generate_server(system, user, job.text)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"server:{exc}")
                self.unload()
        if self._cli_bin() is not None:
            try:
                return self._generate_cli(system, user, job.text)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"cli:{exc}")
        if _llama_cpp_importable():
            return self._generate_llama_cpp(system, user, job.text)
        raise RuntimeError(
            "no LFM3 polish backend succeeded: " + "; ".join(errors)
        )

    def _generate_server(
        self,
        system: str,
        user: str,
        fallback: str,
    ) -> str:
        port = self._ensure_server()
        body = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"http://{self.config.server_host}:{port}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                req,
                timeout=self.config.request_timeout_sec,
            ) as resp:
                payload = json.load(resp)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"llama-server HTTP {exc.code}: {detail[:400]}"
            ) from exc
        choice = payload["choices"][0]["message"]
        text = choice.get("content") or ""
        self._backend = "llama_server_gguf"
        return _clean_output(str(text), fallback=fallback)

    def _generate_cli(
        self,
        system: str,
        user: str,
        fallback: str,
    ) -> str:
        cli = self._cli_bin()
        assert cli is not None
        self._check_rss()
        cmd = [
            str(cli),
            "-m",
            self.config.gguf_path,
            "-sys",
            system,
            "-p",
            user,
            "-n",
            str(self.config.max_tokens),
            "-c",
            str(self.config.n_ctx),
            "-t",
            str(self.config.n_threads),
            "--temp",
            str(self.config.temperature),
            "-st",
            "--jinja",
            "--reasoning",
            "off",
            "--reasoning-budget",
            "0",
            "--no-display-prompt",
            "--log-disable",
        ]
        self._backend = "llama_cli_gguf"
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.config.request_timeout_sec,
            cwd=str(cli.parent),
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"llama-cli exit {proc.returncode} "
                f"(need ≥b{_MIN_LLAMA_BUILD}): {err[:500]}"
            )
        return _parse_cli_stdout(proc.stdout or "", user, fallback)

    def _generate_llama_cpp(
        self,
        system: str,
        user: str,
        fallback: str,
    ) -> str:
        llm = self._ensure_llm()
        try:
            out = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            choice = out["choices"][0]["message"]["content"]
            return _clean_output(str(choice or ""), fallback=fallback)
        except Exception:
            prompt = (
                f"<|im_start|>system\n{system}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            out = llm(
                prompt,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                stop=["<|im_end|>", "<|im_start|>"],
            )
            text = out["choices"][0]["text"]
            return _clean_output(str(text or ""), fallback=fallback)


def _parse_cli_stdout(raw: str, user: str, fallback: str) -> str:
    text = raw.replace("\r\n", "\n")
    # Prefer content after thinking close tags.
    parts = _THINK_CLOSE.split(text)
    if len(parts) > 1:
        text = parts[-1]
    lines_out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if _BANNER_LINE.search(s):
            continue
        if s.startswith(">"):
            # Echo of the user prompt in chat UI.
            continue
        if s in (user, user.strip()):
            continue
        lines_out.append(s)
    return _clean_output("\n".join(lines_out), fallback=fallback)


def _clean_output(text: str, *, fallback: str) -> str:
    cleaned = text.strip().strip('"').strip("'")
    cleaned = _THINK_BLOCK.sub("", cleaned).strip()
    cleaned = _THINK_CLOSE.sub("", cleaned).strip()
    if not cleaned:
        return fallback
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return fallback
    if len(lines) > 1 and (
        lines[0].endswith("：")
        or lines[0].endswith(":")
        or "校正" in lines[0][:20]
    ):
        lines = lines[1:]
    return "\n".join(lines).strip() or fallback


def build_polish_worker(
    cfg: PolishConfig,
    *,
    root: Path | None = None,
) -> Optional[Lfm3PolishWorker]:
    """Return a worker when LFM3 GGUF polish can run; else None."""
    resolved = cfg.resolve(root or Path.cwd())
    worker = Lfm3PolishWorker(config=resolved)
    if not worker.available():
        return None
    return worker
