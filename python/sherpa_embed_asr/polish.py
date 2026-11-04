"""Phase 4 async LLM post-process (off Zipformer hot path).

Realtime UI text comes only from the ASR pipeline (partial/final).
A local LLM (any llama.cpp GGUF you provide) runs asynchronously for: ケバ取り / フィラー除去 / 正文化 / 要約.

Runtime: official ``llama-server`` (≥b11938), with
``llama-cli`` / ``llama-cpp-python`` fallbacks.
See docs/PHASE4_LLM_POLISH.md.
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
from typing import Any, Callable, Optional, Sequence

from .metrics import rss_bytes

from .config_schema import default as _default

PolishDone = Callable[[dict[str, Any]], None]

# Product stages (LLM post-process). ASR never waits on these.
STAGE_KEBA = "keba"
STAGE_FILLER = "filler"
STAGE_NORMALIZE = "normalize"
STAGE_SUMMARIZE = "summarize"

_STAGE_SYSTEM = {
    STAGE_KEBA: (
        "あなたは日本語音声認識のケバ取り担当です。"
        "言い直し・言い淀み・重複・途中で止まった断片だけを取り除き、"
        "意味のある発話内容は残します。"
        "語順・固有名詞・事実は変えず、ケバ取り後の本文だけを出力し、"
        "説明は書かないでください。"
    ),
    STAGE_FILLER: (
        "あなたは日本語音声認識のフィラー除去担当です。"
        "「えー」「あー」「あのー」「まぁ」「そのー」など意味を持たない"
        "フィラー・感嘆のみを取り除きます。"
        "内容語は残し、フィラー除去後の本文だけを出力し、"
        "説明は書かないでください。"
    ),
    STAGE_NORMALIZE: (
        "あなたは日本語音声認識の正文化担当です。"
        "話し言葉を読みやすい書き言葉に整え、句読点・漢字仮名遣い・"
        "敬体/常体の揺れを整えます。"
        "話者の意図と事実・固有名詞は変えず、正文化後の本文だけを出力し、"
        "説明は書かないでください。"
    ),
    STAGE_SUMMARIZE: (
        "あなたは日本語の会議・発話ログの要約担当です。"
        "与えられた認識テキストを簡潔に要約し、箇条書きを優先します。"
        "推測で事実を足さず、要約本文だけを出力し、説明は書かないでください。"
    ),
}

# Legacy a/b/c → product stages (ABI / CLI compat).
_STAGE_ALIASES = {
    "a": STAGE_KEBA,
    "b": STAGE_FILLER,
    "c": STAGE_NORMALIZE,
    "seibun": STAGE_NORMALIZE,
    "summary": STAGE_SUMMARIZE,
}

# Named presets expand to per-final stage chains (summarize is separate).
_PRESET_STAGES: dict[str, tuple[str, ...]] = {
    "keba": (STAGE_KEBA,),
    "filler": (STAGE_FILLER,),
    "normalize": (STAGE_NORMALIZE,),
    "seibun": (STAGE_NORMALIZE,),
    "a": (STAGE_KEBA,),
    "b": (STAGE_FILLER,),
    "c": (STAGE_NORMALIZE,),
    # Typical realtime product: clean finals async without waiting ASR.
    "clean": (STAGE_KEBA, STAGE_FILLER),
    "formal": (STAGE_KEBA, STAGE_FILLER, STAGE_NORMALIZE),
}


def normalize_stage(name: str) -> str:
    """Map alias / legacy level to a canonical stage id."""
    key = (name or "").strip().lower()
    if key in _STAGE_SYSTEM:
        return key
    return _STAGE_ALIASES.get(key, STAGE_KEBA)


def resolve_stages(
    polish_level: str,
    configured: Sequence[str] | None = None,
) -> list[str]:
    """Resolve per-final LLM stages (excludes summarize).

    ``configured`` (JSON ``polish.stages``) wins when non-empty.
    ``summarize`` alone is not a per-final chain — use summarize hooks.
    """
    if configured:
        out = [
            normalize_stage(s)
            for s in configured
            if str(s).strip()
            and normalize_stage(s) != STAGE_SUMMARIZE
        ]
        return out or [STAGE_KEBA]
    level = (polish_level or "off").strip().lower()
    if level in ("off", "", "none", "summarize", "summary"):
        return []
    if level in _PRESET_STAGES:
        return list(_PRESET_STAGES[level])
    return [normalize_stage(level)]


def polish_wants_worker(polish_level: str, cfg: "PolishConfig") -> bool:
    """True when any LLM post-process (incl. summarize-only) is enabled."""
    level = (polish_level or "off").strip().lower()
    if level not in ("off", "", "none"):
        return True
    if cfg.stages:
        return True
    if cfg.summarize_every_finals > 0 or cfg.summarize_on_flush:
        return True
    return False

# Oldest official llama.cpp build this was tested with.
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
    """Async LLM post-process knobs (JSON ``polish`` + top-level level).

    No model is bundled or preselected: put a llama.cpp GGUF at ``gguf_path``
    (or set ``ASR_POLISH_GGUF``) to enable it.
    """

    family: str = "llm"
    runtime: str = "gguf"
    model_id: str = ""
    gguf_path: str = "models/polish/polish.gguf"
    # Empty → auto-discover tools/llama.cpp/llama-server(.exe)
    llama_cli_path: str = ""
    llama_server_path: str = ""
    residency: str = _default("polish_residency")
    n_threads: int = 2
    n_ctx: int = 2048
    max_tokens: int = 256
    max_tokens_summarize: int = 512
    idle_unload_sec: float = _default("polish_idle_unload_sec")
    # Soft RSS ceiling before load; 0 disables. Exceed → skip request.
    max_rss_bytes: int = 0
    temperature: float = 0.2
    # Explicit per-final chain; empty → derive from polish_level preset.
    stages: list[str] = field(default_factory=list)
    # Summarize is windowed (not each final unless every_finals=1).
    summarize_every_finals: int = 0
    summarize_on_flush: bool = False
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
        raw_stages = data.get("stages", [])
        stages: list[str] = []
        if isinstance(raw_stages, list):
            stages = [str(s) for s in raw_stages]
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
            max_tokens_summarize=int(
                data.get(
                    "max_tokens_summarize",
                    cls.max_tokens_summarize,
                )
            ),
            idle_unload_sec=float(
                data.get("idle_unload_sec", cls.idle_unload_sec)
            ),
            max_rss_bytes=int(data.get("max_rss_bytes", cls.max_rss_bytes)),
            temperature=float(data.get("temperature", cls.temperature)),
            stages=stages,
            summarize_every_finals=int(
                data.get(
                    "summarize_every_finals",
                    cls.summarize_every_finals,
                )
            ),
            summarize_on_flush=bool(
                data.get(
                    "summarize_on_flush",
                    cls.summarize_on_flush,
                )
            ),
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
            max_tokens_summarize=self.max_tokens_summarize,
            idle_unload_sec=self.idle_unload_sec,
            max_rss_bytes=self.max_rss_bytes,
            temperature=self.temperature,
            stages=list(self.stages),
            summarize_every_finals=self.summarize_every_finals,
            summarize_on_flush=self.summarize_on_flush,
            server_ready_sec=self.server_ready_sec,
            request_timeout_sec=self.request_timeout_sec,
            server_host=self.server_host,
            server_port=self.server_port,
        )


@dataclass
class _Job:
    text: str
    stages: list[str]
    context: str
    t0: float
    t1: float
    on_done: Optional[PolishDone]
    emit_each_stage: bool = True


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
class LlmPolishWorker:
    """Background queue + lazy GGUF load/unload for LLM polish."""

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
        if self.config.family.lower() != "llm":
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
            name="llm-polish",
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
        """Block until every queued job has finished (best-effort timeout).

        Waits for the job being generated too, not only for an empty queue
        (the last summary used to be cut off by close()).
        """
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if self._queue.unfinished_tasks == 0:
                return
            if self._thread is None or not self._thread.is_alive():
                return  # nothing will consume the queue
            time.sleep(0.05)

    def request(
        self,
        text: str,
        level: str = STAGE_KEBA,
        *,
        stages: Sequence[str] | None = None,
        context: str = "",
        t0: float = 0.0,
        t1: float = 0.0,
        on_done: Optional[PolishDone] = None,
        emit_each_stage: bool = True,
    ) -> bool:
        """Enqueue async LLM stages. Never blocks the ASR hot path.

        ``level`` may be a stage, legacy a/b/c, or preset (clean/formal).
        Explicit ``stages`` overrides ``level`` expansion.
        """
        if stages is not None:
            chain = [
                normalize_stage(s)
                for s in stages
                if str(s).strip()
            ]
        else:
            chain = resolve_stages(level, None)
            if not chain and normalize_stage(level) == STAGE_SUMMARIZE:
                chain = [STAGE_SUMMARIZE]
        if not chain:
            return False
        text = (text or "").strip()
        if not text:
            return False
        if not self.available():
            return False
        self.start()
        self._queue.put(
            _Job(
                text=text,
                stages=chain,
                context=context or "",
                t0=t0,
                t1=t1,
                on_done=on_done,
                emit_each_stage=emit_each_stage,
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
        try:
            self._wait_server_ready(port)
        except Exception:
            # Never reuse a server that did not come up (next job retries).
            with self._lock:
                self._stop_server_locked()
            raise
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
                    f"need ≥b{_MIN_LLAMA_BUILD}"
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
                self._queue.task_done()
                break
            try:
                self._run_job(job)
            except Exception:  # noqa: BLE001 — e.g. on_done raised: keep serving
                pass
            finally:
                self._last_used = time.perf_counter()
                self._queue.task_done()
        self.unload()

    def _emit_job_event(
        self,
        job: _Job,
        *,
        stage: str,
        original: str,
        text: str,
        error: str | None = None,
        stages_applied: list[str] | None = None,
    ) -> None:
        event: dict[str, Any] = {
            "type": "summary" if stage == STAGE_SUMMARIZE else "polished",
            "stage": stage,
            "level": stage,  # compat with older harness filters
            "original": original,
            "text": text,
            "t0": job.t0,
            "t1": job.t1,
            "backend": self._backend,
            "model_id": self.config.model_id,
            "family": self.config.family,
            "async": True,
            "hot_path": False,
        }
        if stages_applied is not None:
            event["stages_applied"] = stages_applied
        if error:
            event["error"] = error
        if job.on_done is not None:
            try:
                job.on_done(event)
            except Exception:
                pass

    def _run_job(self, job: _Job) -> None:
        current = job.text
        applied: list[str] = []
        for stage in job.stages:
            try:
                current = self._generate_stage(
                    stage,
                    current,
                    context=job.context,
                    fallback=current,
                )
                applied.append(stage)
                if job.emit_each_stage or stage == job.stages[-1]:
                    self._emit_job_event(
                        job,
                        stage=stage,
                        original=job.text,
                        text=current,
                        stages_applied=list(applied),
                    )
            except Exception as exc:  # noqa: BLE001 — fail-open
                self._emit_job_event(
                    job,
                    stage=stage,
                    original=job.text,
                    text=current,
                    error=f"{type(exc).__name__}:{exc}",
                    stages_applied=list(applied),
                )
                break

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

    def _generate_stage(
        self,
        stage: str,
        text: str,
        *,
        context: str = "",
        fallback: str,
    ) -> str:
        stage = normalize_stage(stage)
        system = _STAGE_SYSTEM[stage]
        user = text
        if context.strip():
            if stage == STAGE_SUMMARIZE:
                user = (
                    f"これまでの発話:\n{context.strip()}\n\n"
                    f"直近:\n{text}"
                )
            else:
                user = (
                    f"直前の文脈:\n{context.strip()}\n\n"
                    f"認識結果:\n{text}"
                )
        max_tokens = (
            self.config.max_tokens_summarize
            if stage == STAGE_SUMMARIZE
            else self.config.max_tokens
        )
        errors: list[str] = []
        if self._server_bin() is not None:
            try:
                return self._generate_server(
                    system, user, fallback, max_tokens=max_tokens
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"server:{exc}")
                self.unload()
        if self._cli_bin() is not None:
            try:
                return self._generate_cli(
                    system, user, fallback, max_tokens=max_tokens
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"cli:{exc}")
        if _llama_cpp_importable():
            return self._generate_llama_cpp(
                system, user, fallback, max_tokens=max_tokens
            )
        raise RuntimeError(
            "no LLM polish backend succeeded: " + "; ".join(errors)
        )

    def _generate_server(
        self,
        system: str,
        user: str,
        fallback: str,
        *,
        max_tokens: int | None = None,
    ) -> str:
        port = self._ensure_server()
        body = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.config.temperature,
            "max_tokens": int(
                max_tokens
                if max_tokens is not None
                else self.config.max_tokens
            ),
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
        *,
        max_tokens: int | None = None,
    ) -> str:
        cli = self._cli_bin()
        assert cli is not None
        self._check_rss()
        n_predict = int(
            max_tokens if max_tokens is not None else self.config.max_tokens
        )
        cmd = [
            str(cli),
            "-m",
            self.config.gguf_path,
            "-sys",
            system,
            "-p",
            user,
            "-n",
            str(n_predict),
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
        *,
        max_tokens: int | None = None,
    ) -> str:
        llm = self._ensure_llm()
        n_tok = int(
            max_tokens if max_tokens is not None else self.config.max_tokens
        )
        try:
            out = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=self.config.temperature,
                max_tokens=n_tok,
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
                max_tokens=n_tok,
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
) -> Optional[LlmPolishWorker]:
    """Return a worker when GGUF polish can run; else None."""
    resolved = cfg.resolve(root or Path.cwd())
    worker = LlmPolishWorker(config=resolved)
    if not worker.available():
        return None
    return worker
