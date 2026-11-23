#!/usr/bin/env python3
"""Real-machine check of the C++ engine: speed, memory, text stages (no UI).

Runs one WAV through the C++ engine with several option sets, each in its own
process (clean memory), and writes ``real_machine_check.json`` + ``.md`` with:

* the machine (OS, CPU, cores, RAM) and the library version;
* per case: load time, ASR RTF (audio pushed as fast as it is accepted),
  peak process memory, the 正文化 scorer and its CPU time, the text-stage
  warnings, and the first finals / 正文 for a visual check.

Cases (``--cases``, comma list):

* ``base``     — 正文化 off, log-linear punctuation only (the pre-2026-11-10 text path)
* ``default``  — product defaults: 正文化 with the character n-gram, BiGRU punctuation mix
* ``lfm``      — 正文化 scored by LFM2.5 (needs llama.cpp + models/lfm; skipped otherwise)
* ``diar``     — defaults + speaker diarization (configs/asr_diarization.json)
* ``nocorr``   — defaults without the context-correction re-decode (what it costs)
* ``diar_noshare`` — ``diar`` without the shared CAM++ trunk (embed_trunk_share=0):
  its RTF on the target machine decides the default (docs/REFACTOR_REPORT.md)

With a WAV that has its reference turns beside it (``<name>.rttm``, e.g.
testdata/fixtures/ja_meeting_synth_16k.wav), the diarization cases also report
the DER (speech-trimmed reference, 0.25 s collar, after the meeting relabel).

Audio: ``--wav``, else the model's test_wavs (5 JVNV-free ReazonSpeech clips, 50 s)
joined with 0.8 s pauses and repeated ``--repeat`` times (one session), else
testdata/fixtures/mic_clip_5s.wav.

    python benchmark/real_machine_check.py --out benchmark_out/real_machine
    python\\python.exe benchmark\\real_machine_check.py --root . --out real_machine   (package)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

_BENCH = Path(__file__).resolve().parent
_ROOT = _BENCH.parent
for _p in (_ROOT / "python", _BENCH):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CASES = {
    "base": ("configs/asr_default.json", "seibunka=0;correction_suggest=0;punct_nn_model="),
    "default": ("configs/asr_default.json", ""),  # full spec: 正文化 + light correction + session terms
    "llm": ("configs/asr_default.json", "seibunka_lm=;correction_lm=llm"),
    "diar": ("configs/asr_diarization.json", ""),
    "nocorr": ("configs/asr_default.json", "correction_suggest=0"),  # default without the correction re-decode (its cost)
    "diar_noshare": ("configs/asr_diarization.json", "embed_trunk_share=0"),  # diar without the shared trunk
}


def meeting_der(events: list[dict], wav: Path | None, pcm) -> float | None:  # noqa: ANN001
    """DER of the diarization against ``<wav>.rttm`` (None without one)."""
    if wav is None or not wav.with_suffix(".rttm").is_file():
        return None
    from sherpa_embed_asr.der import parse_rttm
    from sherpa_embed_asr.der_fair import score_fair
    from sherpa_embed_asr.meeting_eval import apply_relabel

    turns, finals, relabel = [], [], []
    for ev in events:
        et = ev.get("type")
        if et == "speaker_relabel" and ev.get("final"):
            relabel = list(ev.get("segments") or [])
            continue
        t0, t1 = float(ev.get("t0") or 0.0), float(ev.get("t1") or 0.0)
        if et == "speaker" or (et == "overlap" and ev.get("spk_id")):
            turns.append((t0, t1, str(ev.get("spk_id") or "spk_0")))
        elif et == "final":
            finals.append((t0, t1, str(ev.get("spk_id") or ev.get("speaker") or "spk_0")))
    hyp = turns or finals
    if not hyp:
        return None
    if relabel:
        hyp = [(a, b, apply_relabel(a, b, s, relabel)) for a, b, s in hyp]
    return round(float(score_fair(parse_rttm(wav.with_suffix(".rttm")), hyp, pcm, sr=16000).der), 4)


def peak_rss_mb() -> float:
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.WinDLL("psapi").GetProcessMemoryInfo(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    import resource

    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 1024 if sys.platform != "darwin" else kb / 2**20


def machine() -> dict:
    info = {"os": platform.platform(), "python": platform.python_version(), "cores": os.cpu_count(),
            "cpu": platform.processor() or platform.machine()}
    try:
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(m))
            info["ram_gb"], info["ram_free_gb"] = round(m.ullTotalPhys / 2**30, 1), round(m.ullAvailPhys / 2**30, 1)
            try:
                out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                      "(Get-CimInstance Win32_Processor).Name"],
                                     capture_output=True, text=True, timeout=30).stdout.strip()
                info["cpu"] = out or info["cpu"]
            except Exception:  # noqa: BLE001
                pass
        else:
            mem = dict(line.split(":", 1) for line in open("/proc/meminfo") if ":" in line)
            info["ram_gb"] = round(int(mem["MemTotal"].split()[0]) / 2**20, 1)
            info["ram_free_gb"] = round(int(mem["MemAvailable"].split()[0]) / 2**20, 1)
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except Exception as e:  # noqa: BLE001
        info["error"] = str(e)
    return info


def load_audio(root: Path, wav: Path | None, repeat: int, sr: int):  # noqa: ANN201
    import numpy as np

    from sherpa_embed_asr.audio_io import read_wav_mono

    if wav is not None:
        return read_wav_mono(wav, sr), wav.name
    clips = sorted((root / "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/test_wavs").glob("*.wav"))
    if not clips:
        w = root / "testdata/fixtures/mic_clip_5s.wav"
        return read_wav_mono(w, sr), w.name
    gap = np.zeros(int(0.8 * sr), dtype=np.float32)
    parts = []
    for _ in range(max(1, repeat)):
        for c in clips:
            parts += [read_wav_mono(c, sr).astype(np.float32), gap]
    return np.concatenate(parts), f"test_wavs 1-{len(clips)} x{max(1, repeat)}"


def run_case(name: str, root: Path, wav: Path | None, repeat: int) -> dict:
    """Child process: one engine, one pass over the audio."""
    os.environ["SHERPA_EMBED_ASR_ROOT"] = str(root)
    from sherpa_embed_asr.native_engine import NativeStreamingAsr, find_library, load_library
    from sherpa_embed_asr.pipeline import AsrHarnessConfig

    cfg_path, options = CASES[name]
    lib = find_library(root)
    if lib is None:
        return {"case": name, "ok": False, "error": "C++ library not found"}
    version = load_library(lib).asr_version().decode("utf-8")
    cfg = AsrHarnessConfig.from_json(root / cfg_path).resolve(root)
    cfg.emit_partials = False
    events: list[dict] = []
    last_final = [0.0]

    def on_event(e: dict) -> None:
        if e.get("type") == "final":
            last_final[0] = time.perf_counter()
        events.append(e)

    rss0 = peak_rss_mb()
    eng = NativeStreamingAsr(cfg, on_event=on_event, root=root, native_options=options)
    t0 = time.perf_counter()
    eng.init()
    load = time.perf_counter() - t0
    pcm, _ = load_audio(root, wav, repeat, cfg.sample_rate)
    audio = pcm.size / float(cfg.sample_rate)
    t1 = time.perf_counter()
    for i in range(0, pcm.size, 1600):
        eng.push_pcm(pcm[i:i + 1600])
    eng.flush()
    wall = time.perf_counter() - t1
    t2 = time.perf_counter()
    eng.wait_text(timeout=300.0)
    text_wait = time.perf_counter() - t2
    status = eng.text_status()
    stats = {}
    try:
        raw = eng._read_text(eng._lib.asr_engine_stats_json)  # noqa: SLF001
        stats = json.loads(raw) if raw else {}
    except Exception:  # noqa: BLE001
        pass
    eng.close()
    der = meeting_der(events, wav, pcm) if cfg_path.endswith("diarization.json") else None
    finals = [e["text"] for e in events if e["type"] == "final"]
    norms = [e["text"] for e in events if e["type"] == "normalized"]
    warnings = sorted({f'{e.get("text")}: {e.get("warning")}' for e in events
                       if e.get("type") == "metrics" and e.get("warning")})
    if name == "llm" and (status.get("seibunka_scorer") != "llm" or status.get("correction_scorer") != "llm"):
        return {"case": name, "ok": None, "skipped": "LLM scorer unavailable (llama.cpp / models/llm)",
                "warnings": warnings}
    return {
        "case": name, "ok": bool(finals), "library": str(lib), "version": version, "options": options,
        "config": cfg_path, "audio_sec": round(audio, 1), "load_sec": round(load, 2),
        # the ASR alone: push → the last final (flush also waits for the text worker)
        "asr_rtf": round((max(last_final[0], t1) - t1) / audio, 3) if audio else None,
        "flush_rtf": round(wall / audio, 3) if audio else None, "text_wait_sec": round(text_wait, 2),
        "peak_rss_mb": round(peak_rss_mb(), 0), "rss_before_mb": round(rss0, 0),
        "seibunka": status.get("seibunka"), "seibunka_scorer": status.get("seibunka_scorer"),
        "correction": status.get("correction"), "correction_scorer": status.get("correction_scorer"),
        "correction_applied": stats.get("correction_applied"), "session_terms": stats.get("session_terms"),
        "normalized": status.get("normalized"), "text_cpu_sec": round(float(status.get("cpu_sec", 0.0)), 2),
        "text_cpu_rtf": round(float(status.get("cpu_sec", 0.0)) / audio, 3) if audio else None,
        "punct_wall_sec": stats.get("punctuation_wall_sec"), "punct_model": stats.get("punct_model"),
        "text_latency_max_sec": stats.get("text_latency_max_sec"), "text_degraded": stats.get("text_degraded"),
        "init_sec": {k: stats.get(f"init_{k}_sec") for k in ("total", "asr", "diarization", "text")},
        "audio": {k: stats.get(f"audio_{k}") for k in ("conditioning", "speech_dbfs", "gain_db", "hum_hz", "clipped")},
        "finals": len(finals), "der": der,
        "first_finals": finals[:6], "first_normalized": norms[:6], "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=_ROOT)
    ap.add_argument("--wav", type=Path, default=None, help="default: the model's test_wavs, repeated")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--cases", default="base,default,lfm,diar,nocorr")
    ap.add_argument("--out", type=Path, default=Path("benchmark_out/real_machine"))
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    root = a.root.resolve()
    wav = a.wav.resolve() if a.wav else None
    if a.child:
        print("RESULT " + json.dumps(run_case(a.child, root, wav, a.repeat), ensure_ascii=False), flush=True)
        return 0
    _, label = load_audio(root, wav, a.repeat, 16000)
    report = {"machine": machine(), "wav": label, "cases": []}
    print(json.dumps(report["machine"], ensure_ascii=False), flush=True)
    for name in [c.strip() for c in a.cases.split(",") if c.strip()]:
        if name not in CASES:
            print(f"unknown case {name}", file=sys.stderr)
            return 2
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--root", str(root), "--repeat", str(a.repeat),
               "--child", name] + (["--wav", str(wav)] if wav else [])
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=1800)
        line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
        res = json.loads(line[7:]) if line else {"case": name, "ok": False,
                                                 "error": (p.stderr or p.stdout)[-2000:]}
        report["cases"].append(res)
        print(json.dumps({k: v for k, v in res.items() if not k.startswith("first_")}, ensure_ascii=False), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "real_machine_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    m = report["machine"]
    lines = [f"# 実機チェック: {m.get('cpu')}（{m.get('cores')} スレッド、RAM {m.get('ram_gb')} GB）", "",
             f"- OS: {m.get('os')}／Python {m.get('python')}", f"- 音声: {report['wav']}", "",
             "| ケース | 結果 | 読み込み 秒 | ASR RTF | 最大メモリ MB | 正文化 | 文脈補正 | テキスト CPU RTF | 確定数 | DER | 警告 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in report["cases"]:
        ok = "スキップ" if r.get("ok") is None else ("OK" if r.get("ok") else "NG")
        sb = f"{r.get('seibunka_scorer') or 'off'}（{r.get('normalized', 0)} 件）" if "seibunka" in r else "—"
        co = (f"{r.get('correction_scorer') or 'off'}（確定 {r.get('correction_applied') or 0} 件、語 {r.get('session_terms') or 0}）"
              if "correction" in r else "—")
        lines.append(f"| {r['case']} | {ok} | {r.get('load_sec', '—')} | {r.get('asr_rtf', '—')} | "
                     f"{r.get('peak_rss_mb', '—')} | {sb} | {co} | {r.get('text_cpu_rtf', '—')} | {r.get('finals', '—')} | "
                     f"{r.get('der') if r.get('der') is not None else '—'} | "
                     f"{'; '.join(r.get('warnings', [])) or r.get('skipped', '') or r.get('error', '')[:200]} |")
    for r in report["cases"]:
        if r.get("first_finals"):
            lines += ["", f"## {r['case']}: 最初の確定 → 正文", ""]
            norms = r.get("first_normalized") or []
            for i, f in enumerate(r["first_finals"]):
                lines.append(f"- {f}" + (f" → {norms[i]}" if i < len(norms) and norms[i] != f else ""))
    (a.out / "real_machine_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {a.out / 'real_machine_check.md'}")
    return 0 if all(r.get("ok") is not False for r in report["cases"]) else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    raise SystemExit(main())
