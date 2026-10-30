# Phase 4 — LFM polish (LFM3 family)

**Decision (2026-10-30):** ASR post-process uses the **LFM3** family, not LFM2.5.

## Architecture (hard split)

| Path | Responsibility | Latency | Events |
|------|----------------|---------|--------|
| **ASR (Zipformer + VAD)** | Realtime recognition only | Hot path | `partial`, `final` (+ optional `speaker` / `turn`) |
| **LFM3 (async)** | ケバ取り → フィラー除去 → 正文化 → 要約 | Off hot path (`lazy_unload`) | `polished` / `summary` |

- Realtime UI **must** show Zipformer `partial`/`final` immediately.
- LFM **must not** block `asr_engine_push_pcm` / decode; fail-open on errors.
- Product residency: `polish_residency: lazy_unload`.

## LFM stages

| Stage | JP | Intent |
|-------|-----|--------|
| `keba` | ケバ取り | 言い直し・重複・途切れ断片の除去 |
| `filler` | フィラー除去 | 「えー」「あのー」等の無意味フィラー除去 |
| `normalize` | 正文化 | 話し言葉→読みやすい書き言葉 |
| `summarize` | 要約 | 窓内テキストの要約（final ごとではない） |

### Presets (`polish_level`)

| Value | Per-final chain | Notes |
|-------|-----------------|-------|
| `off` | — | ASR only |
| `keba` / `a` | keba | Legacy `a` = keba |
| `filler` / `b` | filler | Legacy `b` = filler |
| `normalize` / `c` / `seibun` | normalize | Legacy `c` = normalize |
| `clean` | keba → filler | Typical live cleanup |
| `formal` | keba → filler → normalize | Written form |
| `summarize` | — | Window summarize (`summarize_on_flush` / every N) |

Override chain with JSON `polish.stages: ["keba","filler","normalize"]`.

Summarize knobs:

- `polish.summarize_every_finals` — emit summary every N finals (0 = off)
- `polish.summarize_on_flush` — summarize accumulated finals on engine flush

## Why LFM3 (not LFM2.5)

| Criterion | LFM3 | LFM2.5 (legacy consideration) |
|-----------|------|-------------------------------|
| Generation | Current Liquid backbone (tri-hybrid) | Previous family |
| Size / quality | LFM3-1.7B beats LFM2.5-2.6B with fewer params (vendor claim) | Larger text SKUs still exist |
| JA | Explicit Japanese in LFM3-1.7B languages | LFM2.5-1.2B-JP etc. exist but out of scope |
| Edge | ~1 GB @ 4-bit (GGUF Q4) | Mixed; not baseline for new work |

Repo remote name `ASR-sherpa-onnx_LFM2.5` is historical; product path remains `asr-sherpa-lfm`.

## Runtime choice (Windows DX)

1. **Default:** official **`llama-server` ≥ b11938** (LFM3 arch) loading `LFM3-1.7B-Q4_K_M.gguf`  
   - OpenAI-compatible `/v1/chat/completions`; process killed on `lazy_unload`.  
   - Fetch via `scripts/windows/fetch_polish_model.ps1` → `tools/llama.cpp/`.  
   - **Do not** rely on `llama-cpp-python` 0.3.x wheels (often predate `lfm3`).
2. **Fallback:** `llama-cli` one-shot, then in-process `llama_cpp` if the wheel supports LFM3.
3. **Alt:** ONNX Runtime + `LiquidAI/LFM3-1.7B-ONNX` `model_q4` / `model_q4f16`.
4. **Not for MVP:** full Transformers bf16 / LFM3-Audio end-to-end replacing Zipformer.

## Hub IDs

- Text: https://huggingface.co/LiquidAI/LFM3-1.7B  
- GGUF: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF  
- ONNX: https://huggingface.co/LiquidAI/LFM3-1.7B-ONNX  
- Family blog: https://www.liquid.ai/blog/lfm3  

## Implementation checklist

- [x] Config: `polish.family=lfm3`, stages / presets, summarize hooks
- [x] `scripts/windows/fetch_polish_model.ps1` (GGUF Q4 + llama.cpp ≥b11938)
- [x] Python async polish worker (`llama-server` + harness `--polish`)
- [x] Hard split: ASR realtime vs LFM async stages
- [x] Wire `asr_polish_available` / `asr_polish_request` in C ABI (`src/polish.cpp` + engine enqueue)
- [x] Gate: soft RSS skip + unload after idle (`lazy_unload`)

## Explicit non-goals

- Do **not** start new polish work on LFM2.5-* checkpoints.
- Do **not** replace Zipformer ASR with LFM3-Audio in Phase 4 MVP.
- Do **not** gate realtime `partial`/`final` on LFM completion.
