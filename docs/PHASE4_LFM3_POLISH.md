# Phase 4 — LFM polish (LFM3 family)

**Decision (2026-10-30):** ASR post-polish uses the **LFM3** family, not LFM2.5.

Product polish is **async, off the Zipformer hot path** (`polish_residency: lazy_unload`),
levels `a` → `b` → `c` (increasing rewrite aggressiveness / latency budget).

## Why LFM3 (not LFM2.5)

| Criterion | LFM3 | LFM2.5 (legacy consideration) |
|-----------|------|-------------------------------|
| Generation | Current Liquid backbone (tri-hybrid) | Previous family |
| Size / quality | LFM3-1.7B beats LFM2.5-2.6B with fewer params (vendor claim) | Larger text SKUs still exist |
| JA | Explicit Japanese in LFM3-1.7B languages | LFM2.5-1.2B-JP etc. exist but out of scope |
| Edge | ~1 GB @ 4-bit (GGUF Q4) | Mixed; not baseline for new work |

Repo remote name `ASR-sherpa-onnx_LFM2.5` is historical; product path remains `asr-sherpa-lfm`.

## Candidate matrix (LFM3 only)

| Model | Role for this product | Fit on ~8 GB laptop | Notes |
|-------|----------------------|---------------------|-------|
| **LiquidAI/LFM3-1.7B** (**primary**) | Text→text polish of Zipformer finals | **Yes** — prefer **GGUF Q4_K_M (~1.1 GB)** or ONNX `model_q4*` (~1.6 GB weights) | JA listed; ONNX + GGUF official |
| LiquidAI/LFM3-1.7B-Base | Fine-tune base only | Dev machine | Not runtime default |
| LiquidAI/LFM3-Audio-2B | Optional audio-conditioned rewrite / future | Tight (safetensors ~4 GB); **no official ONNX** in Liquid matrix | Voice-chat path currently EN-focused; not Phase 4 MVP |
| LFM3-VL / Omni / d1 | Out of scope for ASR polish | — | Vision / decision |

## Runtime choice (Windows DX)

1. **Default:** official **`llama-server` ≥ b11938** (LFM3 arch) loading `LFM3-1.7B-Q4_K_M.gguf`  
   - OpenAI-compatible `/v1/chat/completions`; process killed on `lazy_unload`.  
   - Fetch via `scripts/windows/fetch_polish_model.ps1` → `tools/llama.cpp/`.  
   - **Do not** rely on `llama-cpp-python` 0.3.x wheels (often predate `lfm3`).
2. **Fallback:** `llama-cli` one-shot, then in-process `llama_cpp` if the wheel supports LFM3.
3. **Alt:** ONNX Runtime + `LiquidAI/LFM3-1.7B-ONNX` `model_q4` / `model_q4f16`  
   - Aligns with OpenVINO-oriented stack, but larger than GGUF Q4 on disk.
4. **Not for MVP:** full Transformers bf16 / LFM3-Audio end-to-end replacing Zipformer.

## Levels a / b / c (product semantics)

| Level | Intent | Prompt budget | Latency |
|-------|--------|---------------|---------|
| `a` | Light: punctuation / kana-kanji tidy, no meaning change | Short system + hyp only | Tight |
| `b` | Medium: grammar / honorifics / obvious ASR slip fix | + optional previous turn | Medium |
| `c` | Strong: paraphrase for readability; keep speakers/facts | + short context window | Loose |

All emit `ASR_EVENT_POLISHED` asynchronously; hot-path finals remain Zipformer text.

## Hub IDs (fetch later)

- Text: https://huggingface.co/LiquidAI/LFM3-1.7B  
- GGUF: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF  
- ONNX: https://huggingface.co/LiquidAI/LFM3-1.7B-ONNX  
- Family blog: https://www.liquid.ai/blog/lfm3  
- Docs library: https://docs.liquid.ai/lfm/models/complete-library  

## Implementation checklist

- [x] Config: `polish.family=lfm3`, `polish.model_id`, `polish.runtime=gguf`, `polish.gguf_path`
- [x] `scripts/windows/fetch_polish_model.ps1` (GGUF Q4 + llama.cpp ≥b11938)
- [x] Python async polish worker (`llama-server` + harness `--polish`)
- [ ] Wire `asr_polish_available` / `asr_polish_request` in C ABI
- [x] Gate: soft RSS skip + unload after idle (`lazy_unload`)

## Explicit non-goals

- Do **not** start new polish work on LFM2.5-* checkpoints.
- Do **not** replace Zipformer ASR with LFM3-Audio in Phase 4 MVP.
