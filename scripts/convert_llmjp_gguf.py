"""LLM-jp-3 (Hugging Face Llama, SentencePiece Unigram tokenizer with byte fallback) -> GGUF.

No GGUF of llm-jp-3-150m is published; this writes one with the gguf
package (the layout of llama.cpp's convert_hf_to_gguf for LlamaForCausalLM:
q/k rotary permutation, tensor names) and the Unigram vocabulary as llama.cpp's
UGM tokenizer (exact: same token ids as the Hugging Face tokenizer), F16, then
quantizes it with llama.cpp (llama-cpp-python) to Q8_0. Reads safetensors
without torch (bfloat16 widened by hand). docs/LFM_ALTERNATIVES.md.

    python scripts/convert_llmjp_gguf.py <llm-jp-3-150m dir> models/lfm/llm-jp-3-150m-Q8_0.gguf
"""
import sys, json
from pathlib import Path
import numpy as np, gguf
src, out = Path(sys.argv[1]), sys.argv[2]
out16 = out + '.f16.tmp'
cfg = json.load(open(src / "config.json"))
tj = json.load(open(src / "tokenizer.json"))
tc = json.load(open(src / "tokenizer_config.json"))
w = gguf.GGUFWriter(out16, "llama")
H, nh, nkv = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
w.add_name(src.name)
w.add_context_length(cfg["max_position_embeddings"]); w.add_embedding_length(H)
w.add_block_count(cfg["num_hidden_layers"]); w.add_feed_forward_length(cfg["intermediate_size"])
w.add_head_count(nh); w.add_head_count_kv(nkv); w.add_rope_dimension_count(H // nh)
w.add_layer_norm_rms_eps(cfg["rms_norm_eps"]); w.add_rope_freq_base(cfg.get("rope_theta", 10000.0))
w.add_vocab_size(cfg["vocab_size"]); w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
# tokenizer: SentencePiece-style ("llama") with Unigram scores
vocab = tj["model"]["vocab"]; unk = tj["model"]["unk_id"]
special = {t["id"]: t for t in tj.get("added_tokens", [])}
toks, scores, types = [], [], []
for i in range(cfg["vocab_size"]):
    if i < len(vocab):
        piece, sc = vocab[i]
    else:
        piece, sc = f"[PAD{i}]", -1e4
    toks.append(piece.encode("utf-8")); scores.append(float(sc))
    if i == unk: t = gguf.TokenType.UNKNOWN
    elif i in special and special[i].get("special"): t = gguf.TokenType.CONTROL
    elif i >= len(vocab): t = gguf.TokenType.UNUSED
    elif len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"): t = gguf.TokenType.BYTE
    elif i in special: t = gguf.TokenType.USER_DEFINED
    else: t = gguf.TokenType.NORMAL
    types.append(t)
w.add_tokenizer_model("t5"); w.add_tokenizer_pre("default"); w.add_remove_extra_whitespaces(False)
w.add_token_list(toks); w.add_token_scores(scores); w.add_token_types(types)
w.add_bos_token_id(cfg["bos_token_id"]); w.add_eos_token_id(cfg["eos_token_id"]); w.add_unk_token_id(unk)
w.add_add_bos_token(bool(tc.get("add_bos_token", True))); w.add_add_eos_token(False); w.add_add_space_prefix(True)
def permute(x, n_head):
    return x.reshape(n_head, 2, x.shape[0] // n_head // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)
def load_safetensors(path):
    """name -> float32 array; bfloat16 / float16 / float32 (no torch)"""
    raw = open(path, "rb").read()
    n = int.from_bytes(raw[:8], "little"); head = json.loads(raw[8:8 + n]); base = 8 + n; outd = {}
    for k, m in head.items():
        if k == "__metadata__": continue
        a, b = m["data_offsets"]; buf = raw[base + a: base + b]
        if m["dtype"] == "BF16":
            v = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif m["dtype"] == "F16": v = np.frombuffer(buf, np.float16).astype(np.float32)
        elif m["dtype"] == "F32": v = np.frombuffer(buf, np.float32)
        else: raise SystemExit(f"{k}: unsupported dtype {m['dtype']}")
        outd[k] = v.reshape(m["shape"])
    return outd
st = {}
for f in sorted(src.glob("*.safetensors")): st.update(load_safetensors(f))
names = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
per = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
       "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
       "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm"}
for k, v in st.items():
    v = np.asarray(v, np.float32)
    if k in names: n = names[k]
    else:
        p = k.split("."); L = p[2]; sub = ".".join(p[3:-1]); n = f"blk.{L}.{per[sub]}.weight"
        if sub == "self_attn.q_proj": v = permute(v, nh)
        if sub == "self_attn.k_proj": v = permute(v, nkv)
    w.add_tensor(n, v.astype(np.float32 if v.ndim == 1 else np.float16))
if "lm_head.weight" not in st: print("tied embeddings")
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
import ctypes, os, llama_cpp
qp = llama_cpp.llama_model_quantize_default_params(); qp.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q8_0
rc = llama_cpp.llama_model_quantize(out16.encode(), out.encode(), ctypes.byref(qp))
os.remove(out16)
if rc != 0: raise SystemExit(f"quantize failed ({rc})")
print("wrote", out)
