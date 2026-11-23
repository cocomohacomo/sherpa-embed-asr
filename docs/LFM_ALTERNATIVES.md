# LFM2.5-230M の代わりになる OSS の超小型モデル（2026-11-21）

LFM2.5-230M（日本語語彙版 Q8、`correction_lm=lfm` の補正で使う。既定の補正・正文化は n-gram 版で LFM を使わない）は
LFM Open License v1.0（商用利用に売上規模などの条件）。同じ用途（確定文の候補を文の対数尤度で選ぶ、驚き度で怪しい文字を探す）に
使える、OSI 承認ライセンスの超小型モデルを比べた。

## 1. 候補選択（`scripts/eval_candidate_selection.py`、JVNV 96 件・ReazonSpeech 19 件の実際の誤り）

| モデル | ライセンス | ファイル | JVNV 2 択 / 4 択 | Reazon 2 択 / 4 択 | 1 回の判断 | 最大 RSS |
|---|---|---|---|---|---|---|
| LFM2.5-230M-ja Q8（現行） | LFM Open License | 192 MB | **84.4 / 80.6%** | 47.4 / 35.3% | 0.102 秒 | 450 MB |
| **llm-jp-3-150m Q8**（GGUF は自作変換） | **Apache-2.0** | **164 MB** | 83.3 / **83.9%** | 47.4 / 35.3% | **0.051 秒** | **381 MB** |
| llm-jp-3-150m（transformers FP32） | Apache-2.0 | — | 81.2 / 81.7% | 52.6 / 41.2% | — | — |
| llm-jp-3-440m（transformers FP32） | Apache-2.0 | — | 82.3 / 83.9% | 52.6 / 41.2% | — | — |
| gemma-3-270m Q8 | Gemma 利用規約（OSI 承認ではない） | 約 290 MB | 79.2 / 79.6% | 63.2 / 58.8% | 0.154 秒 | — |
| Qwen3-0.6B Q8 | Apache-2.0 | 639 MB | 78.1 / 74.2% | 52.6 / 47.1% | 0.260 秒 | — |
| sarashina2.2-0.5b Q4_K_M | MIT | 528 MB | 75.0 / 76.3% | 73.7 / 52.9% | 0.231 秒 | — |
| granite-4.0-350m Q8 | Apache-2.0 | 378 MB | 70.8 / 64.5% | 63.2 / 35.3% | 0.271 秒 | — |

偶然なら 2 択 50%、4 択 25%。Reazon は 19 件で、正解表記の揺れ（「8」と「八」）が多い参考値。
1 回の判断は llama.cpp（llama-cpp-python）1 スレッド。

## 2. エンジンの補正（`scripts/eval_engine_correction.py`、JVNV 150 発話・ReazonSpeech 100 発話、`correction_lm=lfm`）

| | JVNV 補正後 CER | 改善／悪化 | JVNV 正文化後 | Reazon 補正後 CER | 改善／悪化 | 補正の CPU RTF |
|---|---|---|---|---|---|---|
| 補正前 | 12.48% | — | — | 18.12% | — | — |
| n-gram 版（既定） | 12.29% | 4／0 | 8.62% | 17.93% | 1／0 | 0.005〜0.008 |
| LFM2.5-230M-ja | **12.10%** | **11／0** | **8.33%** | 17.84% | 3／0 | 0.094〜0.104 |
| llm-jp-3-150m | 12.25% | 8／0 | 8.48% | **17.27%** | **5／0** | **0.070〜0.080** |

- 2 回ずつ測り、CER・改善件数・提案数は完全に同じ、CPU RTF の差は 1% 以内。
- 閾値（`correction_lm_surprisal`、LFM 向けの 10.5）を llm-jp で 9.5 / 11.5 / 12.5 にしても JVNV はほぼ同じ（9.5 は悪化 1）。10.5 のままでよい。

## 3. llm-jp-3-150m の GGUF

公開された GGUF がないので `scripts/convert_llmjp_gguf.py` で作る（gguf パッケージと llama-cpp-python だけ、torch 不要）。
トークナイザは llama.cpp の UGM（Unigram）として書く: Hugging Face のトークナイザとトークン列が 60 文すべて一致し、
F16 GGUF の文の対数尤度は transformers と平均 0.005（最大 0.013）の差。llama.cpp の SPM 方式（"llama"）で書くと
30 文中 22 文でトークン列が違ったため使わない。

```bash
python scripts/convert_llmjp_gguf.py <llm-jp/llm-jp-3-150m の取得先> models/lfm/llm-jp-3-150m-Q8_0.gguf
# エンジン: correction_lm=lfm;correction_model=models/lfm/llm-jp-3-150m-Q8_0.gguf
```

> 2026-11-23: 0.20.0 でエンジン内の LLM 採点をやめた（外部 LLM は llm_context だけ、[LLM_INTERFACE.md](LLM_INTERFACE.md)）。
> 以下は記録として残す。変換スクリプト `scripts/convert_llmjp_gguf.py` は研究用に残している（配布・取得の手順からは外した）。

## 4. 結論（0.19.0 で採用、0.20.0 で取りやめ）

**0.19.0 から既定**: `correction_lm=llm`、`correction_model=models/llm/llm-jp-3-150m-Q8_0.gguf`。配布パッケージに
llama.cpp / ggml と llm-jp-3-150m を同梱する（`pack_distro.sh --no-llm` / `pack_distro.ps1 -NoLlm` で外せる。Windows の
llama.cpp は `scripts/windows/build_llama_sdk.ps1` がタグ b11998 をソースから MSVC でビルドする）。モデルは
`python scripts/fetch_text_assets.py --only llm` が Hugging Face から取って変換する（numpy と gguf が要る。出力は毎回同じ、
sha256 の先頭 `d2ee7869ad6116f5`）。llama.cpp がない・モデルが無いときは文字 n-gram の補正に切り替わる。



- **llm-jp-3-150m が最有力**: Apache-2.0、LFM より小さく（164 / 192 MB）速い（判断 2 倍、補正の CPU −23%、RSS −69 MB）。
  精度は同等: 候補選択は 4 択で上、2 択で 1 件下。エンジンの補正は JVNV で LFM がやや上（12.10 / 12.25%）、
  ReazonSpeech で llm-jp が上（17.84 / 17.27%）。悪化した発話はどちらも 0。
- gemma-3-270m は精度が次点だがライセンスが OSI 承認ではない。Qwen3・sarashina・granite は大きく遅く、JVNV の選択が劣る。
- 既定の補正（n-gram 版）は CPU が 1/10 以下で、LLM 版との差は JVNV で 0.15〜0.19 ポイント。
