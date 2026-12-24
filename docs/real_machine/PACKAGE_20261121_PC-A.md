# 配布パッケージ作成 2026-11-21 PC-A（0.19.0）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U @ 1.70GHz / 7.8 GB / Windows 10 Enterprise LTSC
- コミット: `9cf80c1 Package prompt: target the 0.19.0 work branch ...`（作業ブランチ `claude/modest-hypatia-939e4o`、main 未マージ）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/...`）。stash せず続行
- 展開確認先: `C:\tmp\sea_pkg_017\sherpa-embed-asr`
- ログ: `benchmark_out\package\logs\`（gitignore）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | 一部手作業で回復 | FP32 デコーダ・campplus_split・kana_kanji OK。GGUF 初回は `UnicodeDecodeError: cp932`（`convert_llmjp_gguf.py`）→ `PYTHONUTF8=1` で再実行し **164,256,704** / sha 先頭 `D2EE7869AD6116F5`。`build_llama_sdk.ps1` は `llama-app` で失敗（`build-info.h` / `arg.h` 欠落）→ `cmake --target llama` 後に SDK を手動組立（`llama.dll` / `ggml*.dll` / `llama.h` / `llama.lib`）。`1.log` |
| 2 作成 | OK（1 回） | zip **429,531,116** bytes、sha256 `f611d2ea7d8cbe6ad9cbad95eaf5e5dc0a3a557959fdf67d0e6265c48ca89bab`。staged **640,416,034**。kana_kanji_check **identical**。`optimized:` あり。engine smoke ok、**load_sec 6.92**、text_cpu_sec 7.95。`llama.cpp: .cache\llama_sdk`、scoring=1。bundle **0.19.0**。llama/gguf 同梱。子 PowerShell **不要**。0.18 zip 比約 **+185 MB**（LLM 分）。`2.log` |
| 3 中身 | OK | encoder 最適化版。**llama.dll / ggml*.dll / gguf 164,256,704**。llm-jp・Apache・llama ライセンスあり。lfm / 分割前 CAM++ / INT8 デコーダ無し。kana **7,305,031**。HOMOPHONE/POSTPROCESS/AsrTextCore あり。`import sherpa_onnx` → ModuleNotFoundError。`3.log` |
| 4 展開後の動作 | OK | bundle OK。final/llm-context/2 OK。**2段**: final=`うん今月` → normalized=`うん。今月。`（補正行も観測）。textcore・数字 OK。continuous_time: **`[[0.0, 6.33], [20.0, 26.33]] [20.0, 20.0]`**。ch_0/ch_1 OK。「（冒頭の句）」あり。homophone 持ち越し OK。EN `language":"en"` OK。起動時間は下表（LLM 込みで 14〜16 s。opt が必ずしも短いとは限らず）。`4.log` |
| 5 ベンチ | API+HTML（画面目視なし） | **R**: `correction_scorer=llm`（ngram ではない）。head_drop で CORR 1 件（（冒頭の句）…区間）。FIRST≈1.5 s / 完了≈13.6 s。LIVE asr median **1.05** / text **0.02**。M: chunk 差分なし。Q: （冒頭の句）あり。N edit OK。SEAVPE01。資産に llm-jp・文脈補正あり。画面 F〜R / A〜E / 1〜18 は API 代替。`5.log` / `5_api.log` |

### 手順 2 必須行
- `kana_kanji_check: ... 0 differ ... identical`
- `optimized: …encoder….opt`
- `engine smoke: {..., "load_sec": 6.92, ..., "ok": true}`
- `llama.cpp: D:\DX\sherpa-embed-asr\.cache\llama_sdk`
- bundle `0.19.0`

### 手順 4 起動時間（opt / orig 交互 3 回、壁時計・LLM 同梱）

| 回 | 条件 | 秒 |
|---|---|---|
| 1 | opt | 15.99 |
| 2 | orig | 14.37 |
| 3 | opt | 14.09 |
| 4 | orig | 13.93 |
| 5 | opt | 14.08 |
| 6 | orig | 14.49 |

opt 平均 ≈ **14.72 s**、orig 平均 ≈ **14.26 s**（LLM 読み込みが支配的で、opt 優位は本機では見えにくい）。

### 手順 5 M（chunk 比較）
| chunk | final 文 |
|---|---|
| 16000 | うん。今月。 |
| 1600 | うん。今月。 |

### zip / 展開前
| | bytes |
|---|---|
| zip 0.19.0 | 429,531,116 |
| staged | 640,416,034 |
| 前回 0.18.0 zip（本機） | 244,390,028 |
| 差（zip） | +185,141,088 |

sha256: `f611d2ea7d8cbe6ad9cbad95eaf5e5dc0a3a557959fdf67d0e6265c48ca89bab`

パス: `D:\DX\sherpa-embed-asr\dist\sherpa-embed-asr-0.19.0-windows-x64.zip`（コミットしていない）

気づいたこと:
- `build_llama_sdk.ps1` は llama-app で失敗するため、SDK は手動組立が必要だった（修正案: app をオフにする / `--target llama` のみビルド）。コードは未変更
- GGUF 変換は CP932 環境で失敗 → `PYTHONUTF8=1` で成功
- LLM 文脈補正は動作（`correction_scorer=llm`）。起動は約 14 s
- continuous_time は期待どおり差がすべて 20.0
- ベンチは API+HTML 代替。zip 未コミット。main 未マージ
