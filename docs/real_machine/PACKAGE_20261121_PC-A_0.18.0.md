# 配布パッケージ作成 2026-11-21 PC-A（0.18.0）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `d9094f9 Merge branch 'claude/modest-hypatia-939e4o'`（`## main...origin/main`、VERSION 0.18.0）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`（手順中に環境変数を設定）
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/...`）。stash せず続行
- 展開確認先: `C:\tmp\sea_pkg_017\sherpa-embed-asr`（手順書どおり）
- ログ: `benchmark_out\package\logs\`（gitignore）。手順5は `5.log` + `5_bench.log` + `5_api.log`

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | OK | **FP32** デコーダ `decoder-epoch-99-avg-1.onnx`（11,767,836）あり。campplus_split / kana_kanji（10,738,195）あり。リポジトリには int8 デコーダも残存（パッケージには入れない）。`1.log` |
| 2 作成 | OK（1 回リトライ） | 初回はビルド中にシェルが途切れ zip 未生成（DLL は 09:14 頃リンク済）。再実行で成功。zip **244,390,028** bytes、sha256 `9f9d17a33e35ebadf1c0484b79a135b4e68bfddb5eb00ecd52554ec9a780d674`。staged **393,857,989**。kana_kanji_check **identical**。`optimized: …encoder….opt`。engine smoke `"ok": true`、**load_sec 7.3**、textcore OK。bundle **0.18.0** OK。staged デコーダ **FP32 あり / INT8 なし**。子 PowerShell **不要**。pip 警告なし。0.17.0（本機 235,084,347）比 **+9,305,681**（FP32 デコーダ分）。`2.log` |
| 3 中身 | OK | asr_optimize_model.exe あり。エンコーダハッシュ pkg≠repo。llama/lfm/分割前 CAM++/英語 Zipformer なし。**FP32 デコーダあり（11,767,836）・INT8 デコーダなし**。kana **7,305,031**。HOMOPHONE/POSTPROCESS/MULTILINGUAL/AsrTextCore あり。`import sherpa_onnx` → ModuleNotFoundError。`3.log` |
| 4 展開後の動作 | OK | bundle OK、final「うん。今月10日。」、llm-context/2 OK。textcore・数字（1.5cm/30分）OK。continuous_time: **`[0.0, 6.33, 20.0, 26.33]`**（FP32 で final が増え、2 本目は +20 s）。ch_0/ch_1 OK。**2段**: final=`うん今月` → normalized=`うん。今月。`。homophone 持ち越し OK。EN `language":"en"` OK。先頭「（冒頭の句）」あり（gap=0/default とも）。起動時間は下表。`4.log` |
| 5 ベンチ | API+HTML（画面目視なし） | **M**: chunk 16000/1600 とも `うん。今月。`（差分なし）。**Q**: head_drop に「（冒頭の句）」あり（欠落無し）。**P**: `audit_log` に vad/job/final のみ（gap/drop/hole 無し）。LIVE asr median **1.3** / text **0.0**。H/I/J/K/L/N/O 資産あり。**N**: `/api/segment/edit` で文末に「校正」反映 OK。E `showSuggestions=false`。B 目視未。C/D/1〜4/6〜7/11〜12/18 GUI 未。16 audio 100,844。17 `SEAVPE01`。14: `/api/bye` 後 **7.39 s** で終了。`5.log` / `5_api.log` / `5_bench.log` |

### 手順 2 必須行
- `kana_kanji_check: 247646 readings, 344276 spellings, 0 differ, live 163572 / 163572: identical`
- `optimized: …\encoder-epoch-99-avg-1.int8.onnx.opt`
- `engine smoke: {..., "load_sec": 7.3, ..., "ok": true}`
- bundle `0.18.0`、staged デコーダ FP32

### 手順 4 起動時間（opt / orig 交互 3 回、壁時計）

| 回 | 条件 | 秒 |
|---|---|---|
| 1 | opt | 7.55 |
| 2 | orig | 7.99 |
| 3 | opt | 7.19 |
| 4 | orig | 7.18 |
| 5 | opt | 7.22 |
| 6 | orig | 7.55 |

opt 平均 ≈ **7.32 s**、orig 平均 ≈ **7.57 s**。

### 手順 5 M（chunk 比較）
| chunk | final 文 |
|---|---|
| 16000（1 秒） | うん。今月。 |
| 1600（0.1 秒） | うん。今月。 |

差分なし（`ja_meeting_synth_16k.wav`）。欠落区間は無し（P の audit に gap/drop/hole 無し）。

### zip / 展開前
| | bytes |
|---|---|
| zip 0.18.0 | 244,390,028 |
| staged `dist\sherpa-embed-asr` | 393,857,989 |
| 前回 0.17.0 zip（本機） | 235,084,347 |
| 差（zip） | +9,305,681 |

sha256: `9f9d17a33e35ebadf1c0484b79a135b4e68bfddb5eb00ecd52554ec9a780d674`

パス: `D:\DX\sherpa-embed-asr\dist\sherpa-embed-asr-0.18.0-windows-x64.zip`（コミットしていない）

気づいたこと:
- 0.18.0 は FP32 デコーダ同梱で zip が約 +9.3 MB。欠落監査では head_drop に「（冒頭の句）」が出た
- continuous_time は期待の 2 final ではなく 4 final（+20 s オフセットは維持）
- 手順2の初回シェル途切れあり（リトライで完走）。コード未変更
- ベンチは API+HTML 代替。zip 未コミット。main 未マージ
