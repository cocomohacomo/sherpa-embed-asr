# 配布パッケージ作成 2026-11-18 PC-A（0.16.0）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `fd4a95b Merge claude/modest-hypatia-939e4o: Cursor step 0 check`（`## main...origin/main`、VERSION 0.16.0）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/...`）。stash せず続行
- 展開確認先: `C:\tmp\sea_pkg_016\sherpa-embed-asr`
- ログ: `benchmark_out\package\logs\`（gitignore）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | OK | int8 デコーダ / campplus_split / kana_kanji（10,738,195）あり。`fetch_text_assets.py` はホスト Python `_ssl` DLL 破損で失敗（資産は既存のため続行）。`1.log` |
| 2 作成 | OK | zip **235,055,051** bytes、sha256 `5eb561518d0c38bb56639cb670daabe7a0b3a0607d18ce3828b087dfbcd7454f`。staged **384,912,884**。**kana_kanji_check … identical**。**optimized: …encoder-epoch-99-avg-1.int8.onnx.opt**。engine smoke `"ok": true`、**load_sec 6.95**、textcore OK（夫婦喧嘩 / `[内輪/うちわ/団扇/other]`）。bundle `0.16.0` OK。0.15.0（zip 233,969,376）比 **+1,085,675** bytes。`2_raw.log` / `2.log` |
| 3 中身 | OK | **asr_optimize_model.exe あり**。エンコーダハッシュ pkg≠repo（`49FD7023…` ≠ `2C7BD08A…`）→ 最適化版。llama/lfm/分割前 CAM++/fp32 デコーダ/英語 Zipformer なし。kana **7,305,031**。HOMOPHONE/POSTPROCESS/MULTILINGUAL/AsrTextCore あり。`import sherpa_onnx` → ModuleNotFoundError。`3.log` |
| 4 展開後の動作 | OK | bundle OK、final「うん、今月。」、llm-context/2（t0_unix/channel/char_times/audio）、テキストコア・数字（1.5cm/30分）・`[0.0, 20.0]`・ch_0/ch_1 OK。homophone 持ち越し OK。EN `"language":"en"` OK。先頭欠落: gap=0 / default とも「（冒頭の句）」を含む（欠落再現は見えず）。起動時間（壁時計・交互 3 回、下表）。`4.log` |
| 5 ベンチ | 一部 API | 展開フォルダから `--web --no-browser`。A OK（（冒頭の句）、first_text≈1.37s）。B 目視ストップウォッチ未（API first_text）。C/D GUI 体感未。E 既定 `showSuggestions=false`。1〜4/6〜7/11〜12/18 GUI 未。5 HTML に `[内輪` あり。8〜9 HTML/設定あり。10 mc `ch_0`/`ch_1`。13 mic `高橋`。14 `/api/bye` 後 **7.02 s** で終了。15 `settings.json` あり。16 `/api/audio` WAV 84,012 bytes。17 `voiceprints.oed` 先頭 **`SEAVPE01`**（既存 DB。enroll API は multipart 名未指定で 400）。`5.log` |

### 手順 2 の必須ログ行
- `kana_kanji_check: 247646 readings, 344276 spellings, 0 differ, live 163572 / 163572: identical`
- `optimized: D:\DX\sherpa-embed-asr\dist\sherpa-embed-asr\models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\encoder-epoch-99-avg-1.int8.onnx.opt`
- `engine smoke: {..., "load_sec": 6.95, ..., "ok": true}`

### 手順 4 起動時間（最適化版 / 元エンコーダ、交互 3 回）

| 回 | 条件 | 秒（壁時計、asr_events_jsonl 全処理） |
|---|---|---|
| 1 | opt | 7.06 |
| 2 | orig | 7.17 |
| 3 | opt | 6.53 |
| 4 | orig | 6.62 |
| 5 | opt | 6.57 |
| 6 | orig | 6.69 |

opt 平均 ≈ **6.72 s**、orig 平均 ≈ **6.83 s**（差は小さい。1 回目はディスク読み込みで長い）。

### zip / 展開前
| | bytes |
|---|---|
| zip 0.16.0（本機） | 235,055,051 |
| staged `dist\sherpa-embed-asr` | 384,912,884 |
| 前回 0.15.0 zip | 233,969,376 |
| 差（zip） | +1,085,675 |

sha256: `5eb561518d0c38bb56639cb670daabe7a0b3a0607d18ce3828b087dfbcd7454f`

気づいたこと:
- ホスト `C:\py311\python.exe` の `_ssl` が壊れており、`pip download` / `fetch_text_assets` が HTTPS 不可。既存 `.cache\python-embed\wheelhouse` を `PIP_NO_INDEX=1` + `PIP_FIND_LINKS` で再利用して `pack_distro.ps1 -NoFetch` を完走（スクリプト未変更）
- pack は子 PowerShell + リダイレクトで実行（cmake 警告が `$ErrorActionPreference=Stop` を踏むため）
- 起動時間 A/B はロード単体ではなく `asr_events_jsonl` 全体の壁時計。最適化版がわずかに短い
- zip はコミットしていない。main へのマージはしていない
