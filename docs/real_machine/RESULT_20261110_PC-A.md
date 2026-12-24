# 実機テスト結果 2026-11-10 PC-A
- CPU / コア / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 8 論理コア / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `0b48e6a Real-machine test instructions for Cursor (Windows) and benchmark/real_machine_check.py.`
- llama.cpp: なし（`$env:LLAMA_CPP_ROOT` 未設定 → LFM 関連はスキップ）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 0 準備 | OK | VS 2022 Community、CMake 4.0.1、Python 3.11.3、curl、sherpa-onnx C API（`third_party/sherpa-onnx/install-openvino`）あり。ログ: `benchmark_out/real_machine/logs/0.log` |
| 1 資産 | OK | `models/seibunka/kana_kanji.tsv`・`NOTICE` あり。`configs/seibunka_ngram.bin`（3.6 MB）、`punct_ja_gru.bin`（0.8 MB）あり。LFM 取得はスキップ。ログ: `benchmark_out/real_machine/logs/1.log` |
| 2 ビルド・ctest | NG | `cmake --build build --config Release` 失敗（ctest 未実施）。ログ: `benchmark_out/real_machine/logs/2.log` / `2_investigate.log`。原因: (1) 日本語 `U'…'` リテラルを含むソース／`unit_tests.cpp` が `/utf-8` なしで `sherpa_embed_asr_unit_tests` にコンパイルされる（C2001/C3688 等）。CMake は `sherpa_embed_asr` と `asr_demo_file` にのみ `/utf-8` を付与。(2) `build/generated/config_schema_data.inc` の raw 文字列が約 25 KB で MSVC の文字列長制限を超え C2026。修正案（未適用）: unit_tests にも `/utf-8`、スキーマ文字列の分割。既存 DLL は 2026-11-09 の `0.13.0-phase19` のまま |
| 3 pip | OK | `pip install -e .\python` と `benchmark/requirements-dist.txt` + pytest。ログ: `benchmark_out/real_machine/logs/3.log` |
| 4 Python テスト | 成功 262 / 失敗 51 / スキップ 22 | ログ: `benchmark_out/real_machine/logs/4_python.log`。今回変更直結のテストは多くが「native build required」でスキップ（`test_punct_nn_seibunka_tiny`、`test_seibunka_native`、`test_phase18_punct`、`test_native_text_parity`）。実行できた native 一致系は旧 DLL 由来の句読点差などで失敗（例: 「よう、呼びかけ」vs「よう呼びかけ」）。他: `test_config_parity` で `KeyError: 'asr_tail_pad_sec'` 等（旧 DLL が新スキーマキー未認識）、`asr_engine_is_ready` 欠落。スキップ理由の主なもの: native build / parity tool not built、POSIX launcher、distro not packed、PERF_MEET 未設定 |
| 5 ベンチテスト | 成功 133 / 失敗 0 / スキップ 1 | ログ: `benchmark_out/real_machine/logs/5_bench.log` |
| 6 実機計測 | 下表。合格の目安との比較は表の直後 | ログ: `benchmark_out/real_machine/logs/6_measure.log`。使用 DLL はビルド失敗のため旧版。`seibunka` / `punct_nn_model` が unknown options として無視され、default でも正文化オフ |
| 7 句読点ゲート | 未実施 | ネットワーク自体は可（HF/Google HTTP 200）だが、Datasets Rows API が 503→再試行で 502。ログ: `benchmark_out/real_machine/logs/7_punct_gate.log` |
| 8 配布 | NG | `pack_distro.ps1` の `cmake --build build-dist` が手順 2 と同因で失敗（C2026 + unit_tests UTF-8）。新 zip 未生成。既存 `dist/sherpa-embed-asr-0.13.0-phase19-windows-x64.zip`（2026-11-05）は今回対象外のため未展開。ログ: `benchmark_out/real_machine/logs/8_pack.log` |
| 9 UI | NG（配布未作成のため未実施） | 展開先 `C:\tmp\sea_pkg` が無いためサーバー起動・状態 API・ブラウザ確認まで到達せず |

## 手順 6 の表（`benchmark_out/real_machine/real_machine_check.md` より）

| ケース | 結果 | 読み込み 秒 | ASR RTF | 最大メモリ MB | 正文化 | 正文化 CPU RTF | 確定数 | 警告 |
|---|---|---|---|---|---|---|---|---|
| base | OK | 18.08 | 0.113 | 489.0 | off（0 件） | 0.0 | 29 | unknown options ignored: asr_tail_pad_sec asr_pool_threads punct_nn_model seibunka punct_nn_model |
| default | OK | 17.96 | 0.11 | 488.0 | off（0 件） | 0.0 | 29 | unknown options ignored: asr_tail_pad_sec asr_pool_threads punct_nn_model |
| lfm | スキップ | — | — | — | — | — | — | unknown options ignored: asr_tail_pad_sec asr_pool_threads punct_nn_model seibunka_lm |
| diar | OK | 18.73 | 0.121 | 536.0 | off（0 件） | 0.0 | 29 | unknown options ignored: asr_tail_pad_sec asr_pool_threads punct_nn_model |

### 合格の目安との比較

| ケース | 目安 | 実測 | 合否 |
|---|---|---|---|
| base | ASR RTF ≤ 0.15 | 0.113 | 合格 |
| default | ASR RTF ≤ base×1.1（≤0.124）；正文化件数＝確定数；正文化 CPU RTF ≤ 0.02；最大メモリ ≤ base+50 MB | RTF 0.11；正文化 0 件（確定 29）；CPU RTF 0.0；488 MB | **不合格**（正文化が旧 DLL で無効化され件数不一致） |
| lfm | llama.cpp 無しならスキップで合格 | スキップ | 合格（スキップ） |
| diar | ASR RTF ≤ 0.2 | 0.121 | 合格 |

### 開発機との比較（開発機は約 4.3 倍速想定、RTF は目標機で 4〜5 倍見込み）

| ケース | 開発機 ASR RTF | 開発機 最大メモリ | 本機 ASR RTF | 本機 最大メモリ | RTF 比（本機/開発） |
|---|---|---|---|---|---|
| base | 0.010 | 635 MB | 0.113 | 489 MB | 約 11.3 倍 |
| default | 0.011 | 644 MB | 0.11 | 488 MB | 約 10.0 倍 |
| lfm | 0.012 | 1021 MB | （スキップ） | — | — |
| diar | 0.019 | 716 MB | 0.121 | 536 MB | 約 6.4 倍 |

## 気づいた誤り（正文化・句読点）

- 旧 DLL のため **正文化（n-gram）は一度も動作していない**（default / diar とも `seibunka=false`、`normalized=0`）。「確定 → 正文」は ASR 原文のまま。
- base / default / diar で同一の先頭確定例:
  - 気象庁は？
  - 雪や路面の凍結による交通への影響
  - 暴風雪や高波に警戒するとともに
  - 雪崩や屋根からの落雪にも、十分注意するよう、呼びかけています。
  - はやくおじいさんにあのおと、このはなしをきかせたかったのです。
  - ヤンバルクイナとの出会いは？
- 意味が変わるかな漢字変換（しろよ→白よ 等）: **該当なし**（正文化未適用のため評価不可）
- 語の追加・削除: 正文化起因のものは確認できず
- 文中の不自然な「。」「？」: 上記サンプルでは末尾の「？」は自然。文中の句点異常は見当たらず。ひらがなのままの箇所（「あのおと」「はなし」等）は正文化未適用の結果

## 失敗の詳細

### 手順 2 / 8（ビルド）
- コマンド:
  - `cmake -S . -B build -A x64` → OK
  - `cmake --build build --config Release --parallel` → exit 1
  - `.\scripts\windows\pack_distro.ps1`（`build-dist`）→ `cmake --build` exit 1
- 環境: VS 2022 / MSVC 19.43 / CMake 4.0.1 / Win10 LTSC / i5-10310U
- 代表エラー:
  - `config_schema_data.inc(102,1): error C2026: 文字列が大きすぎます`（`sherpa_embed_asr.vcxproj`）
  - `unit_tests.cpp` / `punct_loglinear.cpp` / `seibunka.cpp` 等: C2001 / C3688（UTF-8 未指定）
- 手順 8 初回は古い `build-dist/CMakeCache.txt` が `d:/DX/asr-sherpa-lfm/build-dist` を指していたため削除して再実行（ソースは未変更）。再実行も上記コンパイルエラーで失敗。

### 手順 4（Python）
- コマンド: `C:\py311\python.exe -m pytest -q tests -rs`（cwd=`python`）
- 結果: `51 failed, 262 passed, 22 skipped`（約 34 分）
- 主因: ネイティブ DLL が今回変更を含まない／未ビルド。詳細は `4_python.log`

### 手順 7
- コマンド: `python -m sherpa_embed_asr.eval corpus fetch --count 60 --block 20 --cache .cache\reazon_ci`
- エラー: `urllib.error.HTTPError: HTTP Error 503` → 再試行 `502 Bad Gateway`（Hugging Face Datasets Rows API）
