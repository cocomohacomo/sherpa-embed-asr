# 実機テスト結果 2026-11-11 PC-A（r2）
- CPU / コア / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 8 論理コア / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `8ba7c0a MSVC build fixes from the real-machine test (PC-A, VS 2022 / MSVC 19.43).`
- llama.cpp: なし（`$env:LLAMA_CPP_ROOT` 未設定 → LFM 関連はスキップ）
- 備考: 前回（RESULT_20261110）のビルド失敗を受け、`build` を削除して cmake からやり直し。`SHERPA_ONNX_ROOT=D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino` を設定して構成（削除後は CMakeCache が無いため必須）。

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 2 ビルド・ctest | ビルド OK / ctest NG | ログ: `benchmark_out/real_machine/logs/2_r2.log`。`CMAKE_BUILD_EXIT=0`、新 DLL `build/Release/sherpa_embed_asr.dll`（2026-11-11 0:19、1,067,008 bytes）。`ctest` は unit_tests 1 件失敗（exit 8）: `SeibunkaDict::Load(table)` 失敗ほか 5 checks（`tests/cpp/unit_tests.cpp:273` 付近）。コンパイルエラーは 0 |
| 3 pip | OK | ログ: `benchmark_out/real_machine/logs/3_r2.log` |
| 4 Python テスト | 成功 274 / 失敗 2 / スキップ 22 | ログ: `benchmark_out/real_machine/logs/4_r2_python.log`。失敗は `test_asr_pool.AsrPoolTests.test_pool_matches_serial_without_diarization`（workers=2/4）のみ。イベント種別の順序差（`normalized` vs `unknown`）。今回変更直結テストの多くは引き続きスキップ（native parity tool / POSIX launcher 等） |
| 5 ベンチテスト | 成功 133 / 失敗 0 / スキップ 1 | ログ: `benchmark_out/real_machine/logs/5_r2_bench.log` |
| 6 実機計測 | 下表。合格の目安との比較は表の直後 | ログ: `benchmark_out/real_machine/logs/6_r2_measure.log`。**警告欄に `unknown options ignored ... seibunka` は無し**（新 DLL）。default/diar で `seibunka=true` / `ngram` / 正文化件数＝確定数 |
| 7 句読点ゲート | 未実施 | HF Datasets Rows API が 503 → 5 分待機後も 502。ログ: `benchmark_out/real_machine/logs/7_r2_punct_gate.log` |
| 8 配布 | OK | zip `dist/sherpa-embed-asr-0.13.0-phase19-windows-x64.zip`（287,776,565 bytes、2026-11-11 3:57）。`C:\tmp\sea_pkg` 展開後: `asr_bundle_check` OK、`smoke_engine --expect-seibunka` → `"ok": true`, `"seibunka": true`。パッケージ内計測 base/default も OK・warnings 空。必須ファイルすべてあり。ログ: `8_r2_pack.log` / `8_r2_verify.log` |
| 9 UI | ユーザー確認済み（API OK / UX 指摘あり） | API: `engine_kind=native`、`textproc.seibunka=True`、`seibunka_scorer=ngram`、`text_options_switchable=True`。ログ: `9_r2_ui.log` / `9_r2_state_raw.json`。ブラウザ確認は下記 |

## 手順 6 の表（`benchmark_out/real_machine/real_machine_check.md` より）

| ケース | 結果 | 読み込み 秒 | ASR RTF | 最大メモリ MB | 正文化 | 正文化 CPU RTF | 確定数 | 警告 |
|---|---|---|---|---|---|---|---|---|
| base | OK | 17.61 | 0.076 | 489.0 | off（0 件） | 0.0 | 29 |  |
| default | OK | 18.77 | 0.076 | 539.0 | ngram（29 件） | 0.0 | 29 |  |
| lfm | スキップ | — | — | — | — | — | — | LFM scorer unavailable (llama.cpp / models/lfm) |
| diar | OK | 20.62 | 0.12 | 620.0 | ngram（29 件） | 0.0 | 29 |  |

### 合格の目安との比較

| ケース | 目安 | 実測 | 合否 |
|---|---|---|---|
| base | ASR RTF ≤ 0.15 | 0.076 | 合格 |
| default | ASR RTF ≤ base×1.1（≤0.084）；正文化件数＝確定数；正文化 CPU RTF ≤ 0.02；最大メモリ ≤ base+50 MB | RTF 0.076；正文化 29＝確定 29；CPU RTF 0.0；539 ≤ 539 | 合格（メモリは base+50＝539 ちょうど） |
| lfm | llama.cpp 無しならスキップで合格 | スキップ | 合格（スキップ） |
| diar | ASR RTF ≤ 0.2 | 0.12 | 合格 |

### 開発機との比較（開発機は約 4.3 倍速想定、RTF は目標機で 4〜5 倍見込み）

| ケース | 開発機 ASR RTF | 開発機 最大メモリ | 本機 ASR RTF | 本機 最大メモリ | RTF 比（本機/開発） |
|---|---|---|---|---|---|
| base | 0.010 | 635 MB | 0.076 | 489 MB | 約 7.6 倍 |
| default | 0.011 | 644 MB | 0.076 | 539 MB | 約 6.9 倍 |
| lfm | 0.012 | 1021 MB | （スキップ） | — | — |
| diar | 0.019 | 716 MB | 0.12 | 620 MB | 約 6.3 倍 |

## 気づいた誤り（正文化・句読点）

- default / diar の変換例: 「きかせたかった」→「聞かせたかった」（妥当）
- 「あのおと」「このはなし」はひらがなのまま（部分的に未変換）
- 意味が変わる変換（しろよ→白よ等）: **見当たらず**
- 語の追加・削除: なし
- base では「よう、呼びかけ」、default/diar では「よう呼びかけ」（句読点混合の差。不自然な文中「。」「？」は見当たらず）

## 手順 9 ブラウザ確認（ユーザー報告）

- 文字起こし自体は **RTF &lt; 0.2** で実行できている（機能としては動作）。
- **経過テキストの表示がチャンク単位ではなく、少し待ってから数チャンクまとめて出る** → ベンチの数値（低 RTF）と画面上の体感にギャップがある。
- 他にもスペック／ベンチ表示と体感速度が一致しない箇所がありうる、との指摘。

### 実装上の候補（コード未変更・調査メモ）

ファイル文字起こしの UI 向け partial は `benchmark/zipformer_pipeline.py` の `_file_partial_overrides` で:

- `partial_clock=stream`
- `partial_interval_sec=3.0`（音声 3 秒ごと）
- `partial_growth=1.0`

高速再生（RTF≈0.1）ではエンジンは先に進むが、partial は音声時計で間引かれるため、画面更新がまとまって見える説明と一致する。コメント上も「壁時計だと O(n²) でファイル RTF が悪化する」ための意図的な間引き。ライブ経路は `emit_partials` を一時オフにする分岐もあり、体感とのズレの別要因になりうる。

## 失敗の詳細

### 手順 2 ctest
- コマンド: `ctest --test-dir build -C Release --output-on-failure`
- 失敗: `unit_tests` — `CHECK(d.Load(table))` ほか（かな漢字表ロード）。ログ: `2_r2_ctest_out.log`
- ビルド自体は成功しているため手順 4〜9 を継続

### 手順 4
- `2 failed, 274 passed, 22 skipped` — `test_asr_pool` の workers=2/4 のみ

### 手順 7
- `corpus fetch` が Hugging Face Rows API 503 → 5 分後再試行でも 502。品質ゲート未実施

### 手順 8 初回
- 途中でシェルが切れたため再実行。再実行で `PACK_EXIT=0`、新 zip 生成
