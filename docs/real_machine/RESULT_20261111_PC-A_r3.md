# 実機テスト結果 2026-11-11 PC-A（r3）
- CPU / コア / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 8 論理コア / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `bb4bdcf Fixes from the real-machine retest r2 (PC-A, Windows / MSVC).`
- llama.cpp: なし（`$env:LLAMA_CPP_ROOT` 未設定 → LFM 関連はスキップ）
- 備考: `build` 削除後、`SHERPA_ONNX_ROOT=D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino` を設定して cmake からやり直し。

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 2 ビルド・ctest | OK | ログ: `benchmark_out/real_machine/logs/2_r3.log`。`CMAKE_BUILD_EXIT=0`、`CTEST_EXIT=0`（unit_tests 含む全件成功）。DLL `build/Release/sherpa_embed_asr.dll`（2026-11-11 7:28、1,088,000 bytes） |
| 3 pip | OK | ログ: `3_r3.log` |
| 4 Python テスト | 成功 275 / 失敗 0 / スキップ 25 | ログ: `4_r3_python.log`。`test_asr_pool` **成功**（単独再実行でも 3 passed）。`test_seibunka_native` はクラス全体が `os.name == "posix"` 条件のため **Windows ではスキップ**（失敗ではない）。詳細: `4_r3_key_tests.log` |
| 5 ベンチテスト | 成功 133 / 失敗 0 / スキップ 1 | ログ: `5_r3_bench.log` |
| 6 実機計測 | 下表。フィールド詳細は表の直後 | ログ: `6_r3_measure.log`。warnings 空（`unknown options ... seibunka` なし） |
| 7 句読点ゲート | OK | fetch 成功、gate exit 0。mixed SNR none: 「。」F1 75.8%、「、」F1 32%；SNR 10: 「。」F1 74.2%。base SNR none: 「。」P/R 72/79%、「、」F1 28%。ログ: `7_r3_punct_gate.log` |
| 8 配布 | OK | zip `dist/sherpa-embed-asr-0.13.0-phase19-windows-x64.zip`（288,628,685 bytes、2026-11-11 8:32）。展開先 `C:\tmp\sea_pkg_r3`（旧 `sea_pkg` は前回 UI がロックしていたため別パス）。bundle OK、smoke `"ok": true` `"seibunka": true`、必須ファイルあり。ログ: `8_r3_pack.log` / `8_r3_verify.log` |
| 9 UI | OK（ユーザー確認済み） | API: `engine_kind=native`、`textproc.seibunka=True`、`seibunka_scorer=ngram+ranker`、`text_options_switchable=True`。ファイル文字起こしの経過表示が約 0.25 秒ごとに伸びる点を含めユーザー OK。ログ: `9_r3_ui.log` |

## 手順 6 の表（`benchmark_out/real_machine/real_machine_check.md` より）

| ケース | 結果 | 読み込み 秒 | ASR RTF | 最大メモリ MB | 正文化 | 正文化 CPU RTF | 確定数 | 警告 |
|---|---|---|---|---|---|---|---|---|
| base | OK | 18.05 | 0.08 | 490.0 | off（0 件） | 0.0 | 29 |  |
| default | OK | 19.09 | 0.078 | 542.0 | ngram+ranker（29 件） | 0.002 | 29 |  |
| lfm | スキップ | — | — | — | — | — | — | LFM scorer unavailable (llama.cpp / models/lfm) |
| diar | OK | 20.24 | 0.122 | 586.0 | ngram+ranker（29 件） | 0.002 | 29 |  |

### json 追加フィールド（手順 6）

| ケース | seibunka_scorer | punct_model | text_latency_max_sec | text_degraded |
|---|---|---|---|---|
| base | （空） | loglinear | 0 | 0 |
| default | **ngram+ranker** | **loglinear+gru** | 0.097525 | 0 |
| lfm | （スキップ） | — | — | — |
| diar | **ngram+ranker** | **loglinear+gru** | 0.086207 | 0 |

### 合格の目安との比較

| ケース | 目安 | 実測 | 合否 |
|---|---|---|---|
| base | ASR RTF ≤ 0.15 | 0.08 | 合格 |
| default | ASR RTF ≤ base×1.1（≤0.088）；正文化件数＝確定数；正文化 CPU RTF ≤ 0.02；最大メモリ ≤ base+50 MB | RTF 0.078；29＝29；CPU RTF 0.002；542 ≤ 540? → 542 は base+50＝540 を **2 MB 超過** | RTF・件数・CPU RTF 合格。メモリは 540 目安に対し 542（わずかに超過） |
| lfm | llama.cpp 無しならスキップで合格 | スキップ | 合格（スキップ） |
| diar | ASR RTF ≤ 0.2 | 0.122 | 合格 |

### 開発機との比較

| ケース | 開発機 ASR RTF | 開発機 最大メモリ | 本機 ASR RTF | 本機 最大メモリ | RTF 比（本機/開発） |
|---|---|---|---|---|---|
| base | 0.010 | 635 MB | 0.08 | 490 MB | 約 8.0 倍 |
| default | 0.011 | 644 MB | 0.078 | 542 MB | 約 7.1 倍 |
| lfm | 0.012 | 1021 MB | （スキップ） | — | — |
| diar | 0.019 | 716 MB | 0.122 | 586 MB | 約 6.4 倍 |

## 気づいた誤り（正文化・句読点）

- default / diar: 「きかせたかった」→「聞かせたかった」（妥当）
- 「あのおと」「このはなし」はひらがなのまま（部分的に未変換）
- 意味が変わる変換（しろよ→白よ等）: 見当たらず
- 語の追加・削除: なし
- 文中の不自然な「。」「？」: 見当たらず（base の「よう、呼びかけ」vs default/diar の「よう呼びかけ」は句読点混合の差）

## 失敗の詳細

（手順 2〜9 にブロッカー失敗なし。手順 4 の `test_seibunka_native` は Windows 非対応の skip。）
