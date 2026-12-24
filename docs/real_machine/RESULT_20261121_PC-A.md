# 実機テスト結果 2026-11-21 PC-A
- CPU / コア / RAM / OS: Intel(R) Core(TM) i5-10310U @ 1.70GHz / 8 スレッド / 7.8 GB / Windows 10 Enterprise LTSC (10.0.17763)
- コミット: `96e74d3 0.18.0: FP32 ASR decoder by default ...`（ブランチ `claude/modest-hypatia-939e4o`）
- llama.cpp: なし
- ログ: `benchmark_out\real_machine\logs\`（gitignore）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 資産 | OK | kana_kanji / NOTICE / seibunka_ngram.bin / punct_ja_gru.bin あり。`1.log`（初回は fetch_models 後 cwd ずれで相対パス失敗→ルートから再実行） |
| 2 ビルド・ctest | ビルド OK / ctest NG | cmake cfg/build EXIT=0。`unit_tests` 失敗（SecureStore: `SaveSecureStore` / `SEAVPE01` 系 13 CHECK）。`2.log` |
| 4 Python テスト | クラッシュ（未完） | `Windows fatal exception: access violation`（exit -1073741819）。`pipeline/engine.py:213 init`。進捗約 23% で停止。ホストに `asr_sherpa_lfm_harness` editable 同居。キー試験も `test_phase19_transcript` で同様 AV。`4_python.log` |
| 5 ベンチテスト | 181 成功 / 1 失敗 / 1 スキップ | 失敗: `test_voiceprint_secure`（暗号化ストア。ctest SecureStore と同系）。`5_bench.log` |
| 6 実機計測 | 一部目安外 | 下表。lfm はスキップ（合格）。default の ASR RTF は base×1.1 超（1.22 倍）。text CPU RTF 0.084 > 0.05。text_latency_max default 16.7 s。`6_measure.log` / `real_machine_check.md` |
| 7 句読点ゲート | OK | quality gate: passed。mixed 「。」F1 none 75.8% / SNR10 77.4%。「、」F1 none 32% / 10 27%。base 「。」P/R none 76/68、「、」F1 30%。`7_gate.log` |
| 8 配布 | OK | zip 244,390,025 / sha256 `28e8cb96b466e4721f13109f8df3e229c07f5b3c836d8ebb697dbf80d8435612`。展開 smoke ok・seibunka true。資産・NOTICE あり。pkg 計測 base RTF 0.13 / default 0.139。`8_pack.log` |
| 9 UI | API OK / 画面はユーザー確認待ち | 起動後（モデル読込後）: engine_kind=native、textproc.seibunka=True、seibunka_scorer=ngram+ranker、text_options_switchable=True。画面 1〜4 は未目視。`9_ui.log` |

## 手順 6 計測表

| ケース | 読み込み 秒 | ASR RTF | 最大メモリ MB | テキスト CPU RTF | 正文化 | 文脈補正 | text_latency_max | text_degraded |
|---|---|---|---|---|---|---|---|---|
| base | 9.83 | 0.101 | 420 | 0 | off | off | 0 | 0 |
| default | 9.04 | 0.123 | 689 | 0.084 | ngram+ranker（30） | ngram（確定 0、語 11） | 16.704 | 0 |
| lfm | スキップ | — | — | — | — | — | — | — |
| diar | 9.31 | 0.155 | 799 | 0.103 | ngram+ranker（32） | ngram（確定 0、語 12） | 19.322 | 0 |
| nocorr | 8.62 | 0.098 | 444 | 0.002 | ngram+ranker（30） | off | 0.138 | 0 |

### init_sec（秒）

| ケース | total | asr | diarization | text |
|---|---|---|---|---|
| base | 9.823 | 9.781 | 0 | 0 |
| default | 9.036 | 8.965 | 0 | 1.857 |
| diar | 9.307 | 9.233 | 2.006 | 1.966 |
| nocorr | 8.615 | 8.545 | 0 | 1.65 |

合格目安との比較:
- base ASR RTF ≤ 0.15: **OK**（0.101）
- default ≤ base×1.1: **NG**（0.123 / 0.101 ≈ 1.22）
- 正文化件数＝確定数: **OK**（30=30）
- text CPU RTF ≤ 0.05: **NG**（0.084）
- 最大メモリ ≤ base+300: **OK**（689 ≤ 720）
- diar ASR RTF ≤ 0.2: **OK**（0.155）
- lfm スキップ: **OK**

## 気づいた誤り（正文化・句読点）
- default: 「きかせたかった」→「聞かせたかった」（かな→漢字。意味は維持）
- diar: 「気象庁は？」と切れ、「ヤンバルクイナとの出会いは4年。」（40年→4年）— 話者分離ありの分割・置換に注意
- 意味が変わる明らかな誤変換（しろよ→白よ等）は見えず

## 失敗の詳細

### 手順 2 ctest（SecureStore）
- コマンド: `ctest --test-dir build -C Release --output-on-failure`
- `tests/cpp/unit_tests.cpp` 543 行付近: `SaveSecureStore` 失敗、`SEAVPE01` / `IsEncryptedStoreFile` / `LoadSecureStore` など 13 CHECK 失敗
- 推定: Windows DPAPI / ユーザーコンテキストで暗号化ストアが書けない（コード未変更）

### 手順 4 Python access violation
- コマンド: `cd python; C:\py311\python.exe -m pytest -q tests -rs`
- `Windows fatal exception: access violation`（0xC0000005）
- スタック: `sherpa_embed_asr\pipeline\engine.py` line 213 `init`（`test_diagnostics` / `test_phase19_transcript`）
- 環境: site-packages に `asr_sherpa_lfm_harness` editable も同居

### 手順 5
- `tests/test_voiceprint_secure.py::test_store_is_encrypted_reopens_and_one_speaker_can_be_erased` AssertionError（暗号化ストア）

## zip
- `D:\DX\sherpa-embed-asr\dist\sherpa-embed-asr-0.18.0-windows-x64.zip`
- 244,390,025 bytes / sha256 `28e8cb96b466e4721f13109f8df3e229c07f5b3c836d8ebb697dbf80d8435612`（未コミット）

## 画面確認のお願い（手順 9）
展開済み: `C:\tmp\sea_pkg\sherpa-embed-asr` で `.\asr-bench-web.cmd` を起動し、次を確認して結果を返信ください。
1. 環境タブで「動作中: 正文化（文字 n-gram）」表示・チェック切替で再読込
2. ファイルタブで WAV 文字起こし・正文／原文・コピー/TXT/SRT
3. リアルタイムでマイク確定に正文
4. 文脈補正チェック時、llama 無しなので「使えません」＋正文化は動く
