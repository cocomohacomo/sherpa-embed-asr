# 実機テスト結果 2026-12-08 PC-A

- CPU / コア / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 4 コア・8 スレッド / 7.8 GB（8413392896 バイト）/ Microsoft Windows 10 Enterprise LTSC 10.0.17763 64-bit
- 作業ディレクトリ: `C:\tmp\sherpa-embed-asr-real-machine`（`D:\DX\sherpa-embed-asr` は別リモートの汚れた作業ツリーだったため未使用。`D:\DX\ai-asr` の未コミット変更には触れていない）
- コミット: e301809 Relabel: shared B per micro set, cached micro norms; plain live interval without consensus; Reset counter test; corrected relabel timings
- ブランチ: `cursor/real-machine-report-20261208-pc-a-1cc2`（`574dbcb` の子孫。main へは push していない）
- Python: `C:\py311\python.exe` 3.11.3。収集時の cp932 失敗を避けるため、テスト実行ではプロセス環境 `PYTHONUTF8=1` を付けた
- sherpa-onnx: プロセス環境は空だった。既存の `D:\DX\sherpa-embed-asr\third_party\sherpa-onnx\install-openvino`（`include\sherpa-onnx\c-api\c-api.h` あり）を `SHERPA_ONNX_ROOT` にして構成した。新規インストールはしていない
- 前提: Visual Studio Community 2022、CMake 4.0.1、curl 8.13.0。足りないツールのインストールはしていない

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 資産 | OK（初回 NG のあと再実行） | 初回 `fetch_models.ps1` は PowerShell が curl の stderr を停止エラーにして失敗。既存モデルをコピーして再実行し、かな漢字表は `fetch_text_assets.py` が成功。ログ `benchmark_out\real_machine\logs\1.log` |
| 2 ビルド・ctest | ビルド OK / ctest NG | `cmake --build` 終了コード 0。`ctest` は `unit_tests` が 8.79 秒で `0xc0000409`（`ucrtbase.dll`）。ログ `benchmark_out\real_machine\logs\2.log` |
| 4 Python テスト | 全件は未完了。部分: 失敗 11 / 成功はファイル単位 / スキップあり | 全スイートは `VoiceActivityDetector` 作成で access violation。詳細は下 |
| 5 ベンチテスト | 成功 190 / 失敗 0 / スキップ 10 | wx 無し 1、ffmpeg 無し 9。ログ `benchmark_out\real_machine\logs\5_bench.log` |
| 6 実機計測 | 5 ケースとも `ok: true`。合格目安は default のテキスト CPU RTF だけ外れた | 下の表。警告に `unknown options ignored` は無い。ログ `benchmark_out\real_machine\logs\6_measure.log` |
| 7 句読点ゲート | NG | コーパス取得は成功（60 発話、6.6 分）。`corpus run` は ORT API 28 と 1.24.1 の衝突で access violation。F1 は出ていない。ログ `benchmark_out\real_machine\logs\7_punct.log` |
| 8 配布 | NG | numpy の BLAS 無しビルドが失敗し、続けて meson/ninja の再生成が止まった。zip は無い。ログ `benchmark_out\real_machine\logs\8_pack.log` |
| 9 UI | 未実施 | 配布 zip が無いため。画面の目視はユーザー確認待ち（起動できていない） |

## 手順 6 実機計測

音声はモデル同梱 test_wavs 5 本を 3 回つないだ 163.5 秒。ライブラリは `build\Release\sherpa_embed_asr.dll` 0.20.0。計測前の 5 秒間に CPU 0.4 秒以上の他プロセスは無かった。

| ケース | 読み込み 秒 | ASR RTF | flush_rtf | 最大メモリ | テキスト CPU RTF | text_latency_max | text_degraded |
|---|---|---|---|---|---|---|---|
| base | 10.15 | 0.133 | 0.148 | 413 MB | 0 | 0 | 0 |
| default | 10.06 | 0.141 | 0.150 | 490 MB | 0.104 | 2.71 s | 0 |
| greedy | 9.91 | 0.101 | 0.119 | 679 MB | 0.090 | 16.11 s | 0 |
| nocorr | 8.80 | 0.126 | 0.134 | 437 MB | 0.002 | 0.086 s | 0 |
| diar | 9.97 | 0.169 | 0.193 | 553 MB | 0.099 | 3.15 s | 0 |

### init_sec（秒）

| ケース | total | asr | diarization | text |
|---|---|---|---|---|
| base | 10.14 | 10.14 | 0 | 0 |
| default | 10.05 | 10.04 | 0 | 2.079 |
| greedy | 9.906 | 9.902 | 0 | 1.912 |
| nocorr | 8.798 | 8.795 | 0 | 1.698 |
| diar | 9.965 | 9.869 | 1.85 | 2.119 |

読み込みは base 10.15 秒から nocorr 8.80 秒まで下がった。同じケースの 2 周目は取っていない。`asr` がほぼすべてで、開発機の 1.5 秒前後より長い。

### 文脈補正

| ケース | 正文化 | 文脈補正 |
|---|---|---|
| base | off（0 件） | off（確定 0 件、語 0） |
| default | ngram+ranker（30 件、確定数 30） | ngram（確定 0 件、語 7） |
| greedy | ngram+ranker（32 件、確定数 32） | ngram（確定 0 件、語 9） |
| nocorr | ngram+ranker（30 件、確定数 30） | off（確定 0 件、語 0） |
| diar | ngram+ranker（32 件、確定数 32） | ngram（確定 0 件、語 9） |

入力補正は全ケースで有効。`audio_speech_dbfs` -26.1、`audio_gain_db` 0、`audio_hum_hz` 0、`audio_clipped` 0。手順 9 のマイク値は未取得。

`punct_model` は base / default / greedy / nocorr が `rule`、diar が `loglinear+gru`。default の句読点は今回の統計では混合になっていない。

### 合格目安との比較（目標機）

| 目安 | 結果 |
|---|---|
| base ASR RTF ≤ 0.15 | 0.133。以内 |
| default ASR RTF が base の 1.1 倍以内 | 0.141 / 0.133 = 1.06。以内 |
| default の正文化件数 = 確定数 | 30 = 30 |
| default の文脈補正が ngram | ngram（確定 0 件、語 7） |
| default テキスト CPU RTF ≤ 0.1 | 0.104。外れた |
| default `text_latency_max_sec` ≤ 5 | 2.71。以内 |
| default 最大メモリが base + 300 MB 以内 | 490 - 413 = 77 MB。以内 |
| greedy は合否なし | ASR RTF は default の 0.72 倍（0.101 / 0.141）。最初の確定の違いは「ヤンバルクイナとの出会いは今年。」（default）と「ヤンバルクイナとの出会いは40年。」（greedy） |
| nocorr テキスト CPU RTF ≤ 0.01 | 0.002。以内 |
| nocorr `text_latency_max_sec` ≤ 1 | 0.086。以内 |
| diar ASR RTF ≤ 0.2 | 0.169。以内 |

## 気づいた誤り（正文化・句読点）

- default / nocorr / greedy の最初の 6 確定で、正文化が変えたのは「きかせたかった」→「聞かせたかった」だけ。意味が変わる変換、語の追加削除、途中の不自然な句点は、この 6 件には無かった。
- greedy の認識は default と異なり、「今年」が「40年」になっている（正文化の変換ではない）。
- diar の最初の確定は「気象庁は？」で、文頭に不自然な「？」がある。次の正文は「はやくおじいさんにあのおと、このはなしをきかせたかったのです。」→「…聞かせたかったのです。」で、「おとこの」の途中に読点があり、「あの男の話」が「あの音、この話」に分かれて見える。

## 失敗の詳細

### 手順 1

コマンド: `.\scripts\windows\fetch_models.ps1`（`C:\tmp\sherpa-embed-asr-real-machine`）

`scripts\windows\fetch_models.ps1` は `$ErrorActionPreference = Stop`。curl.exe の進捗が stderr に出ると Windows PowerShell が `NativeCommandError` にしてスクリプトが止まる。モデルは残らなかった。

回復: スクリプトは直していない。同じ PC の `D:\DX\sherpa-embed-asr\models` から VAD、Zipformer（`*static*` は除く）、話者埋め込み、segmentation、campplus_split をコピーし、スクリプトを再実行した。再実行は「present」で終わった。`fetch_text_assets.py` は終了コード 0。`models\seibunka\kana_kanji.tsv` 10.7 MB、NOTICE あり。`configs\seibunka_ngram.bin`、`configs\seibunka_keep.tsv`、`configs\punct_ja_gru.bin` はリポジトリ内にあった。

### 手順 2

コマンド:

```
$env:SHERPA_ONNX_ROOT = "D:\DX\sherpa-embed-asr\third_party\sherpa-onnx\install-openvino"
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

構成とビルドは終了コード 0。`sherpa-onnx found at D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`。

ctest:

```
1/1 Test #1: unit_tests .......................Exit code 0xc0000409
***Exception:   8.79 sec
0% tests passed, 1 tests failed out of 1
```

直接実行した `build\Release\sherpa_embed_asr_unit_tests.exe` も終了コード -1073740791（0xC0000409）で標準出力は空。アプリケーション ログ（ID 1000）は faulting module `ucrtbase.dll` 10.0.17763.9376、exception `0xc0000409`、offset `0x6e77e`。`SaveSecureStore failed` は出ていない。

ビルド自体は成功し `build\Release\sherpa_embed_asr.dll` ができたので、手順 3 以降は続けた。

### 手順 4

コマンド（`python` ディレクトリ）: `C:\py311\python.exe -m pytest -q tests -rs`

1. `PYTHONUTF8` 無し: 収集中に `UnicodeDecodeError: 'cp932' codec can't decode byte 0x81`。`tests\test_native_abi.py` が `CMakeLists.txt` を `read_text()` する箇所。収集エラー 2 で中断。
2. `PYTHONUTF8=1` のシステム Python: 約 16% で `Windows fatal exception: access violation`。`pipeline\engine.py` 191 行 `sherpa_onnx.VoiceActivityDetector(...)`。呼び出しは `tests\test_diagnostics.py` の `test_consistency_on_the_fixture_meeting`。終了コード -1073741819。要約行は出ていない。
3. 同じファイル単独: `13 passed in 36.37s`。
4. バージョン（システム Python）: sherpa-onnx 1.13.8、onnxruntime 1.28.0、onnxruntime-openvino 1.24.1。editable に `asr-sherpa-lfm-harness` 0.3.0（`D:\DX\asr-sherpa-lfm\python`）、`sherpa-embed-asr-harness` 0.18.0（`D:\DX\sherpa-embed-asr\python`）。ユーザー環境からは外していない。
5. `C:\tmp\sea_venv` を新規作成し `pip install -e .\python pytest`。解決された sherpa-onnx は 2.0.3。全スイートは同じ access violation。
6. venv で `test_diagnostics.py` より前のファイル: `10 failed, 87 passed, 10 skipped, 1603 subtests passed`。失敗は `scipy` 無し 5、`.cache\eval\ja_meet_tight\meet04.wav` 無し 3、Reazon 取得の HTTP 503 のあと `pyarrow` 無し 2。スキップは Linux の nm、native parity tool、ja_meet_tight、.NET/ffmpeg、CAF/Ogg 用 ffmpeg。
7. 文書が名指しするテスト（venv、`PYTHONUTF8=1`）:
   - `test_punct_nn_seibunka_tiny`: 成功 5 / スキップ 3（native build required）
   - `test_seibunka_native`: 失敗 1 / 成功 5。`assertGreater(st["text_degraded"], 0)` が `0 not greater than 0`
   - `test_phase18_punct`: 成功 4 / スキップ 1（native tool not built）
   - `test_native_text_parity`: 成功 1 / スキップ 7（native parity tool not built）
   - `test_native_engine`: 成功 15（17 分 12 秒）。8 分で打ち切った回は要約前だった
   - `test_phase19_transcript`: 成功 9 / スキップ 1

### 手順 5

コマンド: `C:\py311\python.exe -u -m pytest -q --tb=line -rs`（`benchmark`、`PYTHONUTF8=1`）

`190 passed, 10 skipped, 1 warning in 349.51s`。終了コード 0。スキップ理由は `No module named 'wx'` が 1、`ffmpeg (test fixture encoder) not on PATH` が 9。

### 手順 7

取得:

```
C:\py311\python.exe -m sherpa_embed_asr.eval corpus fetch --count 60 --block 20 --cache .cache\reazon_ci
```

`60 utterances, 6.6 min`。終了コード 0。実行前に Cursor / chrome / node / powershell が 4 秒あたり CPU 0.5〜0.9 秒だったので 60 秒待った。プロセスは止めていない。

`corpus run`（mixed と base）はシステム Python、venv、`SHERPA_ONNX_ROOT` ありなしのどれでも次で落ちた。

```
The requested API version [28] is not available, only API versions [1, 24] are supported in this build. Current ORT Version is: 1.24.1
```

終了コード -1073741819。`benchmark_out\real_machine\reazon_ci.json` はできず、gate は `FileNotFoundError` で終了コード 1。`sherpa_onnx` 単体の import は、`SHERPA_ONNX_ROOT` を外した venv（sherpa-onnx 2.0.3）では成功する。評価本体は Python パイプライン（`SimulateStreamingAsr`）で、同じプロセスに ORT 1.24.1 が入ると API 28 を要求して落ちる。F1 は計測できていない。

### 手順 8

コマンド: `.\scripts\windows\pack_distro.ps1`（`ASR_PYTHON=C:\py311\python.exe`、`SHERPA_ONNX_ROOT` は上記）

1 回目は numpy を BLAS 無しでソースビルドする途中、`C:\Users\<ユーザー名>\AppData\Local\Temp` が文字化けしたパスになり meson が `meson.py` を開けなかった。

```
C:\py311\python.exe: can't open file 'C:\\Users\\<mojibake>\\AppData\\Local\\Temp\\pip-wheel-...\\meson.py': [Errno 2] No such file or directory
ninja: error: rebuilding 'build.ninja': subcommand failed
numpy build without BLAS failed
```

2 回目は `TEMP` と `TMP` を `C:\tmp\sea_pip_tmp` にして再実行した。cmake のインストールまでは進み、`dist\sherpa-embed-asr\bin\sherpa_embed_asr.dll` までは置かれた。numpy の `Preparing metadata` のあと ninja が `build.ninja` を再生成し続け、CPU がほとんど増えない状態が続いたので、そのプロセス木だけ止めた。zip は無い。展開、`asr_bundle_check`、smoke、配布物の中での計測、LLM DLL の不在確認は未実施。

### 手順 9

配布 zip が無いので `C:\tmp\sea_pkg` への展開と `asr-bench-web.cmd` の起動はしていない。API 確認もしていない。ブラウザでの目視はユーザー確認待ち。
