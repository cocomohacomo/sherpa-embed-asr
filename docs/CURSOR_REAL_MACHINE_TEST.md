# 実機テスト指示（Cursor エージェント用、Windows 実機）

この文書は、Cursor のエージェントが Windows 実機（目標機: i5-10310U 相当、`D:\DX\sherpa-embed-asr`）で上から順に実行するための指示です。
対象は main の 0.20.0（2026-11-24）です。

- エンジン内の LLM はコードごと削除（llama.cpp はビルドに入らない。外部 LLM は `llm_context` だけ、[LLM_INTERFACE.md](LLM_INTERFACE.md)）。
  文脈補正・正文化は文字 n-gram で採点する
- 確定の認識はビームサーチが既定（`asr_beam_search`。会議中に足した語が次の確定から効く）。計測にケース `greedy` を追加
- greedy の欠落対策: `asr_blank_penalty`（既定 0.3、greedy の認識器にだけ効く）と、正文化の節単位のフィラー・感動詞・笑い声の除去
  （[COVERAGE.md](COVERAGE.md) §12）。ケース `greedy` はこの設定で測る
- 設定パック SEASET01（[SETTINGS_PACK.md](SETTINGS_PACK.md)）、配布パッケージ 3 種類（`-Flavor bench|python|lib`）
- テキスト処理の 2 段化: 正文を先に出し、文脈補正はそのあとに行う（[TEXT_WORKER.md](TEXT_WORKER.md) §1.4）
- 11-25 の追加: 音声ファイルは C++ ライブラリが読む（M4A / AAC / WMA は Media Foundation。soundfile / PyAV は無い）、
  保存の暗号化（設定パック・保存セッション・ベンチの保存）、エラーコード、MIT と同梱部品の表記。Windows 専用の部分は
  [CURSOR_VERIFY.md](CURSOR_VERIFY.md) の W0〜W5 で確かめる（この文書の手順とは別に実行する）
- 実機計測の ASR RTF を「最後の確定まで」に変更（テキスト処理の待ちは `flush_rtf` に分けた）
- 声紋ストアの保存失敗に Windows / CNG のエラー番号を付けた（前回 2026-11-21 の SecureStore 失敗の調査用）

## エージェントへの約束事

- **コードは直さない**。失敗したら、エラー全文・実行したコマンド・環境を報告に書き、次の手順へ進む。
  ただし、手順が続けられないビルドエラーだけは原因を調べて報告する（修正案は書いてよいが適用しない）。
- 各手順の出力は `benchmark_out\real_machine\logs\<手順番号>.log` に保存する（`2>&1 | Tee-Object`）。
- 最後に「報告テンプレート」を埋めた `docs\real_machine\RESULT_<yyyymmdd>_<PC名>.md` を作る。
  新しいブランチ real-machine-report-<yyyymmdd>-<PC名> にコミットして push する（main には直接 push しない）。main へのマージはユーザーの指示があるときだけ。
- シェルは PowerShell。長い処理（ビルド・テスト）は完了まで待つ。途中で別の手順を並行させない（計測値が狂う）。
- 計測中（手順 6・7）は、他の重いアプリ（ブラウザの動画、ビルド、ウイルススキャン）を止めるようユーザーに一言頼む。

## 0. 準備

```powershell
cd D:\DX\sherpa-embed-asr
git fetch origin
git checkout main
git pull origin main
git log --oneline -3
New-Item -ItemType Directory -Force benchmark_out\real_machine\logs | Out-Null
```

前提として、次がそろっているか確認する。足りなければ報告に書く（勝手にインストールしない）。

| 項目 | 確認コマンド | 期待 |
|---|---|---|
| Visual Studio 2022（C++ ビルドツール） | `& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property displayName` | 表示される |
| CMake 3.20 以上 | `cmake --version` | 3.20 以上 |
| Python 3.11 | `C:\py311\python.exe --version`（無ければ `python --version`） | 3.11.x |
| curl | `curl.exe --version` | 表示される |
| sherpa-onnx C API | `$env:SHERPA_ONNX_ROOT`、または `build\CMakeCache.txt` の `SHERPA_ONNX_ROOT` | `include\sherpa-onnx\c-api\c-api.h` がある |

以下、`$PY` は使う Python（例: `$PY = "C:\py311\python.exe"`）。

## 1. モデルと資産

```powershell
.\scripts\windows\fetch_models.ps1
& $PY scripts\fetch_text_assets.py                      # かな漢字表（正文化に必須、約 10 MB。LLM は取らない）
```

確認: `models\seibunka\kana_kanji.tsv` と `NOTICE` がある。
`configs\seibunka_ngram.bin`（3.6 MB）、`configs\seibunka_keep.tsv`、`configs\punct_ja_gru.bin`（0.8 MB）はリポジトリに入っている。

## 2. ビルド

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

期待: ビルド成功、`ctest` 全件成功（C++ 単体テスト。語境界・かな慣用表のテストを含む）。

- 前回の `build` に llama.cpp の設定が残っていても、新しい CMakeLists.txt はそれを使わない（`llama.dll` は不要）。
- SecureStore（声紋の暗号化ストア）が失敗したら、ログの `SaveSecureStore failed: ...` の行をそのまま報告に書く。
  末尾の `(Windows error N / 0x...)` または `(... NTSTATUS 0x...)` が原因の手がかり。
  あわせて、`whoami`、`$env:TEMP`、`Test-Path $env:APPDATA\Microsoft\Protect` の結果も書く（DPAPI はユーザーのプロファイルの鍵を使う）。

**ビルドに失敗したら手順 4〜9 は意味を持たない**（古い DLL のまま動き、正文化や新しい句読点のオプションが
`unknown options ignored` で無視される）。その場合は手順 3・5 だけ実行し、残りは「ビルド失敗のため未実施」と書いて報告する。
新しい DLL か確かめるには、手順 6 の警告欄に `unknown options ignored: ... seibunka ...` が出ていないことを見る。

## 3. Python の準備

```powershell
& $PY -m pip install -e .\python
& $PY -m pip install -r benchmark\requirements-dist.txt pytest
```

## 4. Python テスト（C++ と Python の一致を含む）

```powershell
cd python
& $PY -m pytest -q tests -rs 2>&1 | Tee-Object ..\benchmark_out\real_machine\logs\4_python.log
cd ..
```

- 期待: 失敗 0。スキップは Linux 専用（配布物・`cc`・`pkg-config` の例）だけ。
- **`Windows fatal exception: access violation` で止まったとき**（前回 2026-11-21、`pipeline\engine.py` の
  `sherpa_onnx.VoiceActivityDetector` 作成で発生。11-11 の実行では通っていた）は、次を実行して出力を報告に書く。

  ```powershell
  & $PY -c "import sherpa_onnx, onnxruntime, sys; print(sherpa_onnx.__version__, sherpa_onnx.__file__); print(onnxruntime.__version__, onnxruntime.__file__); print(sys.version)" 2>&1
  & $PY -m pip list 2>&1 | Select-String -Pattern "sherpa|onnx|harness|numpy"
  & $PY -X faulthandler -m pytest -q tests\test_diagnostics.py -x 2>&1 | Select-Object -Last 40
  ```

  - `asr_sherpa_lfm_harness` が editable で入っていると、別版の `sherpa_onnx` / `onnxruntime` の DLL が先に読まれることがある。
    その場合は、仮想環境を作り直して確かめる（ユーザーの環境は変えない）:
    `& $PY -m venv C:\tmp\sea_venv; C:\tmp\sea_venv\Scripts\python.exe -m pip install -e .\python pytest` のあと、
    `C:\tmp\sea_venv\Scripts\python.exe -m pytest -q tests -rs` を実行し、両方の結果を書く。
- 今回の変更に直接関係するテスト（スキップされていないことも確認する）:
  - `test_punct_nn_seibunka_tiny`: BiGRU 句読点と n-gram の、Python と C++ の一致
  - `test_seibunka_native`: 正文化が既定で n-gram を使い、確定ごとに正文を出す
  - `test_native_engine`、`test_phase19_transcript`: エンジン全体の Python と C++ の一致（句読点の混合を含む）
  - `test_phase18_punct`、`test_native_text_parity`: 句読点のツールでの一致

## 5. ベンチアプリのテスト

```powershell
cd benchmark
& $PY -m pytest -q 2>&1 | Tee-Object ..\benchmark_out\real_machine\logs\5_bench.log
cd ..
```

期待: 失敗 0（開発環境では 132 件成功・2 件スキップ）。

## 6. 実機計測（速度・メモリ・テキスト処理）

```powershell
& $PY benchmark\real_machine_check.py --cases base,default,greedy,nocorr,diar --out benchmark_out\real_machine 2>&1 | Tee-Object benchmark_out\real_machine\logs\6_measure.log
```

- モデル同梱の発話 5 本を 3 回つないだ約 160 秒の音声を、5 つの設定でそれぞれ別プロセスで処理する。
- ASR RTF は「音声を流し始めてから最後の確定まで」。`flush_rtf`（Flush が返るまで。テキスト処理の完了を待つ）も `.json` にあるので報告に書く。
  前回（0.18.0）は Flush までを ASR RTF としていたので、文脈補正の待ちが入って default が base の 1.22 倍に見えていた。
- 結果は `benchmark_out\real_machine\real_machine_check.md` と `.json` に出る。

| ケース | 内容 | 合格の目安（目標機） |
|---|---|---|
| base | 正文化・文脈補正なし、従来の句読点 | ASR RTF ≤ 0.15 |
| default | 製品既定＝フルスペック（確定はビームサーチ、正文化＝文字 n-gram＋BiGRU、文脈補正＝文字 n-gram＋会議の語、句読点＝混合） | ASR RTF が base の 1.1 倍以内。正文化の件数＝確定数。文脈補正の欄が `ngram`。テキスト CPU RTF ≤ 0.1。`text_latency_max_sec` ≤ 5（確定から正文まで）。最大メモリが base ＋ 300 MB 以内（聞き直しは確定の認識器を共有する） |
| greedy | 既定で確定だけ greedy（`asr_beam_search=0`、`asr_blank_penalty` 0.3 が効く） | 合否なし。default との ASR RTF の比と、確定の文の違い（`.md` の「最初の確定」）を報告に書く |
| nocorr | 既定から文脈補正だけを外す | テキスト CPU RTF ≤ 0.01、`text_latency_max_sec` ≤ 1 |
| diar | 既定 ＋ 話者分離 | ASR RTF ≤ 0.2 |

開発機（クラウド VM を 2 コアに制限、`taskset -c 0,1`）での 0.20.0 の値は次のとおり。

| ケース | 読み込み 秒 | ASR RTF | flush_rtf | 最大メモリ | テキスト CPU RTF | text_latency_max |
|---|---|---|---|---|---|---|
| base | 1.63 | 0.036 | 0.038 | 456 MB | 0 | 0 |
| default | 1.94 | 0.035 | 0.049 | 532 MB | 0.014 | 4.6 s |
| greedy | 1.88 | 0.026 | 0.037 | 774 MB | 0.011 | 4.1 s |
| nocorr | 1.99 | 0.036 | 0.038 | 516 MB | 0 | 2.4 s |
| diar | 1.83 | 0.049 | 0.068 | 595 MB | 0.019 | 6.5 s |

- ビームサーチ（default）は greedy より ASR RTF が約 1.35 倍。代わりに聞き直し用の認識器を作らないので、最大メモリは約 240 MB 少ない。

- 前回の目標機（0.18.0、確定は greedy）: base 0.101、default 0.123（Flush まで）、text CPU RTF 0.084、`text_latency_max` 16.7 秒。
- `nocorr` の正文化そのものは 1 件 1 ms 前後（テキスト CPU RTF 0）。開発機の遅延は、2 コアに制限して
  ASR（実時間の 30 倍以上の速さで流している）と CPU を取り合っているためと見ている（前回の目標機 8 スレッドでは 0.14 秒）。

- 読み込み秒は前回の実機で 8.6〜9.8 秒（`init_sec.asr` がほぼすべて）、配布物の smoke では 7.3 秒だった。開発機は 1.5 秒前後。値を報告に書く。
  - `.json` の各ケースの `init_sec`（`total` / `asr` / `diarization` / `text`、秒）も表にして報告に書く。
    `asr` は認識器と VAD の作成、`diarization`・`text` はそれと並列に読む話者分離モデルとテキスト処理（開発機: asr 1.20、diarization 0.30、text 0.16〜0.21）。
  - 入力補正（[AUDIO_CONDITIONING.md](AUDIO_CONDITIONING.md)、既定で有効）: `.json` の統計に `audio_speech_dbfs` / `audio_gain_db` / `audio_hum_hz` / `audio_clipped` が出る。
    実機のマイクで話したとき（手順 9 の UI）の値も、分かれば報告に書く（例: 音声 −30 dBFS、利得 0 dB）。
  - 2 回目以降の実行で大きく短くなるなら、ディスクの読み込み（初回のキャッシュ、ウイルス対策のスキャン）が原因。1 回目と 2 回目の両方を書く。
- 文脈補正の欄（`ngram（確定 N 件、語 M）`）も報告に書く。

`.json` の各ケースの `text_latency_max_sec`（確定から正文までの最大遅延）と `text_degraded`（補正を省いた件数、通常 0）も報告に書く
（[TEXT_WORKER.md](TEXT_WORKER.md)）。

`.md` の「最初の確定 → 正文」を見て、正文化で次のような誤りが無いかを目で確認し、報告に書く。

- 意味が変わる変換（例: しろよ → 白よ、やりがい → やり外）
- 語の追加や削除
- 文の途中の不自然な「。」「？」

## 7. 句読点の品質ゲート（任意、ネットワークが必要。約 10 分）

CI と同じ評価で、ReazonSpeech の連続セッションでの句読点を確かめる。

```powershell
& $PY -m sherpa_embed_asr.eval corpus fetch --count 60 --block 20 --cache .cache\reazon_ci
& $PY -m sherpa_embed_asr.eval corpus run --cache .cache\reazon_ci --snr none,10 --per-session 20 `
    --set num_threads_asr=1 --label mixed --out benchmark_out\real_machine\reazon_ci.json
& $PY -m sherpa_embed_asr.eval corpus gate --report benchmark_out\real_machine\reazon_ci.json --limits configs\ci_quality_gate.json
# 比較用（従来の句読点だけ）:
& $PY -m sherpa_embed_asr.eval corpus run --cache .cache\reazon_ci --snr none,10 --per-session 20 `
    --set num_threads_asr=1 --set punct_nn_model_path= --label base --out benchmark_out\real_machine\reazon_ci_base.json
```

- 期待: gate が終了コード 0。
- 開発機での値:
  - SNR なし: 「。」F1 75.8%（従来 75.3%）、「、」F1 32%（従来 28%）
  - SNR 10 dB: 「。」F1 74.2%（従来 74.8%）
- CER は句読点に依存しないので、両者で同じになるはず。

## 8. 配布パッケージ

```powershell
.\scripts\windows\pack_distro.ps1 2>&1 | Tee-Object benchmark_out\real_machine\logs\8_pack.log   # bench（既定）。3 種類の確認は docs\CURSOR_PACKAGE.md
```

- 期待: `dist\sherpa-embed-asr-<版>-windows-x64.zip` ができる。
- 作成の途中で `smoke_engine.py --expect-seibunka` が通る（正文化が動かないと zip を作らない）。

確認:

1. zip を `C:\tmp\sea_pkg` に展開する（開発ツリーの外）。
2. `bin\asr_bundle_check.exe` を実行する。
3. `python\python.exe benchmark\smoke_engine.py --expect-seibunka` を実行し、`"ok": true` と `"seibunka": true` が出ることを確かめる。
4. 展開先で実機計測を回す:
   `python\python.exe benchmark\real_machine_check.py --root . --wav D:\DX\sherpa-embed-asr\models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\test_wavs\1.wav --cases base,default --out C:\tmp\sea_pkg_check`
5. 次のファイルがあることを確かめる。
   - `models\seibunka\kana_kanji.tsv`
   - `configs\seibunka_ngram.bin`
   - `configs\punct_ja_gru.bin`
   - `licenses\mozc_dictionary_oss.NOTICE.txt`
   - `licenses\seibunka_ngram.NOTICE.txt`
   - `licenses\Apache-2.0.txt`
   - `bin\llama.dll`・`bin\ggml*.dll`・`models\llm`・`models\lfm` が**無い**こと

## 9. ベンチ UI（エージェントは起動と API 確認、画面はユーザーに依頼）

```powershell
cd C:\tmp\sea_pkg
Start-Process .\asr-bench-web.cmd
Start-Sleep 30
curl.exe -s -H "X-WDS-Request: 1" http://127.0.0.1:8765/api/state | & $PY -c "import json,sys; e=json.load(sys.stdin)['engine']; print({k:e.get(k) for k in ('engine_kind','textproc','text_options','text_options_switchable')})"
```

- 期待:
  - `engine_kind: native`
  - `textproc.seibunka: True`、`seibunka_scorer: ngram+ranker`、`correction_scorer: ngram`
  - `text_options_switchable: True`
- ユーザーに、ブラウザで次を確認してもらい、結果を報告に書く。
  1. 「環境」タブ → テキスト処理: 「動作中: 正文化（文字 n-gram）」と表示される。チェックの切り替えでエンジンを読み直す。
  2. ファイルタブ: WAV を文字起こしして「正文／原文」を切り替えられる。コピー・TXT 保存・SRT 保存ができる。
  3. リアルタイムタブ: マイクで話し、確定に正文が反映される。
  4. 文脈補正にチェックを入れたとき:
     - 「動作中: 文脈補正（文字 n-gram）」と表示される（LLM の表示は無い）。
     - 確定の正文が先に出て、補正が採られた確定だけ、少しあとで文が置き換わる。

## 報告テンプレート（`docs\real_machine\RESULT_<yyyymmdd>_<PC名>.md`）

```markdown
# 実機テスト結果 <日付> <PC名>
- CPU / コア / RAM / OS:
- コミット: <git log -1 --oneline>

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 資産 | OK / NG | |
| 2 ビルド・ctest | OK / NG | |
| 4 Python テスト | 成功 n / 失敗 n / スキップ n | スキップ理由の一覧 |
| 5 ベンチテスト | 成功 n / 失敗 n | |
| 6 実機計測 | 表を貼る | 合格の目安との比較 |
| 7 句読点ゲート | OK / NG / 未実施 | 「。」F1・「、」F1（混合 / 従来） |
| 8 配布 | OK / NG | zip サイズ、smoke の出力、`correction_scorer` が `ngram` か、LLM の DLL・モデルが無いか |
| 9 UI | OK / NG / ユーザー確認待ち | |

## 気づいた誤り（正文化・句読点）
- 例: 「…」→「…」（どの設定で、どの音声で）

## 失敗の詳細
（エラー全文、実行コマンド、環境）
```
