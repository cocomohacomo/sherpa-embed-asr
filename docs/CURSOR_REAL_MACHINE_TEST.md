# 実機テスト指示（Cursor エージェント用、Windows 実機）

この文書は、Cursor のエージェントが Windows 実機（目標機: i5-10310U 相当、`D:\DX\sherpa-embed-asr`）で上から順に実行するための指示です。
対象は 2026-11-10 の変更です。

- 句読点の BiGRU 混合（[PUNCT_NN.md](PUNCT_NN.md)）
- 正文化の文字 n-gram 化（[SEIBUNKA_TINY.md](SEIBUNKA_TINY.md)）
- ベンチのテキスト処理 UI と配布パッケージ

## エージェントへの約束事

- **コードは直さない**。失敗したら、エラー全文・実行したコマンド・環境を報告に書き、次の手順へ進む。
  ただし、手順が続けられないビルドエラーだけは原因を調べて報告する（修正案は書いてよいが適用しない）。
- 各手順の出力は `benchmark_out\real_machine\logs\<手順番号>.log` に保存する（`2>&1 | Tee-Object`）。
- 最後に「報告テンプレート」を埋めた `docs\real_machine\RESULT_<yyyymmdd>_<PC名>.md` を作る。
  作業ブランチにコミットして push する。main へのマージはユーザーの指示があるときだけ。
- シェルは PowerShell。長い処理（ビルド・テスト）は完了まで待つ。途中で別の手順を並行させない（計測値が狂う）。
- 計測中（手順 6・7）は、他の重いアプリ（ブラウザの動画、ビルド、ウイルススキャン）を止めるようユーザーに一言頼む。

## 0. 準備

```powershell
cd D:\DX\sherpa-embed-asr
git fetch origin
git checkout claude/modest-hypatia-939e4o
git pull origin claude/modest-hypatia-939e4o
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
| llama.cpp（任意） | `$env:LLAMA_CPP_ROOT` | 無ければ LFM の項目は「スキップ」でよい |

以下、`$PY` は使う Python（例: `$PY = "C:\py311\python.exe"`）。

## 1. モデルと資産

```powershell
.\scripts\windows\fetch_models.ps1
& $PY scripts\fetch_text_assets.py --only seibunka      # かな漢字表（正文化に必須、約 10 MB）
# llama.cpp があるときだけ:
# & $PY scripts\fetch_text_assets.py --only lfm
```

確認: `models\seibunka\kana_kanji.tsv` と `NOTICE` がある。
`configs\seibunka_ngram.bin`（3.6 MB）、`configs\seibunka_keep.tsv`、`configs\punct_ja_gru.bin`（0.8 MB）はリポジトリに入っている。

## 2. ビルド

```powershell
cmake -S . -B build -A x64            # llama.cpp があれば -DLLAMA_CPP_ROOT=$env:LLAMA_CPP_ROOT を付ける
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

期待: ビルド成功、`ctest` 全件成功（C++ 単体テスト。語境界・かな慣用表のテストを含む）。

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
& $PY benchmark\real_machine_check.py --out benchmark_out\real_machine 2>&1 | Tee-Object benchmark_out\real_machine\logs\6_measure.log
```

- モデル同梱の発話 5 本を 3 回つないだ約 150 秒の音声を、4 つの設定でそれぞれ別プロセスで処理する。
- 結果は `benchmark_out\real_machine\real_machine_check.md` と `.json` に出る。

| ケース | 内容 | 合格の目安（目標機） |
|---|---|---|
| base | 正文化・文脈補正なし、従来の句読点 | ASR RTF ≤ 0.15 |
| default | 製品既定＝フルスペック（正文化＝文字 n-gram＋BiGRU、文脈補正＝軽量版＋会議の語、句読点＝混合） | ASR RTF が base の 1.1 倍以内。正文化の件数＝確定数。テキスト CPU RTF ≤ 0.05。最大メモリが base ＋ 300 MB 以内（聞き直しが起きると認識器 約 250 MB が増える）。文脈補正の欄が `ngram` |
| lfm | 正文化・文脈補正とも LFM | llama.cpp が無ければ「スキップ」で合格。ある場合はテキスト CPU RTF ≤ 1.5（開発機 0.18） |
| diar | 既定 ＋ 話者分離 | ASR RTF ≤ 0.2 |

開発機（4 コアのクラウド VM、目標機の約 4.3 倍速）での値は次のとおり。目標機では RTF が 4〜5 倍になる見込み。

| ケース | 読み込み 秒 | ASR RTF | 最大メモリ | テキスト CPU RTF |
|---|---|---|---|---|
| base | 1.11 | 0.009 | 483 MB | 0 |
| default | 1.33 | 0.009 | 505 MB | 0.000 |
| lfm | 1.13 | 0.191 | 1244 MB | 0.183 |
| diar | 1.22 | 0.018 | 584 MB | 0.000 |

- 読み込み秒は r3 の実機で 18〜20 秒だった。今回の版で認識器の二重読み込みをなくしたので、短くなるはず（開発機 2.5 秒 → 1.1 秒）。値を報告に書く。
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
.\scripts\windows\pack_distro.ps1 2>&1 | Tee-Object benchmark_out\real_machine\logs\8_pack.log
# llama.cpp があるとき: .\scripts\windows\pack_distro.ps1 -LlamaCppRoot $env:LLAMA_CPP_ROOT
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
   - LFM を入れた場合は、さらに `models\lfm\LFM2.5-230M-ja-Q8_0.gguf` と `licenses\LFM_Open_License_v1.0.txt`

## 9. ベンチ UI（エージェントは起動と API 確認、画面はユーザーに依頼）

```powershell
cd C:\tmp\sea_pkg
Start-Process .\asr-bench-web.cmd
Start-Sleep 30
curl.exe -s -H "X-WDS-Request: 1" http://127.0.0.1:8765/api/state | & $PY -c "import json,sys; e=json.load(sys.stdin)['engine']; print({k:e.get(k) for k in ('engine_kind','textproc','text_options','text_options_switchable')})"
```

- 期待:
  - `engine_kind: native`
  - `textproc.seibunka: True`、`seibunka_scorer: ngram`
  - `text_options_switchable: True`
- ユーザーに、ブラウザで次を確認してもらい、結果を報告に書く。
  1. 「環境」タブ → テキスト処理: 「動作中: 正文化（文字 n-gram）」と表示される。チェックの切り替えでエンジンを読み直す。
  2. ファイルタブ: WAV を文字起こしして「正文／原文」を切り替えられる。コピー・TXT 保存・SRT 保存ができる。
  3. リアルタイムタブ: マイクで話し、確定に正文が反映される。
  4. 文脈補正にチェックを入れたとき:
     - llama.cpp 無しの配布物では「使えません」と表示され、正文化はそのまま動く。
     - llama.cpp 有りの配布物では動作中になる。

## 報告テンプレート（`docs\real_machine\RESULT_<yyyymmdd>_<PC名>.md`）

```markdown
# 実機テスト結果 <日付> <PC名>
- CPU / コア / RAM / OS:
- コミット: <git log -1 --oneline>
- llama.cpp: あり / なし

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 資産 | OK / NG | |
| 2 ビルド・ctest | OK / NG | |
| 4 Python テスト | 成功 n / 失敗 n / スキップ n | スキップ理由の一覧 |
| 5 ベンチテスト | 成功 n / 失敗 n | |
| 6 実機計測 | 表を貼る | 合格の目安との比較 |
| 7 句読点ゲート | OK / NG / 未実施 | 「。」F1・「、」F1（混合 / 従来） |
| 8 配布 | OK / NG | zip サイズ、smoke の出力 |
| 9 UI | OK / NG / ユーザー確認待ち | |

## 気づいた誤り（正文化・句読点）
- 例: 「…」→「…」（どの設定で、どの音声で）

## 失敗の詳細
（エラー全文、実行コマンド、環境）
```
