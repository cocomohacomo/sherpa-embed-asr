# 配布パッケージ作成の指示（Cursor エージェント用、Windows 実機）

この文書を Cursor のエージェントに渡し、上から順に実行させる。対象は main の 0.15.0
（複数チャンネル入力・近いマイクの音源分離、LLM インターフェース /2、ダウンサイジング・エンコーダの事前最適化、声紋 DB の暗号化。[DOWNSIZING.md](DOWNSIZING.md)・[VOICEPRINT_ENCRYPTION.md](VOICEPRINT_ENCRYPTION.md)）。

---

## Cursor に貼るプロンプト

```text
あなたは Windows 実機（D:\DX\sherpa-embed-asr）で sherpa-embed-asr 0.15.0 の配布パッケージを作り、検証して報告するエージェントです。
docs\CURSOR_PACKAGE.md の「手順」を上から順に実行してください。

約束事:
- コードやスクリプトは直さない。失敗したら、エラー全文・実行したコマンド・環境を報告に書き、続けられる手順は続ける。
  手順が続けられないビルドエラーだけは原因を調べて報告する（修正案は書いてよいが適用しない）。
- 各手順の出力は benchmark_out\package\logs\<手順番号>.log に保存する（2>&1 | Tee-Object）。
- シェルは PowerShell。長い処理は完了まで待ち、手順を並行させない。
- 足りないツールは勝手にインストールしない（報告に書く）。LFM（-WithLfm）は使わない。
- 最後に docs\real_machine\PACKAGE_<yyyymmdd>_<PC名>.md を報告テンプレートどおりに作り、
  ブランチ claude/modest-hypatia-939e4o にコミットして push する。main へのマージはしない。
- zip 本体はコミットしない（大きい）。パスと大きさと sha256 だけ報告に書く。
```

---

## 手順

### 0. 準備

```powershell
cd D:\DX\sherpa-embed-asr
git fetch origin
git checkout claude/modest-hypatia-939e4o
git pull origin claude/modest-hypatia-939e4o
git log --oneline -3
git diff --stat origin/main   # 何も出ないこと（main と同じ内容 = 0.15.0）
Select-String -Path CMakeLists.txt -Pattern "VERSION 0.15.0"   # 1 行出ること
New-Item -ItemType Directory -Force benchmark_out\package\logs | Out-Null
$PY = "C:\py311\python.exe"   # 無ければ python
```

前提の確認（足りなければ報告に書く）:

| 項目 | 確認 | 期待 |
|---|---|---|
| Visual Studio 2022（C++） | `& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property displayName` | 表示される |
| CMake | `cmake --version` | 3.20 以上 |
| Python 3.11 | `& $PY --version` | 3.11.x |
| sherpa-onnx C API | `$env:SHERPA_ONNX_ROOT`、または `build\CMakeCache.txt` の `SHERPA_ONNX_ROOT` | `include\sherpa-onnx\c-api\c-api.h` がある |
| ディスクの空き | `Get-PSDrive D` | 5 GB 以上 |

### 1. モデルと資産

```powershell
.\scripts\windows\fetch_models.ps1 2>&1 | Tee-Object benchmark_out\package\logs\1.log
& $PY scripts\fetch_text_assets.py --only seibunka 2>&1 | Tee-Object -Append benchmark_out\package\logs\1.log
```

確認: 次のファイルがある。

- `models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\decoder-epoch-99-avg-1.int8.onnx`（0.14.0 から既定。約 3 MB）
- `models\campplus_split\campplus_trunk.onnx` と `campplus_head.onnx`
- `models\seibunka\kana_kanji.tsv`

`campplus_split` が無いときは報告に書く（パッケージには分割前の CAM++ が代わりに入る）。

### 2. パッケージ作成（LFM なし、既定）

```powershell
.\scripts\windows\pack_distro.ps1 -NoFetch 2>&1 | Tee-Object benchmark_out\package\logs\2.log
```

成功の条件（ログの最後）:

- `optimized: ...encoder-epoch-99-avg-1.int8.onnx.opt`（エンコーダの事前最適化。`warning: encoder not optimized` が出たら報告に書く。パッケージは元のモデルで作られる）
- `engine smoke: {... "ok": true ... "seibunka": true ...}`（`load_sec` の値を報告に書く。エンジンの起動時間）
- `bundle: OK`
- `dist\sherpa-embed-asr-0.15.0-windows-x64.zip` と `.sha256` ができる

報告に書くこと:

- zip の大きさ（`(Get-Item dist\sherpa-embed-asr-0.15.0-windows-x64.zip).Length`）と sha256
- 展開前フォルダ `dist\sherpa-embed-asr` の大きさ
- 前回（r3、0.13.0-phase19）は 288,628,685 bytes。LFM なし・int8 デコーダ・CAM++ 1 つ・sherpa-onnx wheel なしで小さくなる見込み（Linux 版の 0.15.0 は tar.gz で約 245 MB）

### 3. 中身の確認

```powershell
$D = "dist\sherpa-embed-asr"
Get-ChildItem $D\bin -Name                 # sherpa_embed_asr.dll, sherpa-onnx-c-api.dll, onnxruntime.dll, VC++ ランタイム,
                                           # exe 4 つ（asr_bundle_check, asr_events_jsonl, asr_demo_file, asr_optimize_model）
$E = "models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\encoder-epoch-99-avg-1.int8.onnx"
(Get-FileHash $D\$E).Hash -ne (Get-FileHash $E).Hash   # True（パッケージのエンコーダは事前最適化版）
(Get-Item $D\$E).Length; (Get-Item $E).Length          # 大きさ（最適化版は元とほぼ同じか少し小さい）
Test-Path $D\bin\llama.dll                 # False（LFM なし）
Test-Path $D\models\lfm                    # False
Get-ChildItem $D\models -Recurse -File | Select-Object FullName, Length | Format-Table -AutoSize
Get-ChildItem $D\docs -Name                # CONFIG.md, MULTICHANNEL_PLAN.md, USER_EVAL.md, LLM_INTERFACE.md, DOWNSIZING.md, VOICEPRINT_ENCRYPTION.md など
Test-Path $D\scripts\eval_user_recordings.py
& $D\python\python.exe -c "import sherpa_onnx" 2>&1   # ModuleNotFoundError になること（wheel を同梱しない）
```

期待:

- `models\` に分割前の `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` が無く、`campplus_split\` がある
- ASR のデコーダは `decoder-epoch-99-avg-1.int8.onnx`（fp32 の `decoder-epoch-99-avg-1.onnx` は無い）

### 4. 別フォルダに展開して動作確認

リポジトリと無関係の場所で、PATH や環境変数なしに動くことを確かめる。

```powershell
$X = "C:\tmp\sea_pkg_015"
if (Test-Path $X) { Remove-Item -Recurse -Force $X }
Expand-Archive dist\sherpa-embed-asr-0.15.0-windows-x64.zip -DestinationPath $X
$P = Join-Path $X "sherpa-embed-asr"
& $P\bin\asr_bundle_check.exe 2>&1 | Tee-Object benchmark_out\package\logs\4.log
& $P\bin\asr_events_jsonl.exe $P\testdata\fixtures\mic_clip_5s.wav --options "emit_partials=0" 2>&1 |
    Select-Object -First 5 | Tee-Object -Append benchmark_out\package\logs\4.log
```

LLM インターフェース /2 の確認（`llm_context` に `t0_unix`・`channel`・`char_times`・`audio` がある）:

```powershell
& $P\bin\asr_events_jsonl.exe $P\testdata\fixtures\mic_clip_5s.wav --options "emit_partials=0;llm_context=1" 2>&1 |
    Select-String "llm-context/2" | Select-Object -First 1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

複数チャンネル入力の確認（2 チャンネルの WAV を作り、話者がマイクごとに分かれること）:

```powershell
& $P\python\python.exe -c @"
import numpy as np, soundfile as sf
a, sr = sf.read(r'$P\testdata\fixtures\mic_clip_5s.wav', dtype='float32')
n = len(a) * 2 + sr
x = np.zeros((n, 2), np.float32)
x[:len(a), 0] = a; x[len(a)//2:len(a)//2+len(a), 1] += a * 0.9
x[:, 1] += 0.25 * np.roll(x[:, 0], 48); x[:, 0] += 0.25 * np.roll(x[:, 1], 48)
sf.write(r'C:\tmp\mc_test.wav', x, sr, subtype='PCM_16')
"@
& $P\bin\asr_events_jsonl.exe C:\tmp\mc_test.wav --options "emit_partials=0;input_mode=separate" 2>&1 |
    Select-String '"type":"final"' | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: final の `spk_id` が `ch_0` と `ch_1` に分かれる（同じ音声なので文字は似ていてよい）。

起動時間の比較（事前最適化の効果。目標機で一番知りたい値）。元のエンコーダに差し替えた別フォルダと、それぞれ 3 回ずつ測る:

```powershell
$P0 = "C:\tmp\sea_pkg_015_orig"
if (Test-Path $P0) { Remove-Item -Recurse -Force $P0 }
Copy-Item -Recurse $P $P0
Copy-Item -Force $E (Join-Path $P0 $E)                 # 元の（最適化前の）エンコーダ
foreach ($dir in @($P, $P0, $P, $P0, $P, $P0)) {
  $t = Measure-Command { & $dir\bin\asr_events_jsonl.exe $dir\testdata\fixtures\mic_clip_5s.wav --options "emit_partials=0" | Out-Null }
  "{0}  {1:N2} s" -f $dir, $t.TotalSeconds | Tee-Object -Append benchmark_out\package\logs\4.log
}
Remove-Item -Recurse -Force $P0
```

期待: `sea_pkg_015`（最適化版）の方が短い（開発機では起動 1.43 → 1.11 秒。1 回目は読み込みのため長くてよい）。

### 5. ベンチアプリ（展開したフォルダから）

```powershell
cd $P
.\ベンチマーク起動.cmd
```

ブラウザで次を確認し、結果を報告に書く（スクリーンショットは不要。言葉で）。

1. 環境タブの「動作条件」に失敗（赤）が無い。sherpa-onnx が「なし」でも失敗にならないこと
2. テキスト処理の欄に「複数チャンネルの入力」（自動 / 話者ごとのマイク / 混合）がある
3. ファイルタブで `C:\tmp\mc_test.wav` を文字起こし → 話者が「マイク 1」「マイク 2」、
   注意書きに「2 チャンネルを話者ごとのマイクとして文字起こししました」（自動判定が mix を選んだ場合は「混合しました」でもよい。どちらだったか書く）
4. 「話者を直す」で名前を付けると表示が変わる。「移す」「まとめる」が出ない
5. 確定文の末尾の印（✎、提案 N、（重なり））が、文の最後の行で改行されずに並ぶ
6. `testdata\fixtures\mic_clip_5s.wav`（1 チャンネル）は従来どおり（spk_0 など、「移す」「まとめる」が出る）

7. 起動時にコンソール（黒い画面）が出ない。ブラウザのタブを ✗ で閉じると、数秒（約 6 秒）でアプリが終わる（タスクマネージャーで pythonw.exe が消える）。再読み込み（F5）では終わらない
8. 設定タブでテキスト処理（例: 正文化 OFF）と会議中の用語を変えて終了し、もう一度起動すると同じ設定で始まる。
   `%LOCALAPPDATA%\sherpa-embed-asr\` に `settings.json` がある
9. ファイルタブで文字起こしした行の **▶** で、その区間の音声が流れる（■ で止まる）。リアルタイムでも確定した行の ▶ で流れる
10. 声紋タブで「ファイルから事前登録」→「声紋を保存」。`%LOCALAPPDATA%\sherpa-embed-asr\voiceprints.oed` の先頭 8 バイトが `SEAVPE01` で、
    登録名が中に読めないこと（`Select-String -Path ... -Pattern <登録名> -Encoding UTF8` が何も返さない）。アプリを再起動して登録が残っている。
    一覧の「抹消」で消え、再起動しても戻らない
11. （できれば）別の Windows ユーザーで同じ `voiceprints.oed` を `SHERPA_EMBED_ASR_USER_DIR` で指して起動すると、声紋が読めず（警告）、ファイルが上書きされない

終わったら（7 で閉じていなければ）画面の「終了」で閉じる。

### 6. 報告テンプレート

`docs\real_machine\PACKAGE_<yyyymmdd>_<PC名>.md`:

```markdown
# 配布パッケージ作成 <yyyy-mm-dd> <PC名>
- CPU / RAM / OS:
- コミット: （git log --oneline -1）
- sherpa-onnx: （SHERPA_ONNX_ROOT）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | | int8 デコーダ / campplus_split / kana_kanji の有無 |
| 2 作成 | | zip の大きさ・sha256、展開前の大きさ、`optimized:` の行、engine smoke（`load_sec`）、bundle check |
| 3 中身 | | exe 4 つ、エンコーダが最適化版（ハッシュが元と違う）、llama.dll / lfm / 分割前 CAM++ / fp32 デコーダが無いこと、docs と scripts、sherpa_onnx が import できないこと |
| 4 展開後の動作 | | bundle check、final、llm-context/2 のフィールド、複数チャンネル（ch_0 / ch_1）、起動時間（最適化版 / 元、各 3 回） |
| 5 ベンチ | | 1〜11 の確認結果 |

気づいたこと:
```
