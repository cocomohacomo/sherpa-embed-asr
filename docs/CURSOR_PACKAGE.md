# 配布パッケージ作成の指示（Cursor エージェント用、Windows 実機）

この文書を Cursor のエージェントに渡し、上から順に実行させる。対象は main の 0.14.0
（複数チャンネル入力、LLM インターフェース /2、ダウンサイジング。[DOWNSIZING.md](DOWNSIZING.md)）。

---

## Cursor に貼るプロンプト

```text
あなたは Windows 実機（D:\DX\sherpa-embed-asr）で sherpa-embed-asr 0.14.0 の配布パッケージを作り、検証して報告するエージェントです。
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
git log --oneline -3          # main と同じ内容（0.14.0）であること
New-Item -ItemType Directory -Force benchmark_out\package\logs | Out-Null
$PY = "C:\py311\python.exe"   # 無ければ python
```

前提の確認（足りなければ報告に書く）:

| 項目 | 確認 | 期待 |
|---|---|---|
| Visual Studio 2022（C++） | `& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property displayName` | 表示される |
| CMake | `cmake --version` | 3.20 以上 |
| Python 3.11 | `& $PY --version` | 3.11.x |
| sherpa-onnx C API（**TTS なし**） | `$env:SHERPA_ONNX_ROOT`、または `build\CMakeCache.txt` の `SHERPA_ONNX_ROOT` | `include\sherpa-onnx\c-api\c-api.h` がある。公式の `sherpa-onnx-v1.12.23-win-x64-shared-no-tts.tar.bz2`（または `-DSHERPA_ONNX_ENABLE_TTS=OFF` のビルド）。通常版は espeak-ng（GPL-3.0）を含むので、手順 2 のライセンス検査で止まる |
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

- `engine smoke: {... "ok": true ... "seibunka": true ...}`
- `License check OK: ...`（`scripts\check_distro_licenses.py`。失敗したら表示された項目を報告に書く）
- `VC++ runtime from ...\VC\Redist\MSVC\...` が出る（出ずに警告なら、その文面を報告に書く）
- `bundle: OK`
- `dist\sherpa-embed-asr-0.14.0-windows-x64.zip` と `.sha256` ができる

報告に書くこと:

- zip の大きさ（`(Get-Item dist\sherpa-embed-asr-0.14.0-windows-x64.zip).Length`）と sha256
- 展開前フォルダ `dist\sherpa-embed-asr` の大きさ
- 前回（r3、0.13.0-phase19）は 288,628,685 bytes。LFM なし・int8 デコーダ・CAM++ 1 つ・sherpa-onnx wheel なしで小さくなる見込み

### 3. 中身の確認

```powershell
$D = "dist\sherpa-embed-asr"
Get-ChildItem $D\bin -Name                 # sherpa_embed_asr.dll, sherpa-onnx-c-api.dll, onnxruntime.dll, VC++ ランタイム, exe 3 つ
Test-Path $D\bin\llama.dll                 # False（LFM なし）
Test-Path $D\models\lfm                    # False
Get-ChildItem $D\models -Recurse -File | Select-Object FullName, Length | Format-Table -AutoSize
Get-ChildItem $D\docs -Name                # CONFIG.md, MULTICHANNEL_PLAN.md, USER_EVAL.md, LLM_INTERFACE.md, DOWNSIZING.md など
Test-Path $D\scripts\eval_user_recordings.py
& $D\python\python.exe -c "import sherpa_onnx" 2>&1   # ModuleNotFoundError になること（wheel を同梱しない）
& $D\python\python.exe -c "import av" 2>&1            # ModuleNotFoundError（FFmpeg を同梱しない）
& $D\python\python.exe -c "import soundfile" 2>&1     # ModuleNotFoundError（libsndfile を同梱しない）
Get-ChildItem $D\python\Lib\site-packages\_sounddevice_data\portaudio-binaries -Name   # libportaudio64bit.dll だけ
```

期待:

- `models\` に分割前の `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` が無く、`campplus_split\` がある
- ASR のデコーダは `decoder-epoch-99-avg-1.int8.onnx`（fp32 の `decoder-epoch-99-avg-1.onnx` は無い）

### 4. 別フォルダに展開して動作確認

リポジトリと無関係の場所で、PATH や環境変数なしに動くことを確かめる。

```powershell
$X = "C:\tmp\sea_pkg_014"
if (Test-Path $X) { Remove-Item -Recurse -Force $X }
Expand-Archive dist\sherpa-embed-asr-0.14.0-windows-x64.zip -DestinationPath $X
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
import numpy as np, wave
with wave.open(r'$P\testdata\fixtures\mic_clip_5s.wav', 'rb') as w:
    sr = w.getframerate(); a = np.frombuffer(w.readframes(w.getnframes()), '<i2') / 32768.0
n = len(a) * 2 + sr
x = np.zeros((n, 2), np.float32)
x[:len(a), 0] = a; x[len(a)//2:len(a)//2+len(a), 1] += a * 0.9
x[:, 1] += 0.25 * np.roll(x[:, 0], 48); x[:, 0] += 0.25 * np.roll(x[:, 1], 48)
with wave.open(r'C:\tmp\mc_test.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())
"@
& $P\bin\asr_events_jsonl.exe C:\tmp\mc_test.wav --options "emit_partials=0;input_mode=separate" 2>&1 |
    Select-String '"type":"final"' | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: final の `spk_id` が `ch_0` と `ch_1` に分かれる（同じ音声なので文字は似ていてよい）。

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
6b. M4A / MP3 の読み込み（Windows の Media Foundation）: スマートフォンの録音（.m4a）と .mp3 を 1 つずつ
   ファイルタブで文字起こしし、文字が出ること・注意書き / エラーの有無を書く。手元に無ければ Windows の
   「サウンド レコーダー」アプリで録音すると .m4a ができる。コマンドで確かめる場合:
   `& $P\python\python.exe -c "import sys; sys.path[:0]=[r'$P\benchmark']; from audio_decoders import read_with_media_foundation as r; f,sr,c=r(r'<録音.m4a>'); print(f.shape, sr, c)"`
   → `(フレーム数, チャンネル数) サンプリング周波数 AAC` が出ること

7. 起動時にコンソール（黒い画面）が出ない。ブラウザのタブを ✗ で閉じると、数秒（約 6 秒）でアプリが終わる（タスクマネージャーで pythonw.exe が消える）。再読み込み（F5）では終わらない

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
| 2 作成 | | zip の大きさ・sha256、展開前の大きさ、engine smoke、bundle check |
| 3 中身 | | llama.dll / lfm / 分割前 CAM++ / fp32 デコーダが無いこと、docs と scripts、sherpa_onnx が import できないこと |
| 4 展開後の動作 | | bundle check、final、llm-context/2 のフィールド、複数チャンネル（ch_0 / ch_1） |
| 5 ベンチ | | 1〜7 の確認結果 |

気づいたこと:
```
