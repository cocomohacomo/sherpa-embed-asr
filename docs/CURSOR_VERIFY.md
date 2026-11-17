# 実機検証の指示（Cursor エージェント用、Windows 実機）— 0.16.0 以降

この文書を Cursor のエージェントに渡し、上から順に実行させる。対象は main の最新（0.16.0 と、その後の改善）。
目的は、開発環境（Linux・4 コア）でしか確かめていないことを、目標機（i5-10310U 相当）で確かめ、**数字で決めること**。

| 確かめること | 決めること |
|---|---|
| 0.16.0 のパッケージ（[CURSOR_PACKAGE.md](CURSOR_PACKAGE.md) 手順 0〜4） | 配布できるか |
| 共有トランクを外したときの RTF と DER（`embed_trunk_share=0`） | 既定を変えるか（[REFACTOR_REPORT.md](REFACTOR_REPORT.md)「共有トランクの再検討」） |
| リアルタイムの画面の更新間隔と確定の遅れ | 途中表示の既定（[REALTIME_FEEDBACK.md](REALTIME_FEEDBACK.md) §6）が目標機でも効くか |
| 同性話者の改善（`relabel_micro_threshold` 0.75）の DER | 目標機でも同じ結果か（[DIAR_SAME_GENDER.md](DIAR_SAME_GENDER.md) §6） |
| C# バインディングのビルド | 追加 API（`Language`、`HomophoneEvidence`、`AddHomophoneEvidence`）がコンパイルできるか |
| ベンチの体感（前回の指摘 A〜E と、新しい設定） | 次の改修の要否 |

---

## Cursor に貼るプロンプト

```text
あなたは Windows 実機（D:\DX\sherpa-embed-asr）で sherpa-embed-asr の実機検証をするエージェントです。
docs\CURSOR_VERIFY.md の「手順」を上から順に実行し、報告を作ってください。

約束事:
- コードやスクリプトは直さない。失敗したら、エラー全文・実行したコマンド・環境を報告に書き、続けられる手順は続ける。
- 各手順の出力は benchmark_out\verify\logs\<手順番号>.log に保存する（2>&1 | Tee-Object）。
- シェルは PowerShell。計測（手順 V2・V3）の間は、ほかの重いアプリ（ブラウザの動画、ビルド、ウイルススキャン）を止めてもらうようユーザーに一言頼む。手順を並行させない。
- 足りないツールは勝手にインストールしない（報告に書く）。ただし手順に書いたデータの取得（JVNV、英語モデル）は行ってよい。
- 会議の録音などユーザーの音声を外部に送らない（この検証はすべてローカルで完結する）。
- 最後に docs\real_machine\VERIFY_<yyyymmdd>_<PC名>.md を報告テンプレートどおりに作り、
  新しいブランチ verify-<yyyymmdd>-<PC名> にコミットして push する。main へのマージはしない。zip はコミットしない。
```

---

## 手順

### V0. パッケージの作成と基本確認

[CURSOR_PACKAGE.md](CURSOR_PACKAGE.md) の **手順 0〜4** をそのまま実行する（ログは `benchmark_out\package\logs\`）。
手順 0 の `git log` の期待値は読み替える: 先頭のコミットが `Merge claude/eloquent-cerf-jy68w7: same-gender DER, …` かそれ以降で、
`docs\CURSOR_VERIFY.md` があること。手順 5（ベンチ）は、この文書の V5 で行う。

```powershell
New-Item -ItemType Directory -Force benchmark_out\verify\logs | Out-Null
$PY = "C:\py311\python.exe"   # 無ければ python
$P  = "C:\tmp\sea_pkg_016\sherpa-embed-asr"   # CURSOR_PACKAGE 手順 4 で展開したフォルダ
```

### V1. 評価用の会議データ（JVNV）を作る

話者分離の DER は、正解の話者ファイル（`.rttm`）がある会議で測る。JVNV の音声から会議を合成する（ネットワーク、数分）。

```powershell
& $PY -m pip install pyarrow soundfile 2>&1 | Tee-Object benchmark_out\verify\logs\V1.log   # 入っていれば何もしない。入れられなければ報告して V2 は fixtures だけで行う
& $PY scripts\fetch_jvnv_manifest.py --per-speaker 40 2>&1 | Tee-Object -Append benchmark_out\verify\logs\V1.log
& $PY scripts\make_ja_meeting_jvnv.py --files 10 2>&1 | Tee-Object -Append benchmark_out\verify\logs\V1.log
Get-ChildItem .cache\eval\ja_meet\meet*.wav | Select-Object Name, Length
```

期待: `.cache\eval\ja_meet\meet00.wav`〜`meet09.wav` と、それぞれの `.rttm`・`.json`。
取得できなかったら（ネットワーク・pyarrow）報告に書き、V2 は DER なし（RTF だけ）で続ける。

### V2. 共有トランクの RTF と DER（既定を決める計測）

同じ会議を、共有トランクあり（既定、`diar`）と、なし（`diar_noshare`）で流す。各ケースは別プロセスで、音声は受け付けられる最速で流す。

```powershell
foreach ($m in "meet00","meet03","meet07") {
  & $PY benchmark\real_machine_check.py --wav .cache\eval\ja_meet\$m.wav --cases diar,diar_noshare `
      --out benchmark_out\verify\trunk_$m 2>&1 | Tee-Object -Append benchmark_out\verify\logs\V2.log
}
```

V1 が失敗したときだけ、代わりに `--wav testdata\fixtures\ja_meeting_synth_16k.wav --repeat 1` で RTF だけ測る（この合成音声の DER は意味が無いので報告に書かない）。

報告に書くこと（会議ごとと平均）: `diar` と `diar_noshare` の **ASR RTF**、**DER**、読み込み秒、最大メモリ。
判断の目安: `diar_noshare` の RTF が `diar` の 1.1 倍以内で DER が下がるなら、共有を外す候補。1.1 倍を超えるなら既定のまま。

### V3. リアルタイムの画面の更新と確定の遅れ

音声を実時間で流し、画面に出る更新（途中表示・確定）の間隔と、確定までの遅れを測る（1 回あたり音声の長さ分かかる）。

```powershell
$W = ".cache\eval\ja_meet\meet00.wav"    # V1 が無ければ testdata\fixtures\ja_meeting_synth_16k.wav
& $PY scripts\eval_display_gaps.py $W --speed 1 --options "" --options "embed_trunk_share=0" 2>&1 |
    Tee-Object benchmark_out\verify\logs\V3.log
& $PY scripts\eval_display_gaps.py $W --speed 1 --no-partials 2>&1 | Tee-Object -Append benchmark_out\verify\logs\V3.log
```

各行は 1 つの JSON。報告に書くこと: `gap_median` / `gap_p95` / `gap_max`（画面の更新の間隔、秒）と
`final_latency_median` / `final_latency_p95`（話し終わりから確定まで、秒）を、途中表示あり・なし、共有トランクあり・なしで。
開発環境（2 コアに制限）の値: 途中表示ありで間隔の中央値 0.31 秒・最大 1.9 秒、確定の遅れ 0.64 / 2.5 秒。途中表示なしで間隔の最大 6.4 秒。

### V4. C# バインディングのビルド

```powershell
dotnet --version 2>&1 | Tee-Object benchmark_out\verify\logs\V4.log
dotnet build csharp\SherpaEmbedAsr.sln -c Release 2>&1 | Tee-Object -Append benchmark_out\verify\logs\V4.log
```

dotnet が無ければ「未実施（dotnet なし）」と書く（インストールしない）。ビルドできたら、警告とエラーの数を書く。
エラーがあれば全文を報告に貼る（直さない）。特に `NativeTypes.cs` の `Language`、`AsrEngine.cs` の `HomophoneEvidence` / `AddHomophoneEvidence`。

### V5. ベンチアプリ（展開したパッケージから）

#### V5-1. ファイルタブ（前回の指摘 A〜E の再確認）

```powershell
cd $P
.\ベンチマーク起動.cmd
```

前回（ブランチ package-report-20261116-PC21T0075）の指摘を、前回と同じ録音（冒頭が欠落した会議。手元に無ければ `.cache\eval\ja_meet\meet00.wav`）で確かめる。

- A. 冒頭（最初の 10 秒）に抜けが無い。前回抜けた「研修のため不在です」が出るか
- B. 「文字起こし」を押してから最初の文字が出るまでの秒数（ストップウォッチで概算）
- C. 文字が数十秒分ずつではなく、読む速さで少しずつ伸びるか
- D. 処理中にスクロール・タブ切り替えが引っかからないか
- E. 「提案 N」が既定で出ない。「表示と保存」の「補正の提案（「提案 N」）を表示する」で出て、迷った箇所が色で示される

#### V5-2. リアルタイムタブ（マイクの代わりに WAV を流す）

いったん画面の「終了」で閉じてから、WAV をマイク代わりにして起動する。

```powershell
$env:ASR_BENCH_LIVE_WAV = (Resolve-Path D:\DX\sherpa-embed-asr\.cache\eval\ja_meet\meet00.wav).Path   # 16 kHz WAV
.\ベンチマーク起動.cmd
```

リアルタイムタブで「開始」し、1〜2 分見て確かめる:

- F. 話している間、いちばん新しい行に「途中」が出て、文字が一定の速さで伸びる（数秒止まってからまとめて出ない）
- G. 確定が来ると「途中」の行が確定の行に置き換わる。処理状況の「遅れ」が 1 秒前後で増え続けない
- H. マイクのある PC なら、`$env:ASR_BENCH_LIVE_WAV` を消して（`Remove-Item Env:ASR_BENCH_LIVE_WAV`）実際に話し、F・G が同じか

#### V5-3. 「話者を聞いて決める」（オプション）

環境タブのテキスト処理で「話者を聞いて決める」に印を付ける（読み直しが走る）。ファイルタブで会議の WAV を文字起こしする。

- I. 文字起こしの上に「この声は誰？」が出る。▶ で区間が流れる。名前を入れて「この名前で」を押すと、その行と同じ声の行に名前が付く
- J. 決まっていない行は「？」になる。「あとで」で次の問いに移る
- 終わったら印を外す（既定に戻す）

#### V5-4. 他の言語（できれば）

英語の Zipformer（約 300 MB の tar.bz2、展開後に使うのは約 70 MB）を `models\` に置く。取得できなければ「未実施」と書く。

```powershell
curl.exe -L -o C:\tmp\en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-en-2023-06-26.tar.bz2
tar -xjf C:\tmp\en.tar.bz2 -C $P\models
```

環境タブで「他の言語」に印を付け、英語の WAV（`$P\models\sherpa-onnx-zipformer-en-2023-06-26\test_wavs\0.wav`）を文字起こしする。

- K. 行に「EN」が付き、「After early nightfall the yellow lamps …」のように文頭だけ大文字・句点付きで出る
- L. 日本語の WAV は従来どおり（EN が付かない）
- 終わったら印を外す

終わったら画面の「終了」で閉じ、`Remove-Item Env:ASR_BENCH_LIVE_WAV` で環境変数を消す。

---

## 報告テンプレート

`docs\real_machine\VERIFY_<yyyymmdd>_<PC名>.md`:

```markdown
# 実機検証 <yyyy-mm-dd> <PC名>（0.16.0 以降）
- CPU / RAM / OS:
- コミット: （git log --oneline -1）
- sherpa-onnx: （SHERPA_ONNX_ROOT）

## V0 パッケージ
（CURSOR_PACKAGE.md の報告テンプレートの手順 1〜4 の表をここに）

## V2 共有トランク
| 会議 | diar RTF | diar_noshare RTF | diar DER | diar_noshare DER | 読み込み 秒 | 最大メモリ MB |
|---|---|---|---|---|---|---|
| meet00 | | | | | | |
| meet03 | | | | | | |
| meet07 | | | | | | |
| 平均 | | | | | | |

## V3 画面の更新と確定の遅れ（秒）
| 条件 | 間隔 中央値 | p95 | 最大 | 確定の遅れ 中央値 | p95 |
|---|---|---|---|---|---|
| 途中表示あり・共有あり | | | | | |
| 途中表示あり・共有なし | | | | | |
| 途中表示なし | | | | | |

## V4 C#
- dotnet: / 結果: / 警告・エラー:

## V5 ベンチ
| 項目 | 結果 | 備考 |
|---|---|---|
| A 冒頭の欠落 | | |
| B 最初の文字まで（秒） | | |
| C 伸び方 | | |
| D 引っかかり | | |
| E 提案の表示 | | |
| F 途中表示が一定の速さ | | |
| G 確定への置き換え・遅れ | | |
| H 実マイク | | |
| I 「この声は誰？」 | | |
| J 「？」と「あとで」 | | |
| K 英語（EN） | | |
| L 日本語はそのまま | | |

気づいたこと:
```
