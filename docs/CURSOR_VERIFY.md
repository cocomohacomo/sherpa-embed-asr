# 実機検証の指示（Cursor エージェント用、Windows 実機）— 2026-11-18 版

この文書を Cursor のエージェントに渡し、上から順に実行させる。
対象は main の最新で、`Merge claude/eloquent-cerf-jy68w7: library review fixes, simple Python API (Transcriber)`（2cabed5）以降。
前回の検証（[real_machine/VERIFY_20261117_PC21T0075.md](real_machine/VERIFY_20261117_PC21T0075.md)）の後に入った変更を、目標機（i5-10310U 相当）で確かめる。
前回に済んだ項目（C# のビルド、英語モデルなど）は繰り返さない。

| 確かめること | 前回からの変更 | 決めること |
|---|---|---|
| V0 パッケージ | 前回 NG だった Python の `homophone_evidence()`（ctypes の型）を修正 | 配布できるか |
| V1 Python の簡単な API（`Transcriber`） | 新規（[PYTHON_API.md](PYTHON_API.md)） | Windows でそのまま使えるか |
| V2 日本語を含むフォルダから動くか | モデルのパスを 8.3 の短い名前に変えて sherpa-onnx に渡す（[LIBRARY_REVIEW.md](LIBRARY_REVIEW.md) R3） | 日本語のユーザー名・フォルダで配布できるか |
| V3 壊れた入力 | NaN / Inf / 範囲外の音声を直して続ける（R1） | ドライバの異常で止まらないか |
| V4 表示の待ち | ベンチの表示を差分送信にし、ポーリングを短くし、途中表示の打ち出しを適応的にした（[REALTIME_FEEDBACK.md](REALTIME_FEEDBACK.md) §7） | 目標機で待ちが減ったか（前回の V3 と比べる） |
| V5 共有トランク | なし（前回は 3 会議で結論が出なかった） | 10 会議の平均で既定を変えるか |
| V6 ベンチの目視 | ファイルはエンジンの速さで表示する。リアルタイムの途中表示は届く間隔に合わせる | 体感。前回に未実施だった B・D・H・I・J も確かめる |

---

## Cursor に貼るプロンプト

```text
あなたは Windows 実機（D:\DX\sherpa-embed-asr）で sherpa-embed-asr の実機検証をするエージェントです。
docs\CURSOR_VERIFY.md の「手順」を上から順に実行し、報告を作ってください。

約束事:
- まず git fetch して main の最新に切り替える（git checkout main; git pull）。先頭のコミットが 2cabed5 かそれ以降であること。
- コードやスクリプトは直さない。失敗したら、エラー全文・実行したコマンド・環境を報告に書き、続けられる手順は続ける。
- 各手順の出力は benchmark_out\verify2\logs\<手順番号>.log に保存する（2>&1 | Tee-Object）。
- シェルは PowerShell。空の引数 "" は PowerShell で消えるので使わない（この文書では "base" と書いてある）。
- 計測（V4・V5）の間は、ほかの重いアプリを止めてもらうようユーザーに一言頼む。手順を並行させない。
- 足りないツールは勝手にインストールしない（報告に書く）。
- 会議の録音などユーザーの音声を外部に送らない（この検証はすべてローカルで完結する）。
- 最後に docs\real_machine\VERIFY_<yyyymmdd>_<PC名>.md を報告テンプレートどおりに作り、
  新しいブランチ verify-<yyyymmdd>-<PC名> にコミットして push する。main へのマージはしない。zip はコミットしない。
```

---

## 手順

### V0. パッケージの作成と基本確認

[CURSOR_PACKAGE.md](CURSOR_PACKAGE.md) の **手順 0〜4** をそのまま実行する（ログは `benchmark_out\package\logs\`）。
手順 0 の `git log` の期待値は読み替える: 先頭が 2cabed5 かそれ以降。手順 5（ベンチ）は、この文書の V6 で行う。

特に見ること:

- 手順 4 の `homophone_evidence()` が OverflowError にならず、文字列を返すこと（前回の NG）。
- `docs\PYTHON_API.md` と `python\sherpa_embed_asr\api.py` がパッケージに入っていること。

```powershell
New-Item -ItemType Directory -Force benchmark_out\verify2\logs | Out-Null
$P  = "C:\tmp\sea_pkg_016\sherpa-embed-asr"   # CURSOR_PACKAGE 手順 4 で展開したフォルダ
$PP = "$P\python\python.exe"                    # 同梱の Python（システムの Python は使わない）
Test-Path $P\docs\PYTHON_API.md, $P\python\sherpa_embed_asr\api.py 2>&1 | Tee-Object benchmark_out\verify2\logs\V0.log
```

### V1. Python の簡単な API（展開したパッケージから）

同梱の Python で、環境変数を設定せずに動くことを確かめる。

```powershell
$env:PYTHONPATH = "$P\python"
& $PP -m sherpa_embed_asr $P\python\tests\data\head_drop_12s.wav --diarization --format srt 2>&1 |
    Tee-Object benchmark_out\verify2\logs\V1.log
& $PP -c @"
import time, numpy as np
from sherpa_embed_asr import Transcriber
from sherpa_embed_asr.api import Resampler
from sherpa_embed_asr.audio_io import read_wav
W = r'$P\python\tests\data\head_drop_12s.wav'
t = time.perf_counter()
with Transcriber(diarization=True) as asr:
    print('load_sec', round(time.perf_counter() - t, 2))
    t = time.perf_counter(); r = asr.transcribe(W)
    print('file_sec', round(time.perf_counter() - t, 2), r.speakers, [(s.start, s.end) for s in r.segments])
    print(r.to_text())
    r2 = asr.transcribe(W)
    print('same_times', [(s.start, s.end) for s in r.segments] == [(s.start, s.end) for s in r2.segments])
    pcm, _ = read_wav(W)
    raw = (np.clip(Resampler(16000, 48000)(pcm), -1, 1) * 32767).astype('<i2').tobytes()
    kinds = {}
    for i in range(0, len(raw), 9600):
        for ev in asr.feed(raw[i:i + 9600], sample_rate=48000):
            kinds[ev.kind] = kinds.get(ev.kind, 0) + 1
    tr = asr.finish()
    for ev in asr.poll():
        kinds[ev.kind] = kinds.get(ev.kind, 0) + 1
    print('stream_events', kinds)
    print('stream_text', tr.text.replace(chr(10), ' / '))
"@ 2>&1 | Tee-Object -Append benchmark_out\verify2\logs\V1.log
Remove-Item Env:PYTHONPATH
```

期待:

- SRT に 2 行が出る。1 行目が `00:00:00,230 --> …` 付近で「研修のため」を含む。
- `load_sec`（数秒）と `file_sec` を報告する。
- `same_times True`。
- `stream_events` に `final` と `update` がある。
- `stream_text` に「研修のため」がある。

### V2. 日本語を含むフォルダから動くか

まず、C: ドライブで 8.3 形式の短い名前が作られる設定かを確かめる。そのうえで、パッケージを日本語のフォルダにコピーして動かす。

```powershell
fsutil 8dot3name query C: 2>&1 | Tee-Object benchmark_out\verify2\logs\V2.log   # 管理者でなければ失敗してよい（報告に書く）
$J = "C:\tmp\会議テスト"
if (Test-Path $J) { Remove-Item -Recurse -Force $J }
New-Item -ItemType Directory -Force $J | Out-Null
Copy-Item -Recurse $P "$J\sherpa-embed-asr"
cmd /c "dir /x C:\tmp" 2>&1 | Select-String "会議" | Tee-Object -Append benchmark_out\verify2\logs\V2.log   # 短い名前（例 0B1C~1）が出るか
$env:PYTHONPATH = "$J\sherpa-embed-asr\python"
& "$J\sherpa-embed-asr\python\python.exe" -c @"
from sherpa_embed_asr import Transcriber
R = r'$J\sherpa-embed-asr'
with Transcriber(diarization=True, root=R) as asr:
    print('root', R)
    print(asr.transcribe(R + r'\python\tests\data\head_drop_12s.wav').to_text())
"@ 2>&1 | Tee-Object -Append benchmark_out\verify2\logs\V2.log
Remove-Item Env:PYTHONPATH
```

期待: 文字起こしに「研修のため」が出る。

- 失敗したら、エラー全文と、`dir /x` に短い名前が出たかを報告に書く。
- 8.3 が無効なドライブでは失敗するのが既知の制約。そのときは `fsutil` の結果を添える。
- 終わったら `Remove-Item -Recurse -Force C:\tmp\会議テスト` で消す。

### V3. 壊れた入力で止まらないか

```powershell
$env:PYTHONPATH = "$P\python"
& $PP -c @"
import numpy as np
from sherpa_embed_asr import Transcriber
from sherpa_embed_asr.audio_io import read_wav
pcm, _ = read_wav(r'$P\python\tests\data\head_drop_12s.wav')
bad = pcm.copy(); bad[16000:16100] = np.nan; bad[32000:32010] = np.inf; bad[48000:48010] = -40.0
with Transcriber() as asr:
    print('nan_inf', asr.transcribe(bad).text.replace(chr(10), ' / '))
    print('x32768', len(asr.transcribe(pcm * 32768).segments), 'segments (no exception = OK)')
    print('input_repaired', asr.stats().get('input_repaired'))
"@ 2>&1 | Tee-Object benchmark_out\verify2\logs\V3.log
Remove-Item Env:PYTHONPATH
```

期待:

- `nan_inf` の行に「研修のため」がある。
- `x32768` の行が例外なく出る（int16 の値を float で渡す誤り。切り詰めで音がひどく歪むので、文字は出なくてよい）。
- `input_repaired` が 1 以上。

例外が出たら全文を報告に書く。

### V4. 表示の待ち（前回の V3 と比べる）

リポジトリ（`D:\DX\sherpa-embed-asr`）で、配布 DLL を使って測る（前回と同じ。`SHERPA_EMBED_ASR_ROOT` で DLL を選ぶ）。
JVNV の会議（`.cache\eval\ja_meet\meet00.wav` など）が無ければ、前回の V1 と同じく次で作る:
`scripts\fetch_jvnv_manifest.py --per-speaker 40` → `scripts\make_ja_meeting_jvnv.py --files 10`。

```powershell
$PY = "C:\py311\python.exe"   # 無ければ python
$env:SHERPA_EMBED_ASR_ROOT = $P
$W = ".cache\eval\ja_meet\meet00.wav"
& $PY scripts\eval_display_gaps.py $W --speed 1 --options base --options "embed_trunk_share=0" 2>&1 |
    Tee-Object benchmark_out\verify2\logs\V4.log
& $PY scripts\eval_display_gaps.py $W --speed 1 --no-partials 2>&1 | Tee-Object -Append benchmark_out\verify2\logs\V4.log
Remove-Item Env:SHERPA_EMBED_ASR_ROOT
```

各行は 1 つの JSON。報告に書くこと:

- `gap_median` / `gap_p95` / `gap_max`（画面の更新の間隔）
- `final_latency_median` / `final_latency_p95`（話し終わりから確定まで）
- **`first_text_median` / `first_text_p95`**（新しい指標。話し始めて 0.5 秒の音声が、最初に画面に出るまで）

前回の目標機の値（途中表示あり・共有あり）: 間隔の中央値 0.763 秒、p95 1.843 秒、最大 2.214 秒。確定の遅れ 1.146 / 3.557 秒。

### V5. 共有トランク（10 会議）

前回は 3 会議で、DER が会議によって逆に動いた（meet03 は大幅に改善、meet07 は悪化）。今回は 10 会議の平均で決める。各ケースは別プロセスで、音声は受け付けられる最速で流す（1 会議あたり数分）。

```powershell
foreach ($i in 0..9) {
  $m = "meet0$i"
  & $PY benchmark\real_machine_check.py --root $P --wav .cache\eval\ja_meet\$m.wav --cases diar,diar_noshare `
      --out benchmark_out\verify2\trunk_$m 2>&1 | Tee-Object -Append benchmark_out\verify2\logs\V5.log
}
```

報告に書くこと: 会議ごとの `diar` / `diar_noshare` の ASR RTF と DER、10 会議の平均、DER が下がった会議の数。

判断の目安: `diar_noshare` の平均 RTF が 1.1 倍以内で、平均 DER が下がり、かつ下がった会議が 6 以上なら、共有を外す候補とする。

### V6. ベンチアプリ（展開したパッケージから、目視）

```powershell
cd $P
.\ベンチマーク起動.cmd
```

#### V6-1. ファイルタブ

`$P\python\tests\data\head_drop_12s.wav` と `D:\DX\sherpa-embed-asr\.cache\eval\ja_meet\meet00.wav` を文字起こしする。

- A. 冒頭の「研修のため、不在です。」が出る。
- B. 「文字起こし」を押してから最初の文字が出るまでの秒数を、ストップウォッチで 3 回測る（前回は未実施）。
  - 設定を変えた直後の 1 回目はモデルの読み直しを含むので、別に書く。
- C. 処理中、確定した行がエンジンの速さで増え、終わったときに全部消えて書き直されない。
- D. 処理中にスクロールやタブ切り替えが引っかからない（前回は未実施）。
- E. 「提案 N」が既定で出ない。

#### V6-2. リアルタイムタブ（WAV をマイク代わりに、その後に実マイク）

```powershell
$env:ASR_BENCH_LIVE_WAV = (Resolve-Path D:\DX\sherpa-embed-asr\.cache\eval\ja_meet\meet00.wav).Path
.\ベンチマーク起動.cmd
```

- F. 話している間、いちばん新しい行に「途中」が出て、文字が詰まらずに伸びる。数秒止まってからまとめて出ない。
- G. 確定が来ると「途中」の行が確定の行に置き換わる。処理状況の「遅れ」が増え続けない。
- H. いったん閉じ、`Remove-Item Env:ASR_BENCH_LIVE_WAV` のあとで起動し、実際にマイクで 1 分話す（前回は未実施）。
  - 話し始めてから文字が出るまでの体感（すぐ・1 秒くらい・待たされる）を書く。
  - F・G が同じかを書く。

#### V6-3. 「話者を聞いて決める」（前回はクリック操作が未実施）

環境タブのテキスト処理で「話者を聞いて決める」に印を付け、ファイルタブで meet00 を文字起こしする。

- I. 「この声は誰？」が出る。▶ で区間が流れる。名前を入れて「この名前で」を押すと、その行と同じ声の行に名前が付く。
- J. 決まっていない行は「？」になる。「あとで」で次の問いに移る。
- 終わったら印を外す。

最後に画面の「終了」で閉じる。

---

## 報告テンプレート

`docs\real_machine\VERIFY_<yyyymmdd>_<PC名>.md`:

```markdown
# 実機検証 <yyyy-mm-dd> <PC名>（2026-11-18 版）
- CPU / RAM / OS:
- コミット: （git log --oneline -1）
- sherpa-onnx: （SHERPA_ONNX_ROOT）

## V0 パッケージ
（CURSOR_PACKAGE.md の報告テンプレートの手順 1〜4 の表）
- homophone_evidence(): （OK / NG と出力）
- PYTHON_API.md・api.py 同梱:

## V1 Python API
| 項目 | 結果 |
|---|---|
| CLI の SRT | |
| load_sec / file_sec | |
| same_times | |
| stream_events | |
| stream_text に「研修のため」 | |

## V2 日本語フォルダ
- fsutil 8dot3name: / dir /x の短い名前:
- 結果: （「研修のため」が出たか、エラー全文）

## V3 壊れた入力
- nan_inf: / x32768: / input_repaired:

## V4 表示の待ち（秒、meet00、等速）
| 条件 | 間隔 中央値 | p95 | 最大 | 確定 中央値 | p95 | 最初の文字 中央値 | p95 |
|---|---|---|---|---|---|---|---|
| 途中表示あり・共有あり | | | | | | | |
| 途中表示あり・共有なし | | | | | | | |
| 途中表示なし | | | | | | | |
| （前回）途中表示あり・共有あり | 0.763 | 1.843 | 2.214 | 1.146 | 3.557 | – | – |

## V5 共有トランク（10 会議）
| 会議 | diar RTF | noshare RTF | diar DER | noshare DER |
|---|---|---|---|---|
| meet00 … meet09 | | | | |
| 平均 | | | | |
DER が下がった会議の数: / 判断:

## V6 ベンチ
| 項目 | 結果 | 備考 |
|---|---|---|
| A 冒頭 | | |
| B 最初の文字まで（秒、3 回） | | 読み直しを含む 1 回目: |
| C 増え方・終了時 | | |
| D 引っかかり | | |
| E 提案 | | |
| F 途中表示 | | |
| G 置き換え・遅れ | | |
| H 実マイク | | 体感: |
| I 「この声は誰？」 | | |
| J 「？」と「あとで」 | | |

気づいたこと:
```
