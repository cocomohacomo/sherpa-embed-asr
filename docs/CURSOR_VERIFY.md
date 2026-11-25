# 実機検証の指示（Cursor エージェント用、Windows 実機）— 2026-11-25 版

この文書を Cursor のエージェントに渡し、上から順に実行させる。対象は main の最新（11-25 のマージ以降）。
開発機（Linux）では確かめられない、**Windows でしか動かない部分**だけを目標機（i5-10310U 相当、`D:\DX\sherpa-embed-asr`）で確かめる。
Linux で済んだこと（形式ごとの一致 102 ファイル、テスト一式、golden）は繰り返さない。

| 確かめること | 変更 | 決めること |
|---|---|---|
| W1 音声ファイル（Media Foundation） | 音声ファイルは C++ ライブラリが読む（`asr_audio_decode_file`）。M4A / AAC / WMA は Windows の Media Foundation（[LIBRARY.md](LIBRARY.md)「音声ファイル」） | soundfile / PyAV を外してスマートフォンの録音（M4A）が読めるか |
| W2 暗号化した保存（DPAPI / CNG） | 設定パック・保存セッション・ベンチの保存した文字起こしの封印、パスフレーズ（PBKDF2、[STORAGE.md](STORAGE.md)） | Windows の鍵で開け閉めできるか、パスフレーズで持ち運べるか |
| W3 日本語のパス | 較正・バンドル・監査ログ・音声ファイル・利用者フォルダをワイド文字で開く | 日本語のユーザー名・フォルダで動くか |
| W4 C# | `AsrException`（`Code`）、`AudioFile.Decode`、`SealFile` / `UnsealFile`、NuGet パッケージ | C# のホストから使えるか |
| W5 ベンチ（保存した文字起こし） | 保存した文字起こしと音声を封印、▶ は一時フォルダの平文から | 再起動後に開けて ▶ が鳴るか |

---

## Cursor に貼るプロンプト

```text
あなたは Windows 実機（D:\DX\sherpa-embed-asr）で sherpa-embed-asr の Windows 専用部分（Media Foundation・DPAPI・ワイド文字のパス・C#）を検証して報告するエージェントです。
docs\CURSOR_VERIFY.md の「手順」を上から順に実行してください。

約束事:
- コードやスクリプトは直さない。失敗したら、エラー全文・実行したコマンド・環境を報告に書き、続けられる手順は続ける。
- 各手順の出力は benchmark_out\verify\logs\<手順番号>.log に保存する（2>&1 | Tee-Object）。
- シェルは PowerShell。長い処理は完了まで待ち、手順を並行させない。
- 足りないツール（ffmpeg など）は勝手にインストールしない。無ければその項目を「未実施（理由）」と書く。
- 画面の確認（W5 の ▶ の音）はユーザーに依頼し、返事を報告に書く。
- 最後に docs\real_machine\VERIFY_<yyyymmdd>_<PC名>.md を報告テンプレートどおりに作り、
  新しいブランチ verify-report-<yyyymmdd>-<PC名> にコミットして push する。main へのマージはしない。
```

---

## 手順

### W0. 準備（ビルドとテスト一式）

```powershell
cd D:\DX\sherpa-embed-asr
git checkout main; git pull
git log --oneline -1
mkdir -Force benchmark_out\verify\logs | Out-Null
cmake --build build --config Release --parallel 2>&1 | Select-Object -Last 3 | Tee-Object benchmark_out\verify\logs\W0.log
.\build\Release\sherpa_embed_asr_unit_tests.exe 2>&1 | Tee-Object -Append benchmark_out\verify\logs\W0.log   # unit_tests: all passed
$env:PYTHONPATH = "D:\DX\sherpa-embed-asr\python"
python -m pytest -q -p no:cacheprovider python\tests\test_abi_surface.py python\tests\test_storage.py python\tests\test_settings_pack.py 2>&1 | Select-Object -Last 5 | Tee-Object -Append benchmark_out\verify\logs\W0.log
Get-Command ffmpeg -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source   # あれば W1 で使う
```

期待: unit_tests が all passed、pytest がすべて passed（`test_storage.py` は Windows の DPAPI で封印・取込を通す）。
build のフォルダ名が違う（`build-win` など）ときは、それを使って報告に書く。

### W1. 音声ファイル（Media Foundation）

**ffmpeg があるとき**（テスト用のファイルを作るためだけに使う。配布物には入らない）:

```powershell
python -m pytest -q -p no:cacheprovider benchmark\tests\test_audio_formats.py 2>&1 | Select-Object -Last 5 | Tee-Object benchmark_out\verify\logs\W1.log
```

期待: すべて passed。Windows では `test_m4a_decodes_to_mono_16k` と `test_m4a_transcribes_like_wav` が **Media Foundation** を通る
（ffmpeg ではなくライブラリが読む）。次で確かめる:

```powershell
$T = "C:\tmp\sea_audio"; mkdir -Force $T | Out-Null
$W = "D:\DX\sherpa-embed-asr\models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\test_wavs\1.wav"
ffmpeg -nostdin -v error -y -i $W -c:a aac -b:a 96k $T\a.m4a
ffmpeg -nostdin -v error -y -i $W -c:a aac -f adts $T\a.aac
ffmpeg -nostdin -v error -y -i $W -c:a wmav2 $T\a.wma
ffmpeg -nostdin -v error -y -i $W -c:a libmp3lame $T\a.mp3
ffmpeg -nostdin -v error -y -i $W -c:a libopus $T\a.opus
python -c @"
import sys; sys.path.insert(0, r'D:\DX\sherpa-embed-asr\python')
import numpy as np
from sherpa_embed_asr.audio_io import decode_audio, AudioDecodeError
ref, sr0, _ = decode_audio(r'$W')
for n in ('a.m4a', 'a.aac', 'a.wma', 'a.mp3', 'a.opus'):
    try:
        d, sr, fmt = decode_audio(r'$T\\' + n)
        m = d.mean(axis=1)
        print(n, fmt, sr, d.shape, 'sec=%.2f' % (len(d) / sr), 'ref_sec=%.2f' % (len(ref) / sr0))
    except AudioDecodeError as e:
        print(n, 'ERROR', e.code_name, e)
"@ 2>&1 | Tee-Object -Append benchmark_out\verify\logs\W1.log
```

期待: `a.m4a` と `a.aac` が `AAC`、`a.wma` が `WMA`、`a.mp3` が `MP3`。長さ（sec）が元の WAV（ref_sec）とほぼ同じ（±0.1 秒）。
`a.opus` は `ASR_ERR_UNSUPPORTED`（Ogg Opus は非対応。仕様どおり）。

**ffmpeg が無いとき**: ユーザーに、スマートフォンかボイスレコーダー（Windows の「サウンド レコーダー」は M4A で保存する）で
10 秒ほど話した M4A を `C:\tmp\sea_audio\voice.m4a` に置いてもらい、次を実行する:

```powershell
& "dist\sherpa-embed-asr\bin\asr_events_jsonl.exe" C:\tmp\sea_audio\voice.m4a --options "emit_partials=0" 2>&1 | Select-String '"type":"final"' | Tee-Object -Append benchmark_out\verify\logs\W1.log
python -c "import sys; sys.path.insert(0, r'D:\DX\sherpa-embed-asr\python'); from sherpa_embed_asr.audio_io import decode_audio; d, sr, f = decode_audio(r'C:\tmp\sea_audio\voice.m4a'); print(f, sr, d.shape)" 2>&1 | Tee-Object -Append benchmark_out\verify\logs\W1.log
```

（`asr_events_jsonl.exe` が M4A を直接読めない場合は、python の行だけで判定する。どちらも報告に書く。）
期待: `AAC <rate> (<frames>, <channels>)` が出て、final に話した内容。

### W2. 暗号化した保存（DPAPI / CNG）

```powershell
python -c @"
import sys, tempfile; sys.path.insert(0, r'D:\DX\sherpa-embed-asr\python')
from pathlib import Path
from sherpa_embed_asr.storage import write_sealed, read_maybe_sealed, seal_available
from sherpa_embed_asr.errors import SealedFileError
print('seal_available', seal_available())
d = Path(tempfile.mkdtemp())
write_sealed(d / 'dev.bin', b'secret-dev', d)                 # この PC・この利用者（DPAPI）
write_sealed(d / 'pw.bin', b'secret-pw', d, passphrase='合言葉')
for n in ('dev.bin', 'pw.bin'):
    b = (d / n).read_bytes(); print(n, b[:8], 'key source', b[8], 'plain inside' if b'secret' in b else 'sealed')
print(read_maybe_sealed(d / 'dev.bin', d), read_maybe_sealed(d / 'pw.bin', d, passphrase='合言葉'))
for pw in (None, '違う'):
    try: read_maybe_sealed(d / 'pw.bin', d, passphrase=pw)
    except SealedFileError as e: print('pw', pw, e.code_name)
print('no key file:', not (d / 'keys').exists())               # Windows は鍵ファイルを作らない（DPAPI）
"@ 2>&1 | Tee-Object benchmark_out\verify\logs\W2.log
```

期待: `seal_available True`、`dev.bin` の key source が `1`（DPAPI）、`pw.bin` が `3`（パスフレーズ）、どちらも `sealed`。
読み戻しが元の bytes。パスフレーズ無しが `ASR_ERR_PASSPHRASE_REQUIRED`、違うと `ASR_ERR_ACCESS_DENIED`。`no key file: True`。

**別の Windows 利用者で開けないこと**（任意。別のアカウントがあるときだけ）: `dev.bin` を共有フォルダに写し、
別の利用者で `read_maybe_sealed` → `ASR_ERR_ACCESS_DENIED` になること。`pw.bin` はパスフレーズで開けること。

### W3. 日本語のパス

```powershell
$J = "C:\tmp\日本語の フォルダ"; mkdir -Force $J | Out-Null
Copy-Item D:\DX\sherpa-embed-asr\testdata\fixtures\mic_clip_5s.wav "$J\録音.wav"
Copy-Item D:\DX\sherpa-embed-asr\configs\calibration\sherpa-campp-zh-host-default.json "$J\較正.json"
python -c @"
import sys, json; sys.path.insert(0, r'D:\DX\sherpa-embed-asr\python')
from pathlib import Path
from sherpa_embed_asr.audio_io import decode_audio
from sherpa_embed_asr.native_engine import NativeStreamingAsr
from sherpa_embed_asr.pipeline import AsrHarnessConfig
J = Path(r'$J')
d, sr, f = decode_audio(J / '録音.wav'); print('decode', f, sr, d.shape)
cfg = AsrHarnessConfig.from_json(r'D:\DX\sherpa-embed-asr\configs\asr_diarization.json').resolve(Path(r'D:\DX\sherpa-embed-asr'))
cfg.emit_partials = False
events = []
a = NativeStreamingAsr(cfg, on_event=events.append, root=Path(r'D:\DX\sherpa-embed-asr'),
    native_options=f'user_dir={J / "利用者"};audit_log={J / "監査.jsonl"};diarization_backend=native;voiceprint_store=声紋.oed;voiceprint_calibration={J / "較正.json"}')
a.init(); print('warnings', [f"{e['text']}: {e['warning']}" for e in events if e.get('warning')])
a.push_pcm(d[:, 0]); a.flush()
a.export_session('会議.seases'); a.close()
print('session', (J / '利用者' / '会議.seases').read_bytes()[:8], 'audit', (J / '監査.jsonl').stat().st_size > 0)
"@ 2>&1 | Tee-Object benchmark_out\verify\logs\W3.log
```

期待: `decode WAV 16000 (...)`、init の warnings に `calibration` / `audit_log` の失敗が**無い**、
`session b'SEASEC01' audit True`（保存セッションが利用者フォルダの下に封印され、監査ログが日本語のパスに書かれた）。

### W4. C#

```powershell
$C = "C:\tmp\sea_cs"; if (Test-Path $C) { Remove-Item -Recurse -Force $C }
dotnet new console -o $C -n SeaCheck 2>&1 | Select-Object -Last 1
dotnet add $C reference D:\DX\sherpa-embed-asr\csharp\SherpaEmbedAsr\SherpaEmbedAsr.csproj 2>&1 | Select-Object -Last 1
@'
using SherpaEmbedAsr;
var wav = @"D:\DX\sherpa-embed-asr\testdata\fixtures\mic_clip_5s.wav";
var a = AudioFile.Decode(wav);
Console.WriteLine($"decode {a.Format} {a.SampleRate} {a.Channels} {a.Frames}");
try { AudioFile.Decode(@"C:\tmp\none.wav"); } catch (AsrException e) { Console.WriteLine($"missing {e.Code}"); }
var p = @"C:\tmp\sea_cs\s.bin";
AsrEngine.SealFile(p, new byte[] { 1, 2, 3 }, null, "pw");
Console.WriteLine($"unseal {string.Join(",", AsrEngine.UnsealFile(p, null, "pw"))}");
try { AsrEngine.UnsealFile(p, null, "x"); } catch (AsrException e) { Console.WriteLine($"wrong {e.Code}"); }
Console.WriteLine($"user dir {AsrEngine.UserDir()}");
'@ | Set-Content -Encoding UTF8 $C\Program.cs
Copy-Item D:\DX\sherpa-embed-asr\dist\sherpa-embed-asr\bin\*.dll $C\ -ErrorAction SilentlyContinue
dotnet run --project $C 2>&1 | Tee-Object benchmark_out\verify\logs\W4.log
dotnet pack D:\DX\sherpa-embed-asr\csharp\SherpaEmbedAsr -c Release -o C:\tmp\sea_nupkg 2>&1 | Select-Object -Last 2 | Tee-Object -Append benchmark_out\verify\logs\W4.log
```

期待: `decode WAV 16000 1 <frames>`、`missing NotFound`、`unseal 1,2,3`、`wrong AccessDenied`、利用者フォルダのパス、
`SherpaEmbedAsr.0.20.0.nupkg` ができる。DLL が見つからないときは `bin\` の場所を報告に書く。

### W5. ベンチ（保存した文字起こし）

1. ベンチを起動（`.\asr-bench-web.cmd`、パッケージを使うなら展開先）し、ファイルタブで W1 の M4A（無ければ WAV）を文字起こしする
2. `%LOCALAPPDATA%\sherpa-embed-asr\sessions\<id>\` の `session.json` と `audio.wav` の先頭 8 バイトを見る:
   `Get-ChildItem $env:LOCALAPPDATA\sherpa-embed-asr\sessions -Recurse -File | % { "$($_.Name) $([Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($_.FullName)[0..7]))" }`
   → どちらも `SEASEC01`
3. ベンチを閉じて起動し直し、保存した文字起こしを開いて ▶ を押す（音はユーザーに確認を依頼）
4. 以前のバージョンで保存した文字起こしがあれば、それも開けるか（開けたら、次に保存したときに `SEASEC01` になる）

期待: 2 が `SEASEC01` x2、3 で文字が出て ▶ が鳴る、4 が開ける。

---

## 報告テンプレート

`docs\real_machine\VERIFY_<yyyymmdd>_<PC名>.md`:

```markdown
# Windows 専用部分の検証 <yyyy-mm-dd> <PC名>
- CPU / RAM / OS:
- コミット: （git log --oneline -1）
- ffmpeg: あり / なし

| 項目 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| W0 ビルドとテスト | | unit_tests、pytest の passed / failed |
| W1 音声ファイル | | m4a / aac / wma / mp3 の形式・長さ、opus の結果、test_audio_formats の結果（ffmpeg なしなら voice.m4a の結果） |
| W2 暗号化 | | key source（1 / 3）、読み戻し、PASSPHRASE_REQUIRED / ACCESS_DENIED、鍵ファイルが無いこと、（任意）別の利用者 |
| W3 日本語のパス | | decode、init の警告、SEASEC01、監査ログ |
| W4 C# | | decode・missing・unseal・wrong・UserDir、nupkg |
| W5 ベンチ | | SEASEC01 x2、再起動後に開けたか、▶ の音（ユーザーの返事）、以前の保存 |

気づいたこと:
```
