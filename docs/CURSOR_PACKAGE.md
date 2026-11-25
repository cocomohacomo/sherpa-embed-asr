# 配布パッケージ作成の指示（Cursor エージェント用、Windows 実機）

この文書を Cursor のエージェントに渡し、上から順に実行させる。対象は `main` の **0.20.0**（2026-11-24 にマージ、2026-11-25 に下の「11-25 の追加」をマージ）。

0.18.0 からの変更（詳細は [DISTRIBUTION.md](DISTRIBUTION.md)「0.20.0 の変更」。0.19.0 の「LLM を既定で同梱」は取りやめた）:

- **エンジン内の LLM はコードごと削除**。外部 LLM との受け渡しは `llm_context` だけ（[LLM_INTERFACE.md](LLM_INTERFACE.md)）。
  llama.cpp / ggml / GGUF はビルドにも配布物にも入らない。`build_llama_sdk.ps1`・`fetch_text_assets.py --only llm`・`-WithLlm` は無い
  （`-WithLlm` / `-WithLfm` を付けると止まる。`-NoLlm` は付けても何もしない）
- **配布パッケージは 3 種類**（`pack_distro.ps1 -Flavor`）:
  - `lib`（最小ライブラリ版）: `bin\`（DLL・exe）、`include\`、`csharp\`、モデル、`configs\`、ライセンス。Python は入らない
  - `python`（Python 版）: `lib` ＋ `python\`（`sherpa_embed_asr` のソースと wheel）、`scripts\smoke_engine.py`
  - `bench`（ベンチアプリ同梱版、既定）: 埋め込み CPython（`python\`）＋ `benchmark\` ＋ `.cmd` ランチャー（従来のパッケージ）
- **確定の認識はビームサーチが既定**（`asr_beam_search`）。会議中に足した語が、認識器を作り直す待ちなしに次の確定から効く
- **設定パック SEASET01**（辞書・ライブ用語・同音異義の選択・話者名・声紋・オプションを 1 ファイルに。[SETTINGS_PACK.md](SETTINGS_PACK.md)）
- **greedy の欠落対策**（[COVERAGE.md](COVERAGE.md) §12）: `asr_blank_penalty`（既定 0.3）を greedy の認識器（`asr_beam_search=0`）にだけ掛けて
  文字を出しやすくし、増えたフィラー・感動詞・笑い声は正文化が**節（、 で区切る）単位**で落とす（従来は文頭だけ）。
  正文（NORMALIZED）の CER は開発機で greedy 13.88 → 12.95%、ビーム 14.11 → 13.21%。生の確定（`raw_text`）は変わらない
- ビルド方法は種類ごとに [BUILD.md](BUILD.md)「種類ごとのビルド方法」
- **LLM と OpenVINO はコードからも削除**（provider は `cpu` だけ。`configs\openvino-*.config` も無い）。C# の `Polished` /
  `PolishAvailable` / `RequestPolish` は `[Obsolete]`（ビルドで警告が出るのは利用側がそれを使っている場合だけ）
- **LLM-Context の取りこぼしを修正**: すべての確定・正文化・補正に同じ `id` の `llm_context` / `llm_update` が出る。
  `asr_events_jsonl` の出力では、その行の `type` が `"llm_context"` になった（以前は `"unknown"`）
- テキスト処理の 2 段化: 確定の正文（NORMALIZED）を先に出し、文脈補正はそのあと。補正が採られた確定だけ、
  CORRECTION のあとに同じ確定の NORMALIZED がもう一度来る（[TEXT_WORKER.md](TEXT_WORKER.md) §1.4）
- `licenses\Apache-2.0.txt` は常に入る（同梱の Zipformer・sherpa-onnx・CAM++ が Apache-2.0）

**11-25 の追加**（詳細は [LIBRARY.md](LIBRARY.md)・[STORAGE.md](STORAGE.md)）:

- **ライセンス**: 直下に `LICENSE`（MIT）。`licenses\` は全種類共通で `THIRD_PARTY_NOTICES.md`・`onnxruntime.LICENSE.txt`・
  `sherpa-onnx.LICENSE.txt`・`oed.LICENSE.txt` が入る。GPL / LGPL の部品は無い（pykakasi・soundfile・PyAV を削除）
- **音声ファイルは C++ ライブラリが読む**（`asr_audio_decode_file`）: WAV / FLAC / MP3 / Ogg Vorbis / AIFF / CAF は同梱のデコーダ、
  **M4A / AAC / WMA は Windows の Media Foundation**。ベンチの Python から soundfile と av（PyAV）が無くなる
- **公開面は C ABI だけ**: `include\sherpa_embed_asr\` には `asr_c_api.h` 1 つだけが入る。エラーコード（`asr_engine_last_error_code`）、
  大きさ付きの構造体の呼び出し（`ASR_CONFIG_INIT` / `ASR_ENGINE_CREATE`）、C# の `AsrException` / `AudioFile` / `SealFile`
- **保存の暗号化**: 声紋入りの設定パックは既定で暗号化（`SEASEC01`、この PC・この利用者の DPAPI）。保存セッション
  （`export_session` / `import_session`）、ベンチの保存した文字起こしと音声も暗号化。パスフレーズを付けると別の PC でも開ける
- pip のパッケージ名は `sherpa_embed_asr`（wheel は `sherpa_embed_asr-0.20.0-*.whl`）。ライブラリは `OED_PROFILES` / `OED_CALIBRATION` を読まない

前回の確認（ブランチ `package-report-20261121-PC21T0075-0.19.0`、0.19.0）への対応:

- llama.cpp の SDK 組み立て・GGUF 変換の不具合（UTF-8 の再試行など）→ LLM ごと削除したので該当しない
- 手順 4 の `continuous_time`: 期待値は「1 本目と 2 本目の final の数が同じで、差がすべて 20.0」（数は問わない）
- 手順 2 の初回にシェルが途切れたら、同じ手順 2 をもう一度実行し、回数を報告に書く

前回の実機確認（ブランチ `package-report-20261118-PC21T0075`、0.16.0）の指摘への対応:

- `pack_distro.ps1` が cmake の警告（標準エラー）で止まり、子の PowerShell で回避していた → 外部コマンドは終了コードだけで判定するようにした。
  手順 2 は **そのまま** `2>&1 | Tee-Object` で実行する（子の PowerShell は不要。必要だったら報告に書く）
- ホストの Python に SSL が無く pip がダウンロードできなかった → 失敗したら `.cache\python-embed\wheelhouse` の wheel で続ける（`-Offline` で明示も可）。
  前回のように `PIP_NO_INDEX` などの環境変数を自分で設定しない
- 手順 4 の「先頭の欠落」で `asr_head_gap_sec=0` でも欠落が再現しなかった → 再現は PC により出ないことがある。default 側に「研修のため」があれば合格

---

## Cursor に貼るプロンプト

```text
あなたは Windows 実機（D:\DX\sherpa-embed-asr）で sherpa-embed-asr 0.20.0 の配布パッケージ 3 種類（bench / python / lib）を作り、検証して報告するエージェントです。
docs\CURSOR_PACKAGE.md の「手順」を上から順に実行してください。

約束事:
- コードやスクリプトは直さない。失敗したら、エラー全文・実行したコマンド・環境を報告に書き、続けられる手順は続ける。
  手順が続けられないビルドエラーだけは原因を調べて報告する（修正案は書いてよいが適用しない）。
- 各手順の出力は benchmark_out\package\logs\<手順番号>.log に保存する（2>&1 | Tee-Object）。
- シェルは PowerShell。長い処理は完了まで待ち、手順を並行させない。
- 足りないツールは勝手にインストールしない（報告に書く）。
- 最後に docs\real_machine\PACKAGE_<yyyymmdd>_<PC名>.md を報告テンプレートどおりに作り、
  新しいブランチ package-report-<yyyymmdd>-<PC名> にコミットして push する。main へのマージはしない（ユーザーの指示があるときだけ）。
- zip 本体はコミットしない（大きい）。パスと大きさと sha256 だけ報告に書く。
```

---

## 手順

### 0. 準備

```powershell
cd D:\DX\sherpa-embed-asr
git fetch origin
git checkout main
git pull --ff-only origin main
git log --oneline -3                                   # 記録用（報告に先頭の行を書く）
git status -sb | Select-Object -First 1                 # "## main...origin/main"（遅れ・進みが無い）
Select-String -Path CMakeLists.txt -Pattern "project\(sherpa_embed_asr VERSION"   # 0.20.0
New-Item -ItemType Directory -Force benchmark_out\package\logs | Out-Null
$PY = "C:\py311\python.exe"   # 無ければ python
```

作業ツリーに変更があるとき（`git status --short`）は、報告に書き、`git stash` はせずそのまま続ける（パッケージは作業ツリーから作られる）。
前回の LLM 用の残り（`models\llm`、`models\lfm`、`.cache\llama_sdk`）は使わない。消さなくてよい（パッケージには入らない）。

前提の確認（足りなければ報告に書く）:

| 項目 | 確認 | 期待 |
|---|---|---|
| Visual Studio 2022（C++） | `& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property displayName` | 表示される |
| CMake | `cmake --version` | 3.20 以上 |
| Python 3.11 | `& $PY --version` | 3.11.x（python 版の wheel 作成と動作確認にも使う） |
| sherpa-onnx C API | `$env:SHERPA_ONNX_ROOT`、または `build\CMakeCache.txt` の `SHERPA_ONNX_ROOT` | `include\sherpa-onnx\c-api\c-api.h` がある |
| ディスクの空き | `Get-PSDrive D` | 6 GB 以上 |

### 1. モデルと資産

```powershell
.\scripts\windows\fetch_models.ps1 2>&1 | Tee-Object benchmark_out\package\logs\1.log
& $PY scripts\fetch_text_assets.py 2>&1 | Tee-Object -Append benchmark_out\package\logs\1.log
```

確認: 次のファイルがある。

- `models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\decoder-epoch-99-avg-1.onnx`（約 12 MB、FP32）
- `models\campplus_split\campplus_trunk.onnx` と `campplus_head.onnx`
- `models\seibunka\kana_kanji.tsv`（約 10.5 MB。元の表。パッケージにはビルド中に刈り込んだ版が入る）

`fetch_text_assets.py` は正文化の表だけを取る（LLM は取らない）。`campplus_split` が無いときは報告に書く（パッケージには分割前の CAM++ が代わりに入る）。
`kana_kanji.tsv` が無いと、パッケージは正文化・同音異義の選択肢が動かない（警告 `kana-kanji table missing`）ので、必ず取得する。

### 2. パッケージ作成（3 種類）

```powershell
$env:ASR_PYTHON = $PY   # python 版の wheel 作成と動作確認に使う Python
.\scripts\windows\pack_distro.ps1 -NoFetch 2>&1 | Tee-Object benchmark_out\package\logs\2.log                    # bench（既定）
.\scripts\windows\pack_distro.ps1 -NoFetch -Flavor python 2>&1 | Tee-Object -Append benchmark_out\package\logs\2.log
.\scripts\windows\pack_distro.ps1 -NoFetch -Flavor lib 2>&1 | Tee-Object -Append benchmark_out\package\logs\2.log
```

成功の条件（3 回それぞれのログの途中と最後）:

- `kana_kanji_check: ... 0 differ ... identical`（刈り込んだ表がエンジンで元の表と同じに読める）
- `optimized: ...encoder-epoch-99-avg-1.int8.onnx.opt`（`warning: encoder not optimized` が出たら報告に書く）
- `engine smoke (bench): {... "textcore": {"ok": true, ...} ... "seibunka": true ... "ok": true}`（`load_sec` の値も報告に書く）
  （`textcore.text` が「もう何度も夫婦喧嘩して、どうするんだ。」、`textcore.marked` が「あおぐね、[内輪/うちわ/団扇/other]で。」）
- `engine smoke (python): {...}` が同じく `"ok": true`（手元の Python で、パッケージの `python\sherpa_embed_asr` を読む）
- `engine smoke (lib): ...` に `"type":"final"` の行（`asr_events_jsonl.exe` が同梱の WAV から確定を出す）
- `bundle: OK`、版が `0.20.0`
- `dist\sherpa-embed-asr-0.20.0-windows-x64.zip`、`dist\sherpa-embed-asr-python-0.20.0-windows-x64.zip`、
  `dist\sherpa-embed-asr-lib-0.20.0-windows-x64.zip` と、それぞれの `.sha256` ができる

報告に書くこと:

- 3 つの zip の大きさ（`Get-Item dist\sherpa-embed-asr*-0.20.0-windows-x64.zip | Select Name, Length`）と sha256
- 展開前フォルダ（`dist\sherpa-embed-asr`、`dist\sherpa-embed-asr-python`、`dist\sherpa-embed-asr-lib`）の大きさ
- 前回（0.18.0: zip 244,390,028 bytes、展開前 393,857,989 bytes）と比べる。bench は前回とほぼ同じ、lib は埋め込み Python とベンチの分だけ小さい
- pip の取得に失敗して手元の wheel で続けた場合は、ログの `pip could not download` の警告を報告に書く

### 3. 中身の確認

```powershell
$E = "models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\encoder-epoch-99-avg-1.int8.onnx"
foreach ($D in @("dist\sherpa-embed-asr", "dist\sherpa-embed-asr-python", "dist\sherpa-embed-asr-lib")) {
  "== $D"
  Get-ChildItem $D\bin -Name                # sherpa_embed_asr.dll, sherpa-onnx-c-api.dll, onnxruntime.dll, VC++ ランタイム, exe
  (Get-FileHash $D\$E).Hash -ne (Get-FileHash $E).Hash   # True（事前最適化版のエンコーダ。docs\DOWNSIZING.md §5）
  Test-Path $D\bin\llama.dll, $D\models\llm, $D\models\lfm   # False x3（LLM は入らない）
  Get-ChildItem $D\bin -Name -Filter "ggml*.dll"               # 何も出ない
  Test-Path $D\licenses\Apache-2.0.txt                         # True
  Test-Path $D\LICENSE, $D\licenses\THIRD_PARTY_NOTICES.md, $D\licenses\onnxruntime.LICENSE.txt, $D\licenses\sherpa-onnx.LICENSE.txt, $D\licenses\oed.LICENSE.txt   # True x5
  Get-ChildItem $D\include\sherpa_embed_asr -Name               # asr_c_api.h だけ
  (Get-Content $D\sherpa_embed_asr_manifest.json -Raw | ConvertFrom-Json).license   # MIT
  Test-Path $D\configs\openvino-cpu.config, $D\configs\asr_openvino_static.json   # False x2（OpenVINO は削除）
  Test-Path $D\licenses\llama_cpp_ggml.LICENSE.txt, $D\licenses\llm-jp-3-150m.NOTICE.txt   # False x2
  (Get-Item $D\models\seibunka\kana_kanji.tsv).Length          # 約 7.1〜7.3 MB
  Test-Path $D\python, $D\benchmark, $D\scripts\smoke_engine.py   # bench: True True True / python: True False True / lib: False False False
  (Get-Content $D\sherpa_embed_asr_manifest.json -Raw | ConvertFrom-Json).flavor   # bench / python / lib
}
Get-ChildItem dist\sherpa-embed-asr-python\python -Name            # sherpa_embed_asr と sherpa_embed_asr-0.20.0-*.whl
Test-Path dist\sherpa-embed-asr\csharp\SherpaEmbedAsr\AsrTextCore.cs
& dist\sherpa-embed-asr\python\python.exe -c "import sherpa_onnx" 2>&1   # ModuleNotFoundError になること（wheel を同梱しない）
& dist\sherpa-embed-asr\python\python.exe -c "import soundfile" 2>&1      # ModuleNotFoundError（LGPL の libsndfile は入れない）
& dist\sherpa-embed-asr\python\python.exe -c "import av" 2>&1             # ModuleNotFoundError（PyAV / FFmpeg は入れない）
Select-String -Path dist\sherpa-embed-asr\licenses\*.md, dist\sherpa-embed-asr\licenses\*.txt -Pattern "pykakasi|soundfile|PyAV" -List | Select-Object -ExpandProperty Path   # 何も出ない
```

期待:

- `models\` に分割前の `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` が無く、`campplus_split\` がある
- ASR のデコーダは FP32 の `decoder-epoch-99-avg-1.onnx`（INT8 の `decoder-epoch-99-avg-1.int8.onnx` は無い）。エンコーダ・ジョイナーは INT8
- `HOMOPHONE.md`・`POSTPROCESS.md`・`MULTILINGUAL.md`・`SETTINGS_PACK.md` が `docs\` にある（SETTINGS_PACK.md が無ければ報告に書く）
- 英語など他の言語の Zipformer は入っていない（`models\` に `sherpa-onnx-zipformer-en-*` が無い）

### 4. 別フォルダに展開して動作確認

リポジトリと無関係の場所で、PATH や環境変数なしに動くことを確かめる。

```powershell
$X = "C:\tmp\sea_pkg_020"
if (Test-Path $X) { Remove-Item -Recurse -Force $X }
Expand-Archive dist\sherpa-embed-asr-0.20.0-windows-x64.zip -DestinationPath $X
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

LLM-Context の取りこぼしが無いこと（確定・正文化・補正の数と、`llm_context` / `llm_update` の数が一致する）:

```powershell
& $P\python\python.exe -c @"
import json, subprocess
out = subprocess.run([r'$P\bin\asr_events_jsonl.exe', r'D:\DX\sherpa-embed-asr\testdata\fixtures\multi_spk_synth_16k.wav',
                      '--options', 'emit_partials=0;llm_context=1;correction_suggest=1'],
                     capture_output=True, text=True, encoding='utf-8').stdout
ev = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
rec = [json.loads(e['text']) for e in ev if e['type'] == 'llm_context']
n = lambda t: sum(e['type'] == t for e in ev)
k = lambda t: sum(r.get('kind') == t for r in rec)
print('final', n('final'), 'llm_context', sum(r['type'] == 'llm_context' for r in rec),
      'normalized', n('normalized'), 'upd', k('normalized'), 'correction', n('correction'), 'upd', k('correction'))
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: `final` と `llm_context`、`normalized` とその `upd`、`correction` とその `upd` がそれぞれ同じ数。

ASR の文字と後処理の 2 段（`final_postprocess=0`、0.17.0）— 会議用フィクスチャで、FINAL に句読点が無く、NORMALIZED に句読点付きの正文が来る:

```powershell
& $P\bin\asr_events_jsonl.exe D:\DX\sherpa-embed-asr\testdata\fixtures\ja_meeting_synth_16k.wav --options "emit_partials=0;final_postprocess=0" 2>&1 |
    Select-String '"type":"(final|normalized)"' | Select-Object -First 4 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: 各 final のあとにその normalized が出て、final の `text` に「、」「。」が無く、normalized の `text` にある
（文脈補正が採られた確定は、少しあとに同じ確定の normalized がもう一度来ることがある。2 段化）。
`final_postprocess` を付けない（既定）と、final の `text` に句読点がある。normalized の行が出ないときは、出力の先頭数行を報告に書く。

テキストコア（認識器なし）と同音異義の選択（埋め込み Python から）:

```powershell
$env:SHERPA_EMBED_ASR_ROOT = $P
& $P\python\python.exe -c @"
import sys; sys.path.insert(0, r'$P\python')
from sherpa_embed_asr.textcore import TextCore
with TextCore(r'$P') as c:
    a = c.normalize('もう何度も夫婦げんかして、どうするんだ。')
    print(a['text'])                                   # 夫婦喧嘩（複合語で決まる。質問は出ない）
    b = c.normalize('あおぐね、うちわで。')
    print(b['marked'])                                 # あおぐね、[内輪/うちわ/団扇/other]で。
    for u in c.choose(b['choices'][0]['id'], '団扇'): print(u['by'], u['text'])   # user あおぐね、団扇で。
    print(c.mask_probs('夫婦', ['原価','喧嘩'], 'して'))   # 喧嘩が 0.99 以上
    print(c.normalize('そうですね、えー、ハハハ、会議は三時から。')['text'])   # そうですね、会議は三時から。（節単位のフィラー除去）
    print(c.normalize('おい、何だ。')['text'])                                 # おい、何だ。（呼びかけは残る）
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

句読点の前後の処理と数字（`punct_tidy`）の確認 — 小数点が 15 にならないこと:

```powershell
& $P\python\python.exe -c @"
import sys; sys.path.insert(0, r'$P\python')
from sherpa_embed_asr.textpost import convert_numerals as n
print(n('厚さ一．五cm'), n('三十分後に十分注意'), n('二日酔いの第一四半期'))   # 厚さ1.5cm 30分後に十分注意 二日酔いの第一四半期
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

イベント時刻の軸（`continuous_time`）の確認 — 同じ音声を 2 回続けて流すと、2 本目の時刻が 1 本目の長さだけ後ろになる。
パッケージ内の WAV（`mic_clip_5s.wav` は無音に近く final が出ない）ではなく、リポジトリの会議用フィクスチャの先頭 20 秒を使う:

```powershell
& $P\python\python.exe -c @"
import sys; sys.path.insert(0, r'$P\python')
from sherpa_embed_asr.native_engine import NativeStreamingAsr
from sherpa_embed_asr.pipeline import AsrHarnessConfig
from sherpa_embed_asr.audio_io import read_wav_mono
from pathlib import Path
R = Path(r'D:\DX\sherpa-embed-asr')
cfg = AsrHarnessConfig.from_json(Path(r'$P') / 'configs/asr_default.json').resolve(Path(r'$P')); cfg.emit_partials = False
ev = []
e = NativeStreamingAsr(cfg, on_event=ev.append, root=Path(r'$P'), continuous_time=True); e.init()
pcm = read_wav_mono(R / 'testdata/fixtures/ja_meeting_synth_16k.wav', 16000)[:16000 * 20]
t = []
for _ in range(2):
    e.push_pcm(pcm); e.flush()
    t.append([round(x['t0'], 2) for x in ev if x['type'] == 'final'][len(sum(t, [])):])
e.close()
print(t, [round(b - a, 2) for a, b in zip(t[0], t[1])])
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: 1 本目と 2 本目の final の数が同じで、差がすべて `20.0`（例: `[[0.0, 6.33], [20.0, 26.33]] [20.0, 20.0]`。
0.18.0 の FP32 デコーダから、20 秒の中の final は複数になった（開発機 3 本、目標機 2 本）。数は問わない。`continuous_time=False` なら差が 0.0 になる）。

複数チャンネル入力の確認（2 チャンネルの WAV を作り、話者がマイクごとに分かれること）:

```powershell
& $P\python\python.exe -c @"
import numpy as np
from sherpa_embed_asr.audio_io import read_audio, write_wav
a, sr = read_audio(r'$P\testdata\fixtures\mic_clip_5s.wav')
n = len(a) * 2 + sr
x = np.zeros((n, 2), np.float32)
x[:len(a), 0] = a; x[len(a)//2:len(a)//2+len(a), 1] += a * 0.9
x[:, 1] += 0.25 * np.roll(x[:, 0], 48); x[:, 0] += 0.25 * np.roll(x[:, 1], 48)
write_wav(r'C:\tmp\mc_test.wav', x, sr, exact=True)
"@
& $P\bin\asr_events_jsonl.exe C:\tmp\mc_test.wav --options "emit_partials=0;input_mode=separate" 2>&1 |
    Select-String '"type":"final"' | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: final の `spk_id` が `ch_0` と `ch_1` に分かれる（同じ音声なので文字は似ていてよい）。

起動時間（エンコーダの事前最適化の効果。目標機で一番知りたい値）— 元のエンコーダに差し替えた別フォルダと、交互に 3 回ずつ測る:

```powershell
$P0 = "C:\tmp\sea_pkg_017_orig"
if (Test-Path $P0) { Remove-Item -Recurse -Force $P0 }
Copy-Item -Recurse $P $P0
Copy-Item -Force $E (Join-Path $P0 $E)                 # 元の（最適化前の）エンコーダ（$E は手順 3）
foreach ($dir in @($P, $P0, $P, $P0, $P, $P0)) {
  $t = Measure-Command { & $dir\bin\asr_events_jsonl.exe $dir\testdata\fixtures\mic_clip_5s.wav --options "emit_partials=0" | Out-Null }
  "{0}  {1:N2} s" -f $dir, $t.TotalSeconds | Tee-Object -Append benchmark_out\package\logs\4.log
}
Remove-Item -Recurse -Force $P0
```

期待: 最適化版（`sea_pkg_017`）の方が短い（開発機ではエンジンの起動 1.43 → 1.11 秒。1 回目はディスクの読み込みで長くてよい）。

先頭の欠落の修正（0.16.0）— リポジトリのテスト用の 12 秒（実機の会議の冒頭）で、2 つ目の確定が「研修のため」で始まること:

```powershell
& $P\python\python.exe -c @"
import sys; sys.path.insert(0, r'$P\python')
from sherpa_embed_asr.native_engine import NativeStreamingAsr
from sherpa_embed_asr.pipeline import AsrHarnessConfig
from sherpa_embed_asr.audio_io import read_wav_mono
from pathlib import Path
R = Path(r'D:\DX\sherpa-embed-asr')
cfg = AsrHarnessConfig.from_json(Path(r'$P') / 'configs/asr_default.json').resolve(Path(r'$P')); cfg.emit_partials = False
for opt in ('asr_head_gap_sec=0', ''):
    ev = []
    e = NativeStreamingAsr(cfg, on_event=ev.append, root=Path(r'$P'), native_options=opt, seibunka=False, correction=False); e.init()
    e.push_pcm(read_wav_mono(R / 'python/tests/data/head_drop_12s.wav', 16000)); e.flush(); e.close()
    print(opt or 'default', [x['text'][:20] for x in ev if x['type'] == 'final'])
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: `default` の行に「研修のため」がある（合格の条件）。`asr_head_gap_sec=0` の行は、開発機では 2 つ目が「それ以外の皆さんは…」（欠落を再現）だが、
PC によっては再現しない（前回の実機）。どちらだったか書く。

同音異義の選択の持ち越し（0.16.0）:

```powershell
& $P\python\python.exe -c @"
import sys; sys.path.insert(0, r'$P\python')
from sherpa_embed_asr.native_engine import NativeStreamingAsr
from sherpa_embed_asr.pipeline import AsrHarnessConfig
from pathlib import Path
cfg = AsrHarnessConfig.from_json(Path(r'$P') / 'configs/asr_default.json').resolve(Path(r'$P'))
e = NativeStreamingAsr(cfg, on_event=lambda ev: None, root=Path(r'$P'), correction=False); e.init()
print(e.add_homophone_evidence('うちわ\t団扇\t3.0\n'), repr(e.homophone_evidence()))
e.reset_diarization(); print(repr(e.homophone_evidence()))
e.close()
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: `1 'うちわ\t団扇\t3.000\n'` と、新しい会議の後も同じ文字列。

（できれば）多言語の経路 — 英語の Zipformer（約 300 MB の tar.bz2、展開して約 70 MB を使う）を `C:\tmp` に置いて試す。取得できない・時間がかかりすぎるときは「未実施」と書く:

```powershell
$EN = "C:\tmp\sherpa-onnx-zipformer-en-2023-06-26"
if (-not (Test-Path $EN)) {
  curl.exe -L -o C:\tmp\en.tar.bz2 https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-en-2023-06-26.tar.bz2
  tar -xjf C:\tmp\en.tar.bz2 -C C:\tmp
}
& $P\bin\asr_events_jsonl.exe $EN\test_wavs\0.wav --options "emit_partials=0;asr_languages=en:$EN" 2>&1 |
    Select-String '"type":"final"' | Tee-Object -Append benchmark_out\package\logs\4.log
& $P\bin\asr_events_jsonl.exe $P\models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\test_wavs\3.wav --options "emit_partials=0;asr_languages=en:$EN" 2>&1 |
    Select-String '"type":"final"' | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: 英語は「After early nightfall the yellow lamps …」（文頭だけ大文字、末尾に句点、行に `"language":"en"`）、日本語は従来どおり（`language` は出ない）。
英語の行に `language` が出ないときは、その旨と出力の 1 行を報告に書く。

**ビームサーチと LLM の退役（0.20.0）** — 起動時の警告とビームの有無:

```powershell
& $P\bin\asr_events_jsonl.exe $P\testdata\fixtures\mic_clip_5s.wav --options "emit_partials=0;correction_lm=llm" 2>&1 |
    Select-String "correction_llm_retired|engine_ready" | Select-Object -First 2 | Tee-Object -Append benchmark_out\package\logs\4.log
& $P\python\python.exe -c @"
import sys, json, time; sys.path.insert(0, r'$P\python')
from sherpa_embed_asr.native_engine import NativeStreamingAsr
from sherpa_embed_asr.pipeline import AsrHarnessConfig
from pathlib import Path
cfg = AsrHarnessConfig.from_json(Path(r'$P') / 'configs/asr_default.json').resolve(Path(r'$P'))
for opt in ('', 'asr_beam_search=0'):
    e = NativeStreamingAsr(cfg, on_event=lambda ev: None, root=Path(r'$P'), native_options=opt); e.init()
    t = time.perf_counter(); n = e.set_hotwords('ナダレ'); hw = e.hotwords()
    print(repr(opt), n, 'pending=', hw.get('pending'), round(time.perf_counter() - t, 2), 's')
    e.close()
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: 1 行目に `correction_llm_retired`（n-gram で動く）。2 つ目は、既定（`''`）で `pending= False`（ビームサーチなので作り直し不要）、
`asr_beam_search=0` で `pending= True`（裏でビームの認識器を作る）。メソッド名が違ってエラーになったら、エラー全文を書く。

**設定パック（0.20.0）** — 辞書と用語を書き出して別のエンジンに読み込む:

```powershell
& $P\python\python.exe -c @"
import sys, json; sys.path.insert(0, r'$P\python')
from sherpa_embed_asr.native_engine import NativeStreamingAsr
from sherpa_embed_asr.pipeline import AsrHarnessConfig
from pathlib import Path
P = Path(r'$P'); cfg = AsrHarnessConfig.from_json(P / 'configs/asr_default.json').resolve(P)
d = Path(r'C:\tmp\sea_terms.json'); d.write_text(json.dumps([{'term': '落石', 'reading': 'らくせき'}], ensure_ascii=False), encoding='utf-8')
pack = Path(r'C:\tmp\ユーザー設定.seaset')
a = NativeStreamingAsr(cfg, on_event=lambda ev: None, root=P, native_options=f'dictionary={d}'); a.init()
a.set_hotwords('ナダレ'); a.export_settings(pack); a.close()
print(pack.stat().st_size, pack.read_bytes()[:8])
b = NativeStreamingAsr(cfg, on_event=lambda ev: None, root=P); b.init(); b.import_settings(pack)
print(b.hotwords().get("terms")); b.close()
"@ 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: `<大きさ> b'SEASET01'` と、用語の一覧に `ナダレ`。日本語のファイル名でも動く。

**python 版・lib 版の展開確認（0.20.0）**:

```powershell
foreach ($n in @("sherpa-embed-asr-python", "sherpa-embed-asr-lib")) {
  $Y = "C:\tmp\sea_$n"; if (Test-Path $Y) { Remove-Item -Recurse -Force $Y }
  Expand-Archive "dist\$n-0.20.0-windows-x64.zip" -DestinationPath $Y
  $Q = Join-Path $Y $n
  & $Q\bin\asr_bundle_check.exe 2>&1 | Select-Object -Last 1
  & $Q\bin\asr_events_jsonl.exe $Q\testdata\fixtures\mic_clip_5s.wav --options "emit_partials=0" 2>&1 | Select-String '"type":"final"'
} 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
$Q = "C:\tmp\sea_sherpa-embed-asr-python\sherpa-embed-asr-python"
& $PY -I $Q\scripts\smoke_engine.py --root $Q --engine native --expect-seibunka 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
& $PY -m venv C:\tmp\sea_whl_venv; C:\tmp\sea_whl_venv\Scripts\python.exe -m pip install -q (Get-ChildItem $Q\python\*.whl).FullName 2>&1 | Select-Object -Last 2
C:\tmp\sea_whl_venv\Scripts\python.exe -c "import sherpa_embed_asr as s; print(s.__version__)" 2>&1 | Tee-Object -Append benchmark_out\package\logs\4.log
```

期待: どちらも `bundle: OK` と final の行。python 版の smoke が `"ok": true`。wheel を入れた仮想環境で `0.20.0`
（wheel の依存の取得に失敗したら、そのエラーを書く）。

**音声ファイルと暗号化した保存（11-25 の追加）**: Windows でしか確かめられない部分（Media Foundation・DPAPI・CNG）。
`docs\CURSOR_VERIFY.md` の W1〜W4 を python 版の展開先（`$Q`）で実行し、結果を報告の「4 展開後の動作」に書く。

### 5. ベンチアプリ（展開したフォルダから）

```powershell
cd $P
.\ベンチマーク起動.cmd
```

ブラウザで次を確認し、結果を報告に書く（スクリーンショットは不要。言葉で）。

**0.20.0 の確認**（F〜P は 0.17.0 から、Q は 0.18.0 から、R・S は 0.20.0 から） — 前々回（0.16.0）は多くを API で確かめた。今回は**ブラウザの画面で**確かめる（画面を開けないときだけ API で代え、その旨を書く）。

F. **途中の行**: リアルタイムタブ（マイク、または下の G の方法）で話すと、話している間の文が点線の枠の行で新しい端に出て、確定するとその位置が確定文に置き換わる。
   途中の文字が一度出てから消えて空白になる瞬間が無いか（あれば、どんなときか書く）
G. **確定の書き換え**: 確定した行の文字が、表示された後にもう一度書き換わることがほとんど無い（「ASR」の札の行が出たら、その後どう変わったか書く）。
   マイクが無いときは `ASR_BENCH_LIVE_WAV` に 16 kHz の WAV（リポジトリの `testdata\fixtures\ja_meeting_synth_16k.wav`。パッケージには入っていない）を指定して起動すると、リアルタイムタブでその WAV が等速で流れる:
   `$env:ASR_BENCH_LIVE_WAV = "D:\DX\sherpa-embed-asr\testdata\fixtures\ja_meeting_synth_16k.wav"; .\asr-bench-web.cmd`（確認後に `Remove-Item Env:ASR_BENCH_LIVE_WAV`）
H. **遅れのカード**: リアルタイムタブの処理状況に「文字まで（話し終わりから）」「正文化まで（文字から）」が出る。値（中央値と p90）を書く。
   行の時刻にカーソルを置くと「話し終わりから文字まで N 秒・正文化 +M 秒」が出る
I. **リアルタイムの保存**: リアルタイムタブの「表示と保存」で、録音中と停止後に「TXT 保存」「SRT 保存」「コピー」ができる。ファイル名が `リアルタイム_<日時>.txt`
J. **履歴**: ファイルを 1 本文字起こしし、リアルタイムも 1 回止める。ファイルタブの「履歴」に 2 件並ぶ。
   アプリを終了して起動し直し、履歴から開くと文字起こしが出て ▶ で音声が流れる。1 行を ✎ で直し、もう一度起動し直して開くと直した文が残っている。
   「削除」で消え、`%LOCALAPPDATA%\sherpa-embed-asr\sessions\` からもそのフォルダが消える
M. **文字起こしされない区間**: 実機で「音声があるのに文字が出ない」と気づいた録音（手元に無ければ `testdata\fixtures` のいちばん長い WAV と、
   自分で 2〜3 人が間を空けずに話した録音）を、ファイルタブとリアルタイムタブ（`ASR_BENCH_LIVE_WAV` で同じ WAV）で文字起こしする。
   ▶ で聞きながら、音声があるのに確定文が無い区間・文の頭や終わりが欠けた行を探し、あれば時刻と、聞こえた内容・出た文を書く（無ければ「無し」）。
   同じ録音を `asr_events_jsonl.exe <wav> --options "emit_partials=0" --chunk 16000`（1 秒ずつ渡す）と `--chunk 1600` でも流し、
   final の文の違い（片方だけに無い句）を書く
N. **確定文の校正**: 行の ✎（またはダブルクリック）で入力欄が開き、スペースも入力できる。「保存」で文が変わり、「取り消す」で元に戻って入力欄が閉じる。
   Enter で保存・Esc で取り消し。ファイル・リアルタイム・履歴から開いた文字起こしのそれぞれで確かめる
O. **幅**: ファイル・リアルタイムのタブは画面の幅いっぱいに広がる。文字起こしと右の欄の間の仕切りをドラッグすると文字起こしの幅が変わり、
   再読み込みしても保たれる。仕切りのダブルクリックで元の幅に戻る。「話者数の振り直し」は右の「話者」の欄にある
P. **欠落の監査ログ**: M で欠けた区間が見つかったら、同じ録音を `asr_events_jsonl.exe <wav> --options "emit_partials=0;audit_log=C:\tmp\audit.jsonl"` で流し、
   欠けた時刻の前後の行（`job` / `gap` / `drop` / `hole` / `final`）を報告に貼る（どの段で落ちたかがわかる）
Q. **デコーダ FP32（0.18.0）**: 普段の会議録音（または M と同じ録音）を流し、0.17.0 で欠けていた区間（覚えていれば）に文字が出るか。
   相づち・感動詞（「えっ」「うん」など）が以前より多く出ることがある（仕様）。明らかに無い言葉が足されていたら、その時刻と文を報告に書く
R. **ビームサーチの既定（0.20.0）**: 「用語」タブで会議中に語を足したとき、次の確定からその語が効くか（足してから効くまでの待ちが無いか）。
   ファイルタブで同じ録音を流し、文字起こしの速さ（「処理状況」の RTF）を前回の体感と比べる（遅くなったと感じたら書く）。
   正文の文中の「えー」「あのー」・笑い声（ハハハ 等）が消え、「うん」「はい」「おい」は残るか。消えてはいけない語が消えていたら、その文を書く
S. **LLM の退役（0.20.0）**: 「テキスト処理」の表示が「文脈補正（文字 n-gram）」になっている（LLM の表示が無い）。確定の正文が待たされずに出るか
   （確定から正文までの秒数の目安）
K. **話者ごとのまとめ**: 「発話（話者ごと）」で、同じ話者が続く行が、間に長い無音があっても 1 つの発話にまとまる（別の話者が話すと分かれる）。
   「表示と保存」の説明が「同じ話者が続く区間をすべて 1 つにまとめたもの」になっている。「まとめ方を変える」で無音の秒数を入れると、そこで分かれる
L. **2 カラム表示**: 各行が「▶・時刻・話者・名前」と「文字起こし」の 2 列に分かれ、長い文が折り返しても 2 行目以降が左の列の下に回り込まない（左端がそろう）。
   話者の名前が長いとき・ウィンドウの幅を縮めたときの見え方を書く（幅 600 px 以下では 1 列に並ぶ）。文の ✎ で直すときの入力欄も文字起こしの列に出る

**前回までの指摘の確認（0.16.0）** — 前々回（ブランチ package-report-20261116-PC21T0075）の 5 件。前回は B〜D を目視で確かめていない。前回と同じ録音（冒頭が欠落した会議の録音。手元に無ければ `testdata\fixtures` のいちばん長い WAV）で確かめる。

A. **冒頭の欠落**: ファイルタブで文字起こしし、冒頭（最初の 10 秒）に抜けが無いこと。前回抜けた文（「研修のため不在です」）が出るか書く
B. **最初の文字までの待ち**: 「文字起こし」を押してから最初の文字が出るまでの秒数（ストップウォッチで概算）。前回の体感と比べてどうか
C. **表示の伸び方**: 文字が数十秒分ずつまとめて出るのではなく、確定ごとに少しずつ増えるか（0.17.0 から読む速さの打ち出しはやめ、届いたらすぐ出す）
D. **もっさり感**: 処理中にスクロール・タブ切り替えが引っかからないか
E. **【】の提案**: 文字起こしに「提案 N」が出ない（既定で隠す）。「表示と保存」の「補正の提案（「提案 N」）を表示する」に印を付けると出て、
   開いたとき【】ではなく色付きの箇所で示される。外すと消える

**画面のレイアウト（0.15.0 から）**

1. ファイルタブとリアルタイムタブで、**ページ全体が縦にスクロールしない**。左の文字起こしの箱だけがスクロールする。
   右ペインは上に「処理状況」、その下に **設定 / 用語 / 表示（と保存） / 話者** のタブがあり、タブを切り替えても右ペインがはみ出さない。
   ウィンドウの高さを 600 px 程度まで縮めても右ペインが収まる（収まらないときはその旨を書く）
2. 文字起こしの行をクリックすると、右ペインが自動で「話者」タブになる
3. 幅を 900 px 以下に縮めると 1 カラムになり、ページ全体がスクロールする
4. **スクロール位置**: 長めのファイル（`testdata\fixtures` の長い WAV。無ければ `ja_meeting_synth_16k.wav`）を処理しながら、文字起こしの箱を
   途中までスクロールして止める。新しい行が増えても、読んでいる行が動かない（新しい順・古い順のどちらでも）。
   端（新しい順なら一番上、古い順なら一番下）にいるときだけ追従する

**同音異義の選択肢（0.15.0 から）**

5. 環境タブの「正文化」の説明に `[内輪/団扇/other]` の記述がある
6. 日本語の音声（`models\sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01\test_wavs` の WAV か自分の録音）で、文字起こしに
   `[幼児/楊枝/用事/ようじ/other]` のような**選択肢**が出るものがあれば、1 つをクリックして選ぶ。その行の表記が変わる。
   other を押すと入力欄が出て、入力した表記になる。出なかったときは「出なかった」と書く（音声によっては出ない）
7. 同じ読みの箇所が複数あるとき、1 つ選ぶと残りが自動で確定する、または「ほか N か所も確定しました」の表示が出る（出なくてもよい。どうだったか書く）

**従来の項目**

8. 環境タブの「動作条件」に失敗（赤）が無い。sherpa-onnx が「なし」でも失敗にならないこと
9. テキスト処理の欄に「複数チャンネルの入力」（自動 / 話者ごとのマイク / 混合）がある
10. ファイルタブで `C:\tmp\mc_test.wav` を文字起こし → 話者が「マイク 1」「マイク 2」、
    注意書きに「2 チャンネルを話者ごとのマイクとして文字起こししました」（自動判定が mix を選んだ場合は「混合しました」でもよい。どちらだったか書く）
11. 「話者を直す」で名前を付けると表示が変わる。「移す」「まとめる」が出ない（この 2 チャンネルの場合）
12. 確定文の末尾の印（✎、提案 N、（重なり））が、文の最後の行で改行されずに並ぶ
13. `testdata\fixtures\mic_clip_5s.wav`（1 チャンネル）は従来どおり（spk_0 など、「移す」「まとめる」が出る）
14. 起動時にコンソール（黒い画面）が出ない。ブラウザのタブを ✗ で閉じると、数秒（約 6 秒）でアプリが終わる（タスクマネージャーで pythonw.exe が消える）。再読み込み（F5）では終わらない
15. 設定タブでテキスト処理（例: 正文化 OFF）と会議中の用語を変えて終了し、もう一度起動すると同じ設定で始まる。
    `%LOCALAPPDATA%\sherpa-embed-asr\` に `settings.json` がある
16. ファイルタブで文字起こしした行の **▶** で、その区間の音声が流れる（■ で止まる）。リアルタイムでも確定した行の ▶ で流れる
17. 声紋タブで「ファイルから事前登録」→「声紋を保存」。`%LOCALAPPDATA%\sherpa-embed-asr\voiceprints.oed` の先頭 8 バイトが `SEAVPE01` で、
    登録名が中に読めないこと（`Select-String -Path ... -Pattern <登録名> -Encoding UTF8` が何も返さない）。アプリを再起動して登録が残っている。
    一覧の「抹消」で消え、再起動しても戻らない
18. （できれば）別の Windows ユーザーで同じ `voiceprints.oed` を `SHERPA_EMBED_ASR_USER_DIR` で指して起動すると、声紋が読めず（警告）、ファイルが上書きされない

終わったら（14 で閉じていなければ）画面の「終了」で閉じる。

### 6. 報告テンプレート

`docs\real_machine\PACKAGE_<yyyymmdd>_<PC名>.md`:

```markdown
# 配布パッケージ作成 <yyyy-mm-dd> <PC名>（0.20.0）
- CPU / RAM / OS:
- コミット: （git log --oneline -1）
- sherpa-onnx: （SHERPA_ONNX_ROOT）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | | int8 デコーダ / campplus_split / kana_kanji の有無 |
| 2 作成 | | 3 種類（bench / python / lib）それぞれの zip の大きさ・sha256、展開前の大きさ、kana_kanji_check（identical）、`optimized:` の行、engine smoke（bench / python の textcore と `load_sec`、lib の final）、bundle check（0.20.0）、子の PowerShell が要ったか、pip を手元の wheel で続けたか |
| 3 中身 | | 3 種類とも: asr_optimize_model.exe、最適化版エンコーダ、llama.dll・ggml*.dll・models\llm・models\lfm・llm-jp / llama.cpp の表記が**無い**こと、Apache-2.0.txt があること、manifest の flavor。LICENSE と licenses\ の 4 つ（THIRD_PARTY_NOTICES・onnxruntime・sherpa-onnx・oed）、include は asr_c_api.h だけ、manifest の license が MIT、bench の Python で soundfile / av が import できないこと。python / benchmark / scripts\smoke_engine.py の有無が種類どおりか。分割前 CAM++ / INT8 デコーダが無いこと、kana_kanji.tsv が 7.1 MB 前後、SETTINGS_PACK.md、AsrTextCore.cs、sherpa_onnx が import できないこと |
| 4 展開後の動作 | | bundle check、final、llm-context/2、LLM-Context の数（final = llm_context、normalized・correction = 各 upd）、テキストコア（夫婦喧嘩・[内輪/うちわ/団扇/other]・選択・節単位のフィラー除去）、数字（1.5cm・30分）、時刻軸（1 本目と 2 本目の t0 の差がすべて 20.0）、複数チャンネル（ch_0 / ch_1）、起動時間（最適化版 / 元、各 3 回）、先頭の欠落（研修のため）、2 段（final に句読点なし・normalized にあり。同じ確定の normalized が 2 回来たらその件数）、選択の持ち越し、（できれば）英語の振り分け、`correction_llm_retired`、ビームの pending（既定 False / greedy True）、設定パック（SEASET01・用語の読み戻し）、python 版・lib 版の展開（bundle・final・smoke・wheel の版）、CURSOR_VERIFY の W1〜W4（M4A / WMA / WAV / MP3 の読み込み・DPAPI の封印・パスフレーズ・保存セッション・日本語パス） |
| 5 ベンチ | | F〜S（0.20.0。H は値、M は欠けた区間の時刻と内容、P はその監査ログ）、A〜E（前回までの指摘。B は秒数）と 1〜18 の確認結果（選択肢が出たか・出なかったかも書く）。画面で見たか API で代えたか |

気づいたこと:
```
