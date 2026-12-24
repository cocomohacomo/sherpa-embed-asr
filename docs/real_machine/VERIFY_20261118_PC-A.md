# 実機検証 2026-11-18 PC-A（2026-11-18 版）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `e30f83a Merge claude/eloquent-cerf-jy68w7: Cursor verification prompt for 2cabed5 and later`（`main`、2cabed5 以降）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/...`）。stash せず続行
- 展開パッケージ: `C:\tmp\sea_pkg_016\sherpa-embed-asr`（本検証の V0 で作成）
- ログ: `benchmark_out\verify2\logs\`（gitignore）

## V0 パッケージ

| 手順 | 結果 | 備考 |
|---|---|---|
| 1 モデル | OK | int8 / campplus_split / kana_kanji。`benchmark_out/package/logs/1.log` |
| 2 作成 | OK | zip **234,090,871** bytes、sha256 `982b4b353165a69c6ef2cef054241a034dd34172887fb0a8f8a7eb1861566b99`。staged **381,694,875**。bundle `0.16.0`。`2_meta.log` |
| 3 中身 | OK | llama/lfm/分割前 CAM++/fp32 デコーダなし。kana **7,305,031**。`PYTHON_API.md=True`、`api.py` は site-packages にあり（`python\sherpa_embed_asr\api.py` 経路は無し）。`import sherpa_onnx` → ModuleNotFoundError（同梱 Python 想定どおり）。`3.log` |
| 4 展開後 | OK | bundle OK、テキストコア・`continuous_time [0.0, 20.0]`、先頭に「（冒頭の句）」。**homophone_evidence()** は OverflowError なし（`1 'うちわ\t団扇\t3.000\n'`）。`4.log` / `verify2/logs/V0.log` |

- homophone_evidence(): **OK**（前回 NG の ctypes OverflowError は解消）
- PYTHON_API.md・api.py 同梱: **PYTHON_API.md あり**。`api.py` は `python\Lib\site-packages\sherpa_embed_asr\api.py` のみ（手順書の `python\sherpa_embed_asr\api.py` は **False**）

## V1 Python API

| 項目 | 結果 |
|---|---|
| CLI の SRT | **NG** |
| load_sec / file_sec | load_sec **7.44** / file_sec 未計測（wav 欠落で停止） |
| same_times | 未 |
| stream_events | 未 |
| stream_text に「（冒頭の句）」 | 未 |

コマンド:
```text
$PP -m sherpa_embed_asr $P\python\tests\data\head_drop_12s.wav --diarization --format srt
```
環境: `P=C:\tmp\sea_pkg_016\sherpa-embed-asr`、同梱 Python、`PYTHONPATH=$P\python`、HEAD `e30f83a`

エラー全文（要点）:
```text
FileNotFoundError: [Errno 2] No such file or directory:
'C:\tmp\sea_pkg_016\sherpa-embed-asr\python\tests\data\head_drop_12s.wav'
```

原因: 配布 zip に `python\tests\` 自体が無い。wav はリポジトリの
`D:\DX\sherpa-embed-asr\python\tests\data\head_drop_12s.wav` にのみ存在。
コードは変更していない。ログ: `verify2/logs/V1.log`

## V2 日本語フォルダ
- fsutil 8dot3name: **Access is denied**（管理者権限なし。報告のみ）
- dir /x の短い名前: **あり**（`会議テ~1` → `会議テスト`）
- 結果: **NG**（日本語パスへのコピーと Transcriber 起動までは到達。同じ wav 欠落で FileNotFoundError）
```text
FileNotFoundError: ...\会議テスト\sherpa-embed-asr\python\tests\data\head_drop_12s.wav
```
終了後 `C:\tmp\会議テスト` は削除済み。ログ: `V2.log`

## V3 壊れた入力
- nan_inf: / x32768: / input_repaired: **すべて未**（read_wav の時点で同じ FileNotFoundError）
- ログ: `V3.log`

## V4 表示の待ち（秒、meet00、等速）

DLL: `SHERPA_EMBED_ASR_ROOT=$P`、`C:\py311\python.exe`

| 条件 | 間隔 中央値 | p95 | 最大 | 確定 中央値 | p95 | 最初の文字 中央値 | p95 |
|---|---|---|---|---|---|---|---|
| 途中表示あり・共有あり | 0.805 | 2.008 | 2.506 | 1.177 | 3.603 | 0.479 | 1.638 |
| 途中表示あり・共有なし | 0.770 | 1.995 | 2.656 | 1.183 | 3.408 | 0.504 | 2.458 |
| 途中表示なし | 3.031 | 7.209 | 8.041 | 1.058 | 3.225 | 3.718 | 7.791 |
| （前回）途中表示あり・共有あり | 0.763 | 1.843 | 2.214 | 1.146 | 3.557 | – | – |

所見: 前回比で間隔・確定は同程度〜わずかに長い。途中表示ありはなしより明らかに短い。ログ: `V4.log`

## V5 共有トランク（10 会議）

音声は受け付け最速。各ケース別プロセス。

| 会議 | diar RTF | noshare RTF | diar DER | noshare DER |
|---|---|---|---|---|
| meet00 | 0.138 | 0.126 | 0.2055 | 0.2055 |
| meet01 | 0.191 | 0.189 | 0.0422 | 0.0422 |
| meet02 | 0.174 | 0.172 | 0.1750 | 0.1866 |
| meet03 | 0.181 | 0.181 | 0.2071 | 0.0261 |
| meet04 | 0.163 | 0.159 | 0.2890 | 0.2890 |
| meet05 | 0.151 | 0.150 | 0.0562 | 0.0562 |
| meet06 | 0.149 | 0.150 | 0.0408 | 0.1569 |
| meet07 | 0.160 | 0.168 | 0.1013 | 0.2138 |
| meet08 | 0.139 | 0.133 | 0.2254 | 0.2966 |
| meet09 | 0.144 | 0.143 | 0.1903 | 0.1903 |
| 平均 | 0.1590 | 0.1571 | 0.1533 | 0.1663 |

DER が下がった会議の数: **1**（meet03 のみ） / 判断: noshare の平均 RTF は diar の約 **0.99 倍**（1.1 倍以内）だが、平均 DER は **悪化**し、改善会議も 6 未満 → **共有オフは採用しない**。ログ: `V5.log`、`benchmark_out/verify2/trunk_meet*/`

## V6 ベンチ

展開パッケージから `asr_bench.py --web --port 8765 --no-browser` を起動。確認は主に HTTP API + 配信 HTML/JS（GUI のストップウォッチ目視・実マイク・クリック操作は未）。パッケージに `python\tests\data\head_drop_12s.wav` が無いため、ファイル確認はリポジトリ側 wav を `/api/transcribe` に投入。

| 項目 | 結果 | 備考 |
|---|---|---|
| A 冒頭 | OK | 「（冒頭の句）。」あり（API） |
| B 最初の文字まで（秒、3 回） | 概算のみ | head_drop で first_text ≈ **0.57 s**（1 回・API）。GUI ストップウォッチ 3 回は未。読み直し含む 1 回目は未分離 |
| C 増え方・終了時 | OK寄り | 処理中に segments が増える。完了 `state=done`。ファイル用の人工 PACE_* は無し（エンジン速度表示） |
| D 引っかかり | 未（GUI） | |
| E 提案 | OK（既定 OFF） | `showSuggestions = false` |
| F 途中表示 | OK寄り | LIVE_WAV 約 80 s: partial 変化 **47** 回、間隔中央 ≈ **1.54 s** |
| G 置き換え・遅れ | OK寄り | `lag_seconds` 中央 0・最大 **0.3** |
| H 実マイク | 未実施 | LIVE_WAV のみ |
| I 「この声は誰？」 | OK（API） | `speaker_ask=true` で `/api/speaker/requests` に 1 件。HTML に UI 文言あり。名前入力クリックは未 |
| J 「？」と「あとで」 | 一部 | meet00 の 29 行すべて `spk='?'`。「あとで」クリックは未 |

ログ: `V6.log` / `V6_api.json` / `V6_api2.json`

## 気づいたこと
- 配布パッケージに `python\tests\data\`（少なくとも `head_drop_12s.wav`）が入っておらず、手順書どおりの V1〜V3 はすべて FileNotFoundError で NG。V6 のファイル確認はリポジトリ側 wav で代替
- `api.py` の配置は site-packages のみ（手順書の `Test-Path ...\python\sherpa_embed_asr\api.py` は False）
- V4 の `--options base` 指定は問題なく動作（前回の空文字 `""` 問題は回避済み）
- 足りないツールの追加インストールはしていない（本機に `C:\py311\python.exe` あり）
- zip はコミットしていない
- main へのマージはしていない
