# 配布パッケージ作成 2026-11-19 PC-A（0.17.0）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `2c7907c Merge claude/modest-hypatia-939e4o: bench wiring fixes (final edits, saved transcripts), resizable full-width transcript, Cursor checks N-O`（`## main...origin/main`、VERSION 0.17.0）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`（手順中に環境変数を設定）
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/...`）。stash せず続行
- 展開確認先: `C:\tmp\sea_pkg_017\sherpa-embed-asr`
- ログ: `benchmark_out\package\logs\`（gitignore）。手順5は `5.log`（M）+ `5_bench.log` + `5_api.log`

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | OK | int8 デコーダ / campplus_split / kana_kanji（**10,738,195**）あり。`1.log` |
| 2 作成 | OK | zip **235,084,347** bytes、sha256 `08b22222c9d228a73e319b91c41df7aa65a8a7edcfb4b59c7ddb5410e51e7ff1`。staged **384,997,555**。kana_kanji_check **identical**。`optimized: …encoder….opt`。engine smoke `"ok": true`、**load_sec 7.25**、textcore OK（夫婦喧嘩 / `[内輪/うちわ/団扇/other]`）。bundle **0.17.0** OK。子 PowerShell **不要**。pip 警告なし（wheelhouse）。0.16.0（235,055,051）比 **+29,296**。`2.log` |
| 3 中身 | OK | asr_optimize_model.exe あり。エンコーダハッシュ pkg≠repo。llama/lfm/分割前 CAM++/fp32/英語 Zipformer なし。kana **7,305,031**。HOMOPHONE/POSTPROCESS/MULTILINGUAL/AsrTextCore あり。`import sherpa_onnx` → ModuleNotFoundError。`3.log` |
| 4 展開後の動作 | OK | bundle OK、final「うん。今月10日。」、llm-context/2 OK。textcore・数字（1.5cm/30分）・`[0.0,20.0]`・ch_0/ch_1 OK。**2段**: final=`うん今月` → normalized=`うん。今月。`。homophone 持ち越し OK。EN `language":"en"` OK。先頭「（冒頭の句）」あり（gap=0/default とも欠落再現なし）。起動時間は下表。`4.log` |
| 5 ベンチ | API+HTML（画面目視なし） | `--web --no-browser` + LIVE_WAV。**M**: chunk 16000/1600 とも `うん。今月。`（差分なし）。A: head_drop に「（冒頭の句）」（3 行）。LIVE asr median **1.55** / text **0.0**。H/I/J/K/L HTML あり。**N**: JS に保存/取り消す・Enter/Esc 配線あり。履歴 open 後の `/api/segment/edit` は **409 競合**（API 代替では未完。画面での校正は未実施）。**O**: `.splitter` + `localStorage`（`--left-w`）+「話者数の振り直し」あり（ドラッグ目視は未）。E `showSuggestions=false`。B 目視未。C/D/1〜4/6〜7/11〜12/18 GUI 未。16 audio 100,844。17 `SEAVPE01`。14: `/api/bye` 後 **7.69 s** で終了。`5.log` / `5_api.log` / `5_bench.log` |

### 手順 2 必須行
- `kana_kanji_check: 247646 readings, 344276 spellings, 0 differ, live 163572 / 163572: identical`
- `optimized: …\encoder-epoch-99-avg-1.int8.onnx.opt`
- `engine smoke: {..., "load_sec": 7.25, ..., "ok": true}`

### 手順 4 起動時間（opt / orig 交互 3 回、壁時計）

| 回 | 条件 | 秒 |
|---|---|---|
| 1 | opt | 9.19 |
| 2 | orig | 7.92 |
| 3 | opt | 7.18 |
| 4 | orig | 7.18 |
| 5 | opt | 7.44 |
| 6 | orig | 7.50 |

opt 平均 ≈ **7.94 s**、orig 平均 ≈ **7.53 s**（1 回目はディスク読み込みで長い。定常はほぼ同程度）。

### 手順 5 M（chunk 比較）
| chunk | final 文 |
|---|---|
| 16000（1 秒） | うん。今月。 |
| 1600（0.1 秒） | うん。今月。 |

差分なし（`ja_meeting_synth_16k.wav`）。

### zip / 展開前
| | bytes |
|---|---|
| zip 0.17.0 | 235,084,347 |
| staged `dist\sherpa-embed-asr` | 384,997,555 |
| 前回 0.16.0 zip | 235,055,051 |
| 差（zip） | +29,296 |

sha256: `08b22222c9d228a73e319b91c41df7aa65a8a7edcfb4b59c7ddb5410e51e7ff1`

パス: `D:\DX\sherpa-embed-asr\dist\sherpa-embed-asr-0.17.0-windows-x64.zip`（コミットしていない）

気づいたこと:
- main は `2c7907c`（ベンチ配線修正・N/O）。pack は手順どおり Tee で完走
- N の API 校正は履歴 reopen 直後に 409。画面での Enter/Esc 確認は未（資産上の配線はあり）
- O は splitter / localStorage の存在を HTML/JS/CSS で確認（ドラッグ操作の目視は未）
- zip はコミットしていない。main へのマージはしていない
