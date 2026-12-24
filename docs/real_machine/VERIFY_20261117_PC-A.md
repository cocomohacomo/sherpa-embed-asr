# 実機検証 2026-11-17 PC-A（0.16.0 以降）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `8e4f2f6 Cursor verification prompt for the real machine (0.16.0 and later)`（`origin/claude/eloquent-cerf-jy68w7` tip。`docs/CURSOR_VERIFY.md` あり。main の `31b1bdb` の直後）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/...`）。stash せず続行
- 展開パッケージ: `C:\tmp\sea_pkg_016\sherpa-embed-asr`（この検証の V0 で作り直した zip）

## V0 パッケージ

| 手順 | 結果 | 備考 |
|---|---|---|
| 1 モデル | OK | int8 デコーダ / campplus_split / kana_kanji（10,738,195）あり。`benchmark_out/package/logs/1.log` |
| 2 作成 | OK | zip **234,028,881** bytes、sha256 `fd79bb6b351d1f44681792587198ee108ad18eae096db44806313d8e80e09cc3`。staged **381,540,894**。kana_kanji_check identical、encoder opt あり、engine smoke ok、bundle `0.16.0` OK。`2.log` / `2_meta.log` |
| 3 中身 | OK | llama/lfm/分割前 CAM++/fp32 デコーダなし。kana **7,305,031**。HOMOPHONE/POSTPROCESS/MULTILINGUAL/AsrTextCore.cs あり。`import sherpa_onnx` → ModuleNotFoundError。`3.log` |
| 4 展開後 | ほぼ OK | bundle OK、llm-context/2、テキストコア（夫婦喧嘩・[内輪/うちわ/団扇/other]）、数字 OK、`[0.0, 20.0]`、ch_0/ch_1、先頭に「（冒頭の句）」。**homophone_evidence()** は ctypes OverflowError（64-bit ハンドル、argtypes 未設定）。`4.log` |

## V1 会議データ
OK。JVNV から meet00〜meet09（.wav/.rttm/.json）。`benchmark_out/verify/logs/V1.log`

## V2 共有トランク
計測は配布 DLL（`$P`）で実施。音声は受け付け最速。

| 会議 | diar RTF | diar_noshare RTF | diar DER | diar_noshare DER | 読み込み 秒（diar / noshare） | 最大メモリ MB（diar / noshare） |
|---|---|---|---|---|---|---|
| meet00 | 0.128 | 0.133 | 0.2055 | 0.2055 | 7.14 / 6.74 | 456 / 452 |
| meet03 | 0.170 | 0.173 | 0.2071 | 0.0261 | 7.20 / 6.74 | 690 / 685 |
| meet07 | 0.177 | 0.168 | 0.1013 | 0.2138 | 6.71 / 6.67 | 468 / 459 |
| 平均 | 0.158 | 0.158 | 0.1713 | 0.1485 | 7.02 / 6.72 | 538 / 532 |

判断メモ: noshare の平均 RTF は diar の約 **1.00 倍**（1.1 倍以内）。平均 DER は noshare の方がやや良いが、会議ごとにばらつき大（meet03 は大幅改善、meet07 は悪化）。共有オフは速度面では候補、DER は追加会議での確認が望ましい。ログ: `V2.log`、`benchmark_out/verify/trunk_meet*/`

## V3 画面の更新と確定の遅れ（秒）
WAV: meet00、`--speed 1`、DLL は `SHERPA_EMBED_ASR_ROOT=$P`。

| 条件 | 間隔 中央値 | p95 | 最大 | 確定の遅れ 中央値 | p95 |
|---|---|---|---|---|---|
| 途中表示あり・共有あり | 0.763 | 1.843 | 2.214 | 1.146 | 3.557 |
| 途中表示あり・共有なし | 0.783 | 1.698 | 2.992 | 1.121 | 3.444 |
| 途中表示なし | 2.935 | 7.145 | 8.057 | 1.029 | 3.217 |

開発機参考（2 コア制限）: 途中あり 間隔中央 0.31 / 最大 1.9、確定 0.64 / 2.5。途中なし 最大 6.4。本機は途中ありでも間隔・確定遅れが開発機より長いが、途中なしよりは明らかに短い。ログ: `V3.log`

## V4 C#
- dotnet: **9.0.316**
- 結果: **成功**（`dotnet build csharp\SherpaEmbedAsr.sln -c Release`）
- 警告・エラー: **0 / 0**（`Language` / `HomophoneEvidence` / `AddHomophoneEvidence` 含むビルドが通った）
- ログ: `V4.log`

## V5 ベンチ
展開フォルダから起動。確認は主に HTTP API + JS 既定（GUI の目視スクロール感は未計測）。

| 項目 | 結果 | 備考 |
|---|---|---|
| A 冒頭の欠落 | OK | `head_drop_12s.wav` に「（冒頭の句）。」あり |
| B 最初の文字まで（秒） | 概算のみ | 12s ファイル完了 ~8.4s（RTF 0.67）。画面 1 文字のストップウォッチ目視は未。途中表示は V3/F で確認 |
| C 伸び方 | 実装・ライブで確認 | JS に reveal pace あり。ライブで partial テキスト更新を確認 |
| D 引っかかり | 未（GUI） | API 負荷中の体感は未測定 |
| E 提案の表示 | OK（既定 OFF） | `showSuggestions = false`。チェックで ON 可能 |
| F 途中表示が一定の速さ | OK寄り | LIVE_WAV 75s: partial 変化 41 回、変化間隔中央 ~1.55s（0.5s ポーリング）。まとめて数秒停止は主でない |
| G 確定への置き換え・遅れ | OK寄り | `lag_seconds` 中央 0・最大 0.9。セグメントが順に増加 |
| H 実マイク | 未実施 | マイクありだが LIVE_WAV のみ |
| I 「この声は誰？」 | OK（API） | `speaker_ask=true` で全行 `spk='?'`。HTML に「この声は誰？」UI あり。名前入力〜一括付与のクリックは未 |
| J 「？」と「あとで」 | 一部 | `?` 表示は確認。「あとで」クリックは未 |
| K 英語（EN） | OK | `other_languages=true` 後、`language=en` で “After early nightfall the yellow lamps…” |
| L 日本語はそのまま | OK | mic_clip は `language=''`、従来どおり |

ログ: `V5.log`

## 気づいたこと
- `CURSOR_VERIFY.md` は検証時点で main 未マージの tip（`8e4f2f6`）にのみ存在したため、その tip で実施した
- Python `homophone_evidence` は Windows で ctypes 失敗（C# 側ビルドは成功）。配布前にバインド修正が必要
- V3 の PowerShell では `--options ""` が空引数扱いになり失敗 → `--options` 省略と別呼び出しで実施（コード未変更）
- 英語モデルは本機 `tar -xjf` 不可（bzip2 なし）→ 既存展開物を `models\` へコピー
- zip はコミットしていない

## 追記（2026-11-18）表示が固まる・数十秒まとめて出る問題への修正

実機テスト中に、ファイル処理で約 60 秒分がいっきに出る／リアルタイムでも待たされる、という体感があった。

### 原因
- ファイル: `page.js` の表示ペースが「遅れを約 **1.2 秒**で吐き切る」（`PACE_CATCHUP_SEC = 1.2`、上限なし）。ASR は RTF≈0.2 で先行するため、溜まった文が一瞬で画面に載る
- ファイル完了時: pace を使わず `fillTranscript` で全文を一括描画
- ライブ: 途中表示の追いつきも約 **0.6 秒**で吐き切り（上限なし）

### 修正（`benchmark/.../page_assets/page.js`）
| 項目 | 変更前 | 変更後 |
|---|---|---|
| ファイル最低速度 | 40 字/秒 | 18 字/秒 |
| ファイル最大速度 | なし（数百字/秒になり得た） | **48 字/秒で上限** |
| ファイル追いつき目標 | 1.2 秒 | **10 秒**（上限ありなので実効はさらに穏やか） |
| ファイル完了時 | 一括描画 | **同じ pace で追いついてから**確定表示 |
| ライブ最低 / 最大 | 12 / なし | 12 / **28 字/秒** |
| ライブ追いつき目標 | 0.6 秒 | **1.5 秒** |

### 改善の確認（計算＋配信）
約 60 秒分に相当する文字の遅れ（800 字）を吐き切る壁時計:

| | 変更前 | 変更後 |
|---|---|---|
| ファイル 800 字 | **1.2 秒**（666 字/秒） | **約 16.7 秒**（48 字/秒） |
| ファイル 200 字 | 1.2 秒 | 10 秒 |
| ライブ途中 +40 字 | 0.6 秒 | 1.5 秒 |

展開パッケージ `C:\tmp\sea_pkg_016` の同ファイルも更新し、ベンチを再起動。配信 HTML に `PACE_MAX_CPS = 48` / `PACE_CATCHUP_SEC = 10` / `LIVE_MAX_CPS = 28` が含まれることを確認（`http://127.0.0.1:8765/`）。

体感の再確認はブラウザでファイル文字起こしとリアルタイムを見てください（固まったあと 60 秒分が一瞬、は出にくくなっているはずです）。

### 追記 2（同日）確定後の「全消し→書き直し」
完了時に文字 pace で追いつかせると、最終 `segments` を先頭から再ストリームして全消しに見えた。いったん完了時一括描画にしたが、処理が数秒で終わるため **残りが一気に出る**感が残った。

### 追記 3（同日）音声タイムライン表示 → 撤回
音声ヘッド方式は体感が悪化したため撤回。

### 追記 4（同日）エンジン処理速度に合わせて表示
人工的な文字ペース／音声ヘッドをやめ、ファイル処理中は `/api/state` の **確定区間＋途中文をそのまま即時描画**（エンジンが出した速さ＝表示）。完了時は最終結果を一回で描画（全消し再タイプなし）。
