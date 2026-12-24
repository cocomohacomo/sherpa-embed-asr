# 配布パッケージ作成 2026-11-17 PC-A（0.16.0）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `1f32994 Merge claude/eloquent-cerf-jy68w7: version 0.16.0`（main、`project(... VERSION 0.16.0)`）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/Intel.ML.OnnxRuntime.OpenVino.1.24.1.zip`、`third_party/sr-data/`）。`git stash` せずそのまま続行（指示どおり）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | OK | int8 デコーダあり（2,959,337 bytes）、campplus_split trunk/head あり、kana_kanji.tsv あり（10,738,195 bytes＝元表）、`python/tests/data/head_drop_12s.wav` あり。ログ: `benchmark_out/package/logs/1.log` |
| 2 作成 | OK（1回目失敗→再実行） | **1回目**: `cmake --install` が `dist\sherpa-embed-asr/bin` を作れず失敗（`Maybe need administrative privileges`。実体はロック/残骸疑い。コード未変更で staging を消して再実行）。ログ控え: `2_attempt1_raw.log` / `2_attempt1_err.log`。<br>**2回目 OK**: zip **234,019,025** bytes、sha256 `5fea98c97d931fa415376560521b122b0e79c165bcc830a62f9df44b10fa0b8b`。展開前 staged **381,513,026** bytes。前回 0.15.0（zip 233,969,376 / staged 381,393,894）との差は zip +49,649・staged +119,132（数 MB 未満）。`247646 → 186905 readings, 10.7 → 7.3 MB`、`kana_kanji_check: ... 0 differ ... identical`、`optimized: ...encoder-...int8.onnx.opt`、engine smoke `"ok": true` / `"seibunka": true` / textcore ok、`sherpa-embed-asr 0.16.0 bundle: OK`。ログ: `2.log` / `2_meta.log` |
| 3 中身 | OK | llama.dll / lfm / 分割前 CAM++ / fp32 デコーダなし。英語 Zipformer なし。kana_kanji.tsv **7,305,031** bytes。HOMOPHONE.md・POSTPROCESS.md・MULTILINGUAL.md・AsrTextCore.cs・textcore.py あり。`import sherpa_onnx` → ModuleNotFoundError。ログ: `3.log` |
| 4 展開後の動作 | ほぼ OK（持ち越し API 失敗） | 展開先 `C:\tmp\sea_pkg_016`。bundle OK。final「うん、今月。」。llm-context/2 に `t0_unix` / `channel` / `char_times` / `audio`。テキストコア: 「もう何度も夫婦喧嘩して、どうするんだ。」／「あおぐね、[内輪/うちわ/団扇/other]で。」／選択「あおぐね、団扇で。」／mask 喧嘩≈0.9998。数字: `厚さ1.5cm` `30分後に十分注意` `二日酔いの第一四半期`。時刻軸: `[0.0, 20.0]`。複数ch: `ch_0` / `ch_1`。<br>**先頭欠落**: `asr_head_gap_sec=0` も default も 1 本目に「…（冒頭の句）」、2 本目「（続き）…」（欠落なし。期待どおり default で「（冒頭の句）」が残る）。<br>**同音異義の持ち越し**: `add_homophone_evidence` は 1 を返すが、`homophone_evidence()` で `ctypes.ArgumentError: argument 1: OverflowError: int too long to convert`（64-bit ハンドルに対し `asr_engine_homophone_evidence` の argtypes 未設定）。修正案（未適用）: `native_engine.py` で当該 C API の `argtypes` を `c_void_p` 等に設定。<br>**英語振り分け**: `tar` の bzip2 フィルタ無し → Python `tarfile` で展開。英語 final に `"language":"en"` と文「After early nightfall the yellow lamps…」。日本語（mic_clip）は `language` なし。ログ: `4.log` |
| 5 ベンチ | OK（API＋JS 確認）／GUI 目視は一部未 | 展開フォルダから `ベンチマーク起動.cmd` → `pythonw`（コンソールなし）。`http://127.0.0.1:8765/` 200。`/api/system` requirements overall=ok（赤なし。sherpa-onnx なしでも失敗にしない）。native / ngram+ranker。詳細は下表。ログ: `5.log` / `5_api.log` |

## 手順 5 確認（A〜E・1〜18）

前回指摘（A〜E）:

| 項目 | 結果 |
|---|---|
| A 冒頭の欠落 | **改善確認**（API 文字起こし）。`head_drop_12s.wav` で 2 本目相当に「（冒頭の句）。（続き）…」が出た |
| B 最初の文字までの待ち | ファイル受理は即座。12 秒 WAV の完了まで約 9.1 秒（RTF 0.744）。画面の「最初の 1 文字」ストップウォッチ目視は未実施（reveal 用 JS `pace` は同梱） |
| C 表示の伸び方 | ソース上、途中行を約 20 Hz で伸ばす `pace`/`revealed` 実装あり。体感の目視は未実施 |
| D もっさり感 | GUI 操作感の目視は未実施 |
| E 【】の提案 | **既定 OFF を確認**（`let showSuggestions = false`。localStorage `show-suggestions==="1"` のときだけ ON）。チェック「補正の提案（「提案 N」）を表示する」あり |

画面・機能:

1. レイアウト（縦スクロール抑制等）: CSS/JS 上の意図は同梱。600px/900px の実ウィンドウ縮小は未実施  
2. 行クリック→話者タブ: 未実施（要 GUI）  
3. 900px 以下 1 カラム: 未実施  
4. スクロール位置の追従: 未実施  
5. 正文化説明に `[内輪/団扇/other]`: **あり**（HTML）  
6. 同音異義クリック選択: 手順 4 の TextCore では OK。ベンチ画面上のクリックは未実施  
7. 複数箇所の自動確定: 未実施  
8. 動作条件に赤なし: **OK**（overall=ok）  
9. 「複数チャンネルの入力」: **あり**  
10. `mc_test.wav`: **OK**。話者 `ch_0`/`ch_1`、警告「2 チャンネルを話者ごとのマイクとして文字起こししました」  
11. 「話者を直す」等: GUI 未実施（API rename はパラメータ要確認で 400。コード未変更）  
12. 末尾印の改行: 未実施  
13. `ja_synth_5s.wav` 1ch: 手順 4 で final 出ることを確認  
14. コンソールなし / pythonw: **確認**。タブ閉じ終了の秒数は未計測（アプリは起動中のまま残している）  
15. 設定の永続: `%LOCALAPPDATA%\sherpa-embed-asr\settings.json` **あり**  
16. ▶ 再生: 未実施  
17. 声紋: `voiceprints.oed` 先頭 8 バイト **`SEAVPE01`**。抹消〜再起動は未実施  
18. 別ユーザーでの読取拒否: 未実施  

## 気づいたこと

- 配布ビルド自体は 0.16.0 の成功条件を満たした（zip 規模も 0.15.0 とほぼ同じ）
- 手順 2 の初回 `cmake --install` 失敗は権限というより `dist\sherpa-embed-asr` 側の一時的阻害。再実行で解消（コード変更なし）
- 新機能 `homophone_evidence` の ctypes バインドが Windows 64-bit で壊れている（持ち越し検証不可）
- 英語モデル取得後、`tar -xjf` は本機に bzip2 が無く失敗。Python 標準の bz2 で展開できた（追加ツールは入れていない）
- zip はコミットしていない（パス `dist\sherpa-embed-asr-0.16.0-windows-x64.zip`・大きさ・sha256 のみ）
- ベンチは報告時点で `http://127.0.0.1:8765` 起動中（GUI 目視の続き用）
