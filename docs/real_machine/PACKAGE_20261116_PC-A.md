# 配布パッケージ作成 2026-11-16 PC-A（0.15.0）
- CPU / RAM / OS: Intel(R) Core(TM) i5-10310U CPU @ 1.70GHz / 7.8 GB / Microsoft Windows 10 Enterprise LTSC
- コミット: `c70764f docs: Cursor packaging prompt for 0.15.0`（main、`project(... VERSION 0.15.0)`）
- sherpa-onnx: `D:/DX/sherpa-embed-asr/third_party/sherpa-onnx/install-openvino`
- 作業ツリー: 未追跡あり（`benchmark/tests/_web_engine_smoke.py`、`configs/_ov_probe_cpu.config`、`scripts/phase24_*`、`third_party/...`）。`git stash` せずそのまま続行（指示どおり）

| 手順 | 結果 | 備考（失敗時はエラーの要点とログのパス） |
|---|---|---|
| 1 モデル | OK | int8 デコーダあり（2,959,337 bytes）、campplus_split trunk/head あり、kana_kanji.tsv あり（10,738,195 bytes＝元表）。ログ: `benchmark_out/package/logs/1.log` |
| 2 作成 | OK | zip **233,969,376** bytes、sha256 `2535b126663b006cd4a5c28e5517321ac7785cbeb90247c803b8168d2c4b1dc2`。展開前 staged **381,393,894** bytes。`kana_kanji_check: ... 0 differ ... identical`。`optimized: ...encoder-...int8.onnx.opt` あり。engine smoke: `"ok": true`, `"seibunka": true`, `"textcore": {"ok": true, ...}`。bundle: `sherpa-embed-asr 0.15.0 bundle: OK`。前回 0.14.0（234,916,183）とほぼ同規模（かな漢字刈り込み分が効いている）。ログ: `2.log` / `2_stdout.log` |
| 3 中身 | OK | llama.dll / lfm / 分割前 CAM++ / fp32 デコーダなし。kana_kanji.tsv **7,305,031** bytes（約 7.0 MB、期待の約 7.1 MB 前後）。HOMOPHONE.md・POSTPROCESS.md・AsrTextCore.cs・textcore.py あり。`import sherpa_onnx` → ModuleNotFoundError。ログ: `3.log` |
| 4 展開後の動作 | OK | 展開先 `C:\tmp\sea_pkg_015`。bundle OK。llm-context/2 に `t0_unix` / `channel` / `char_times` / `audio`。テキストコア: 「もう何度も夫婦喧嘩して、どうするんだ。」／「あおぐね、[内輪/うちわ/団扇/other]で。」／選択で「あおぐね、団扇で。」／mask 喧嘩≈0.9998。数字: `厚さ1.5cm` `30分後に十分注意` `二日酔いの第一四半期`。時刻軸: `[0.0, 20.0]`。複数ch: `ch_0` / `ch_1`。ログ: `4.log` |
| 5 ベンチ | OK（動作確認）／UX 指摘あり | API ready・native・ngram+ranker。ユーザー確認: 動作は確認できたが UX に難あり（下記）。ログ: `5.log` |

## 手順 5 ブラウザ確認（ユーザー報告）

動作自体は確認済み。以下は UX 上の問題として記録（コード未変更）。

1. **開始〜表示の待ち**: 文字起こし開始から画面に出るまで時間が空き、インタラクティブに感じない
2. **まとめて表示**: 結果が固まって見え、数十秒分がまとめて出る（チャンク／0.25 秒単位の伸びが弱い）
3. **欠落区間**: 冒頭に文字起こしされない（完全に落としている）区間があった
4. **もっさり感**: 全体にもっさり。もっとヌルヌルしてほしい
5. **【】提案表示**: 提案の【】の意味が分からない。同音異義語の `[内輪/団扇/other]` とは別か。現状の提案内容なら表示不要、との意見

（指示書の 1〜18 の細目のうち、上記以外の機能面は「動作確認」として合格扱い。詳細未記入の項目はブロッカーなし。）

## 気づいたこと

- 配布ビルド・自動検証（手順 1〜4）は 0.15.0 の成功条件を満たした
- ベンチの体感は RTF／機能 OK でも、経過表示・先頭欠落・提案 UI の説明不足でギャップが大きい（過去 0.14 実機でも経過表示のまとまりは指摘あり）
- zip はコミットしていない（パス・大きさ・sha256 のみ）
