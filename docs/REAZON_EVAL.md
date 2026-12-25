# 実音声評価（ReazonSpeech テスト分割）

`python -m sherpa_embed_asr.eval corpus`（旧 `python -m sherpa_embed_asr.corpus_eval`）で、実際の日本語音声を会議のようにつないだセッションを
製品パイプラインに流し、文字 CER・句読点・断片・発話外の確定・RTF をまとめて測る。

## データ
- `japanese-asr/ja_asr.reazonspeech_test`（ReazonSpeech の評価用分割、5,263 発話、テレビ音声）。
  同意不要。既定の Zipformer は ReazonSpeech で学習しているが、この分割は学習に使われていない。
- 取得は Hugging Face の datasets-server `rows` API（`datasets` ライブラリ不要。`HF_TOKEN` があれば付ける）。
- 既定: 全体から 20 発話ずつ 20 か所 = 400 発話（38.4 分）。番組・話者が偏らない。

```
python -m sherpa_embed_asr.eval corpus fetch --count 400 --cache .cache/reazon_test
python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_test --snr none,20,10 \
    --set num_threads_asr=1 --out reazon_report.json [--dump finals/] [--set KEY=VALUE] [--punct-set KEY=VALUE]
```

- セッション: 40 発話を 0.3〜1.2 秒の間隔でつなぐ（10 セッション）。`--snr` で褐色雑音を加算（`none` でも −80 dB 程度の微小雑音）。
- 指標: 文字 CER（NFKC・句読点除去）、置換・挿入・脱落、「。」「、」の適合率・再現率、
  3 文字以下の確定（断片）、発話のない区間（参照の発話区間との重なり 30% 未満）から出た確定。
- 複数本を同時に走らせるときは `--set num_threads_asr=1`（docs/CPU_OVERSUBSCRIPTION.md）。

## 結果（400 発話、変更前 = この日の一連の変更をすべて外した設定）

| 条件 | 文字 CER | 「。」適合率／再現率（F1） | 断片 | 発話外の確定 | RTF（1 スレッド） |
|---|---|---|---|---|---|
| 雑音なし | 14.11% → **13.28%** | 58/97% (73%) → **72/84% (78%)** | 47 → **19** | 4 → **0** | 0.07 |
| SNR 20 dB | 16.85% → **15.47%** | 53/93% (68%) → **76/83% (79%)** | 30 → **22** | 0 → 0 | 0.07 |
| SNR 10 dB | 17.56% → **15.65%** | 52/94% (67%) → **72/84% (78%)** | 32 → **22** | 3 → **1** | 0.07 |

「変更前」: `asr_lead_pad_sec=0 early_commit_quiet_rel=0 numerals=kanji punct_cut_end_threshold=-1e9
short_text_min_logprob=none` ＋ 句読点モデル `period_threshold=1 period_pause_weight=16`。

## この評価で決めた既定値
- **句読点「。」**: `period_threshold` 1 → 5、`period_pause_weight` 16 → 8（Python / C++）。
  話し言葉では文中の間（ポーズ）に「。」が入っていた（誤りの大半が文中）。適合率 55% → 77%、JSUT でも悪化なし。
- **短い低確信度の結果を捨てる**: `short_text_min_logprob=-0.5`（3 文字以下でトークン対数確率の平均が −0.5 未満）。
  2026-12-25 から既定は −0.35（[ASR_SEARCH.md](ASR_SEARCH.md)）。
  雑音・無音を「うん」「あ」と聞いたものが消え、断片が半分以下。−0.3 は本物の短い返事を消す分が増える。
  C++ は sherpa-onnx の C API に `ys_log_probs` がある版でだけ有効（CMake が自動判別）。
- 文字の無い確定は出さない（Python / C++）。

## 読み方の注意
- **挿入**は変更後に増える（雑音なし 394 → 459）。大半は確定の境目にある「正解に書かれていない発話」
  （テレビ音声の切り出しの端に入っている前後の発話。例: 「〜住民によると」の前の「ずいぶんありましたけどね」）。
  文頭の脱落が減った分、それも書き起こすようになった。本当の誤りは早期確定の区切りでの二重化（「しっしっかり」）が十数文字。
- 「、」の F1 は約 20% で、設定を変えてもほぼ動かない（話し言葉の読点は付け方の揺れが大きい）。
- 正解は算用数字と漢数字が混在する（「１回戦」「もう一回」）。`numerals=digits` の変換と表記が合わない分は置換になる。

## ライブの途中表示（`partial_max_duty`）
実時間で 210 秒を流した計測（`partial_clock=wall`、ASR 1 スレッド。遅い PC は ASR の時間を 3 倍に延ばして再現）。

| PC | 上限 | 途中表示の CPU | 取り込みの最大の遅れ | 確定までの遅れ（中央値） | 更新間隔（中央値） |
|---|---|---|---|---|---|
| 普通 | なし | 45% | 0.84 秒 | 1.52 秒 | 0.5 秒 |
| 普通 | 30% | 26% | 0.56 秒 | 1.33 秒 | 0.7 秒 |
| 遅い（×3） | なし | 62% | 2.73 秒 | 2.70 秒 | 1.1 秒 |
| 遅い（×3） | 30% | 29% | 2.30 秒 | 2.44 秒 | 2.0 秒 |

既定 `partial_max_duty=0.3`（Python / C++）。ファイル処理（`partial_clock=stream`）には効かない。
ベンチのリアルタイム計測は途中表示を止めているので、この設定は製品のライブ表示に効く。
