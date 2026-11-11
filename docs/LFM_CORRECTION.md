# LFM2.5 による確定文の文脈補正（ライブラリ組み込み、2026-11-09）

> 2026-11-10 追記: 既定の文脈補正は、LFM を使わない軽量版（文字 n-gram ＋ 語の共起グラフ）になった。精度は同等、CPU は約半分。
> 既定で有効。この文書の LFM 版は `correction_lm=lfm` で使える。[LIGHT_CORRECTION.md](LIGHT_CORRECTION.md)。

確定（final）が出たあと、バックグラウンドで小型 LLM（LiquidAI LFM2.5-230M）を**プロセス内**で動かし、
**生成ではなく選択**で確定文を補正する。決めきれないものはユーザへの提案にする。
オプション `correction_suggest=1` で有効（既定は無効。無効なら挙動はバイト一致）。

前段の検討: [CONTEXT_CORRECTION.md](CONTEXT_CORRECTION.md)（生成による書き換えは CER を悪化させた）、
[LFM_INT4_ONNX_STUDY.md](LFM_INT4_ONNX_STUDY.md)（INT4 ONNX 化は見送り、語彙の絞り込みを推奨）。

## 1. モデル: Q8 のまま日本語語彙に絞る

`scripts/prune_lfm_vocab.py` で LFM2.5-230M-Q8_0.gguf の語彙を日本語向けに絞る。
残すのは次のトークン:
- 制御用のトークン
- 1 バイトのトークン 256 個（どんな文字列も分解できる）
- かな・漢字・全角記号・数字
- 3 文字以下の ASCII
- 多バイト文字の断片
- 上のトークンを BPE で組み立てるための部品（閉包）

埋め込み（出力層と共有）の行を切り出し、トークン ID を詰め直す。

| | 元（Q8_0） | 日本語語彙版（Q8_0） |
|---|---|---|
| 語彙 / BPE マージ | 65,536 / 63,683 | **17,022 / 16,260** |
| ファイル | 246.6 MB | **192.0 MB（−22%）** |
| 候補選択 2 択 / 4 択（JVNV 96 件） | 84.4% / 80.6% | **84.4% / 80.6%**（同一） |
| 検出 AUROC（JVNV / ReazonSpeech） | 0.759 / 0.620 | **0.759 / 0.620**（同一） |
| 1 文の順伝播（23 トークン） | 41 ms | 36 ms |
| 評価プロセスの最大 RSS | 618 MB | 449 MB |

テキスト 500 文（正解文・認識文）は 1 文字も欠けずに往復し（トークン化 → 復元）、トークン数は 9,628 → 9,630 とほぼ同じ。

```bash
python scripts/prune_lfm_vocab.py models/lfm/LFM2.5-230M-Q8_0.gguf models/lfm/LFM2.5-230M-ja-Q8_0.gguf
```

既定のモデルパス（`correction_model`）は `models/lfm/LFM2.5-230M-ja-Q8_0.gguf`。環境変数 `ASR_CORRECTION_GGUF` で上書きできる。

## 2. 処理: 全文を入れて選ばせる（Kev 形式の選択問題）

確定 1 件ごとに、補正スレッド（1 スレッド）で次を行う（`src/correction.cpp`）。

1. **検出**: 確定文の全文を LFM に 1 回通し（順伝播のみ）、文字ごとの驚き度（−log P）を得る。
   次のどちらかに当たる文字に印を付け、連続する印を最長 4 文字の区間にする:
   - ASR のトークン対数確率が −0.5 以下（`llm_low_logprob`）
   - 驚き度が 10.5 以上（`correction_lm_surprisal`）で、かつ ASR の対数確率が −0.05 以下（`correction_lm_min_logprob`）
2. **候補**: 対数確率が最も低い区間から 3 つまで選ぶ。区間の手前までの文脈で、LFM の次トークン上位から日本語の候補を作る（区間あたり 4 個、`correction_candidates`）。
   区間の長さに届くまでは、最大 3 トークンを貪欲に足す。
   用語辞書の語も候補に加える（分野外の語への対策）。
3. **聞き直す**: その確定の音声を、候補をホットワードにしてもう一度デコードする（ビームサーチ、`correction_hotword_score`=2.0）。
   変化が印の区間（±1 文字）の中だけに収まった結果だけを選択肢にする。**LLM は音を聞けないが、ASR は聞ける。**
4. **選ぶ**: 「認識どおり」と「聞き直した結果」の 2 択を全文で LFM に問い、文の対数尤度から確率 P を出す。
   これは [Kev](https://github.com/jaredpalmer/kev) の choice 形式と同じ形の問い（状態 = 全文、選択肢 = 候補文、答え = 確率）を、
   生成なしの尤度比較で解いたもの。

### 確定するか、提案にとどめるか

| 条件 | 出力 |
|---|---|
| P ≥ 0.9（`correction_auto_prob`）、**かつ**音響的にも良い、**かつ**他の声と重なっていない | **確定補正**（`correction_applied=1`）。書き出し（JSON / SRT / VTT / TXT）も置き換わる |
| 上の条件を満たさないが P ≥ 0.1（`correction_suggest_prob`） | **ユーザ提案**（`correction_applied=0`）。`correction_options` に選択肢と確率 |
| 聞き直しても変わらず、ASR 自身が怪しいとした区間がある | **提案**（区間を【】で囲んだ文） |

「音響的にも良い」（`AcousticallyBetter`）の条件:
- 置換・挿入: 新しい文字の ASR 対数確率の平均が、置き換えた文字の平均より高く、かつ −0.5 より大きい。
- 削除だけの変化: 消す文字が −0.5 以下（ASR 自身が疑っていた）。
- ひらがな / カタカナの違いだけ（じろじろ → ジロジロ）: 確定しない。

この条件は実測で必要だった。LFM の確率は誤った変更（軌道 → 気道、2 月 → 警察）でも 0.99 以上に張り付く。
条件を入れる前は ReazonSpeech で 3 件改善・4 件悪化だったが、入れた後は 1 件改善・0 件悪化になった。

### 弱点への LFM の利用

| 弱点（SPEC_REPORT §6.5） | 使い方 | 実測 |
|---|---|---|
| 読点「、」の F1 が低い | 句読点モデルが打った読点ごとに「あり / なし」の文の尤度を比べ、LL(あり) − LL(なし) ≤ −3（`correction_comma_delta`）なら外す。確定補正として出す | テキスト評価（`scripts/eval_lfm_punct.py`）で F1 JVNV **0.475 → 0.522**、ReazonSpeech **0.283 → 0.327**（適合率 0.373 → 0.466 / 0.212 → 0.278）。LFM で読点を足す方向は、片方のデータで調整するともう片方で悪化したので採用せず |
| 同じ大きさの他人の声 | 話者分離が他の声との重なりを検出した確定は、自動では変えず提案だけにする（重なり区間では聞き直しの信頼性が落ちるため） | 誤った確定補正を防ぐ安全策（CER は変えない） |
| 学習分野外の語 | 用語辞書の語を聞き直しの候補に加え、LFM の選択にかける | 辞書が必要（この評価コーパスには無い） |
| 連続処理での区切れ | 確定の切れ目は変えない（`cut_end` の確定は句点を付けない既存の扱いのまま） | — |

## 3. 実測（C++ エンジン、1 発話ずつ VAD・句読点込み）

`scripts/eval_engine_correction.py` で測定。補正は確定のあとに別スレッドで走り、
`correction_applied=1` の補正だけを、t0_unix / t1_unix が一致する確定に反映した。

| コーパス | CER 前 → 後 | 発話ごとの改善 / 悪化 | 確定補正 / 提案 | 補正の RTF（1 スレッド） | ASR の RTF |
|---|---|---|---|---|---|
| ReazonSpeech 100 | 13.21% → **12.98%** | 2 / 0 | 43 / 103 | 0.086 | 0.028（変化なし） |
| JVNV 150 | 13.27% → **13.10%** | 4 / 0 | 66 / 221 | 0.082 | 0.028（変化なし） |

（2026-11-10 改訂: AMX 搭載 CPU で LFM のスコアが壊れていた不具合を直して測り直した。
修正前は 13.03% / 13.19%、改善 1 / 悪化 0 と 2 / 1。[LFM_HOTWORDS_OPENVINO.md](LFM_HOTWORDS_OPENVINO.md) §0）

確定補正の大半は読点の削除で、CER には効かない（CER は句読点を除いて数えるため）。
語の確定補正は「音を聞き直して変わり、LFM も ASR もそちらを選ぶ」場合に限られるので少なく、
CER の改善は小さいが悪化をほぼ出さない。決めきれない候補は提案に回る。

Python で作った試作（`scripts/eval_choice_correction.py`、発話単位）では、JVNV 11.14% → 10.86%、ReazonSpeech 7.50% → 7.41% だった。
ただし JVNV の改善の多くは「えっ」「うお」などの感動詞の削除によるもの（JVNV の正解文には感動詞が書かれていない）。

### 費用

| 項目 | 値 |
|---|---|
| 補正スレッドの CPU | 1 コア × RTF 約 0.10（この機械）。目標機（i5-10310U、約 4.3 倍遅い）では約 0.43 |
| 内訳（確定 1 件、15〜30 文字） | 検出 40〜90 ms、候補 50〜500 ms、聞き直し 90〜300 ms、選択と読点 0〜200 ms |
| メモリ | 聞き直し用の認識器 約 236 MB + LFM 約 370 MB（重みの再配置あり）/ 約 190 MB（`correction_repack=0`、補正は約 1.5 倍遅くなる） |
| ASR の RTF | 変化なし（確定はこれまでどおり貪欲探索） |
| 遅れたとき | 待ちが 64 件を超えると古いものから捨てる（確定そのものは遅れない） |

試して採用しなかった案: 聞き直しをエンジンの認識器で兼ねる（確定もビームサーチにする）。メモリは約 236 MB 減るが、
ASR の RTF が 0.029 → 0.043（+50%）になり、CER は改善しなかった。

## 4. API

`ASR_EVENT_CORRECTION`（11）に次の欄を追加した（AsrEvent の末尾に追記。古い読み手は無視できる）。

| 欄 | 内容 |
|---|---|
| `text` / `raw_text` | 新しい文 / 元の確定文 |
| `t0_unix` / `t1_unix` | 対象の確定（確定イベントと同じ値） |
| `correction_applied` | 1 = ライブラリが確定した補正（確定を置き換える）、0 = ユーザ提案 |
| `correction_prob` | LFM の確率（【】の提案は 0、読点だけの補正は 1） |
| `correction_options` | JSON `[{"text": .., "prob": ..}]`（無いときは NULL） |

`asr_engine_stats_json` に `correction_pending` / `correction_applied` / `correction_suggested` / `correction_wall_sec` を追加。
`asr_events_jsonl` は終了前に補正の完了を待ち、補正イベントも出力する。
Python（`native_engine`）は `{"type": "correction", "applied", "prob", "options", ...}`、
C# は `CorrectionApplied` / `CorrectionProb` / `CorrectionOptions` を返す。

## 5. ビルド

llama.cpp の C API を、ある場合だけリンクする（[BUILD.md](BUILD.md)）。

```bash
cmake -S . -B build -DLLAMA_CPP_ROOT=/path/to/llama.cpp   # include/llama.h と lib/libllama.so（llama.lib）
```

`LLAMA_CPP_ROOT` が無ければ従来どおりビルドされる。その場合 `correction_suggest=1` にすると、
初期化時の警告に `correction_unavailable: built without llama.cpp` が出る。
llama.cpp の版はヘッダとライブラリで揃えること（構造体を値で渡す API のため）。
Windows では llama.dll / ggml*.dll を sherpa_embed_asr.dll と同じフォルダに置く。

## 6. 検証

| 項目 | 結果 |
|---|---|
| ゴールデン 11 ケース（補正なし） | 全件一致 |
| C++ 単体テスト | `TokenChars` / `FlagSpans` / `ChangesInside` / `MarkSpans` / `AcousticallyBetter` / 選択肢 JSON を追加、全件成功 |
| Python テスト 283 件、ベンチ 132 件 | 全件成功（`test_correction_suggest` は実モデルで補正イベント・書き出しの置き換えを確認） |
| AMX 搭載 CPU | 聞き直しを別スレッドで実行（onnxruntime が AMX のタイル設定を書き換え、ggml の計算が壊れるため） |
| TSan（話者分離 + 補正） | データ競合 0。ggml の AMX 行列積は TSan 下で落ちるため、`SHERPA_EMBED_ASR_LLAMA_NO_REPACK=1` で実行 |
| ASan + UBSan（同上 + 単体テスト） | 検出なし |
| 書き出しのスレッド安全性 | `TranscriptNative` に排他を追加（確定・補正・書き出しが別スレッドのため） |
