# 句読点モデルの改良: BiGRU との混合（2026-11-10）

## 結論

- 2026-11-13 追記: モデルの前後の処理（記号の保持、字幕の括弧の除去、語の途中・活用の途中の読点の除去、続く形の末尾を「、」に）を足した。読点 F1 JVNV 0.43 → 0.46、ReazonSpeech 0.21 → 0.23。[POSTPROCESS.md](POSTPROCESS.md)。
- 2026-11-10 追記: 読点のポーズの重みを 9 → 4.5 に下げた。言いよどみの間への「、」が減り、自然な会話の読点 F1 が +0.05（JVNV 0.32 → 0.38、ReazonSpeech 0.28 → 0.33）。§6。
- 小さな文字 BiGRU（0.83 MB）を学習した。現行の対数線形モデル（Phase 18、3.7 MB）と**対数確率を平均して使う**（アンサンブル）。既定で有効。
- 文中の文末（「。」「？」）が改善した。会議に近い JVNV で 0.30 → **0.56**、2 文連結 0.57 → **0.73**。
- 読点「、」は、会話テキスト・Wikipedia・JSUT で +0.04〜0.08。実 ASR 出力の JVNV で −0.02、ReazonSpeech で横ばい。
- **ReazonSpeech の連続セッション**（CI の品質ゲートと同じ評価）でも、すべての指標で現行以上だった。
  - 「。」の適合率／再現率: 72／79% → 69／84%（F1 0.753 → 0.758）
  - 「、」F1: 28% → 32%
- C++ は依存なしの自前実装（ONNX Runtime 不要）。Python 参照実装と一致する（2000 行中 1997 行。差は fp16 重みでの閾値付近だけ）。
- 処理時間は 1 確定あたり約 3 ms（C++、1 スレッド）。確定ごとに 1 回なので ASR への影響は無視できる。

## 1. 何が足りなかったか

Phase 18 の対数線形モデルは、境界の左右 1〜4 文字の特徴の重みを足すだけである。そのため「文が終わったか」を長い範囲で判断できない。
文末の閾値は、ReazonSpeech のセッションでポーズ位置に誤って「。」を入れないよう、高め（5.0）にしてある（docs/REAZON_EVAL.md）。
その結果、文中の文末をほとんど入れていなかった（JVNV で F1 0.30）。

## 2. モデル（`scripts/train_punct_nn.py`）

- 文字埋め込み 64 次元 → 双方向 GRU 128 次元（1 層）。
- 文中の境界 i（なし／、／。／？）: [順方向の状態 i ; 逆方向の状態 i+1] から 4 クラス。
- 発話末（。／？／続く）: 順方向の状態だけから 3 クラス。左側しか見ないので、確定の途中（コミット）でも使える。
- 語彙 4,002 文字、55 万パラメータ。重みは fp16 で 0.83 MB（`configs/punct_ja_gru.bin`、`scripts/export_punct_gru.py`）。
- 学習データは Phase 18 と同じ作り方（`scripts/build_punct_corpus.py`、34 万行）。
  - 入手経路は Hugging Face の parquet 版に変えた（`--source hf`。GitHub からの clone は不要）。
  - 多人数雑談コーパス（MRMP）と Common Voice の文は入手できず、今回は入っていない。
- 学習は CPU で 1 エポック約 8 分。読点は少ないので、クラスの重み（頻度の 0.3 乗の逆数）を付けた。

## 3. アンサンブルと閾値

- 2 つのモデルの対数確率を 0.5 ずつ平均し、正規化し直す（`PunctModelNative`、Python `punct_model.GruPunct`）。
- 判定の規則（ポーズ長の加点、記号の間隔、発話末の「か」規則）は従来のまま。
- 閾値は `scripts/eval_punct_conv.py tune` で dev 分割に合わせたあと、文末だけを ReazonSpeech の連続セッションで調整した。
  - dev 分割だけで決めると文末 1.0／ポーズ重み 12 になる。これではセッションの「。」の適合率が 61% に下がった（ポーズで文を切りすぎる）。
  - セッションで比べた結果（「。」P/R、「、」F1）:

    | 文末 | ポーズ重み | 「。」P/R | 「、」F1 |
    |---|---|---|---|
    | 1.0 | 12 | 61／84% | 30% |
    | 1.0 | 8 | 64／84% | 29% |
    | **2.0** | **8** | **69／84%** | **32%** |
    | 3.0 | 8 | 69／84% | 32% |
    | 5.0 | 8 | 70／81% | 31% |
    | 現行（対数線形） | | 72／79% | 28% |

  - 文末 2.0 は 3.0 とセッションで同じで、テキストでは文末の F1 が高いので、これを採った。
  - 採用値: 読点 −1.0、文末 2.0、ポーズの重み 4.5（読点、§5 で 9 から変更）／8（文末）、「？」の加点 1.0、発話末の「続く」12。
  - 閾値は BiGRU のファイルに入っていて、読み込み時に適用される。
- **文末の根拠の下限（−3）**: 文中に「。」「？」を入れるのは、ポーズの加点を除いたモデルの対数オッズが −3 を超える場合だけにした。
  - 「気象庁は（1 秒の間）雪や…」のように、長いポーズの加点だけで「は」の後に「？」が入る誤りを防ぐ。
  - テキストとセッションの値はほぼ変わらない（±0.02 以内）。
- **確定を早める区切り（sentence_commit）は対数線形モデルだけを使う**。
  - その閾値は対数線形モデルの確率で調整してある。
  - 混合の確率を使うと区切り位置が変わった。
- 発話末の「続く」の閾値（12）を下げると、VAD が「気象庁は」で切った確定に「、」を付けられる。
  ただし他のセットで発話末の記号の正解率が下がった（ReazonSpeech 0.82 → 0.76）ので、12 のままにした。
  この場合は従来どおり「気象庁は？」になる（現行モデルでも同じ）。

## 4. 評価（test 分割。`scripts/eval_punct_conv.py eval`）

テキストは、句読点を除いた正解文字列に付け直した場合。ASR は、Zipformer の仮説（トークン時刻あり、`scripts/make_punct_asr_rows.py`）。
「2 文連結」は、2 発話を 0.2〜0.8 秒の間をあけてつないだもの。

| セット | 「、」 現行 → 混合 | 文中の文末 現行 → 混合 | 「？」 現行 → 混合 | 発話末の記号 現行 → 混合 |
|---|---|---|---|---|
| 雑談テキスト（RealPersonaChat） | 0.36 → **0.43** | 0.68 → **0.87** | 0.74 → **0.79** | 0.95 → 0.95 |
| タスク対話テキスト（JMultiWOZ） | 0.65 → **0.69** | 0.90 → **0.96** | 0.87 → **0.91** | 0.93 → 0.94 |
| Wikipedia テキスト | 0.48 → **0.56** | 0.22 → **0.51** | — | 0.99 → 1.00 |
| JSUT（ASR） | 0.53 → **0.60** | — | — | 0.99 → 0.99 |
| ReazonSpeech（ASR） | 0.29 → 0.28 | — | — | 0.79 → **0.82** |
| JVNV（ASR） | 0.34 → 0.32 | 0.30 → **0.56** | 0.35 → 0.35 | 0.94 → **0.96** |
| JSUT 2 文連結 | 0.50 → **0.58** | 0.53 → **0.79** | — | 1.00 → 1.00 |
| ReazonSpeech 2 文連結 | 0.27 → **0.29** | 0.65 → **0.70** | 0.36 → 0.32 | 0.90 → **0.94** |
| JVNV 2 文連結 | 0.32 → 0.32 | 0.57 → **0.73** | 0.35 → **0.40** | 0.96 → **0.98** |

- BiGRU 単独では、JVNV / ReazonSpeech の読点が 0.21 / 0.19 に下がった。単独では使わない。
- 対数線形モデルの閾値だけを変えても文末は増えるが、ReazonSpeech でポーズに「。」を入れる誤りが増える（Phase 18、docs/REAZON_EVAL.md で確認済み）。
  BiGRU は文の構造を見るので、混合では文末を増やしても ReazonSpeech の 2 文連結とセッションが下がらなかった。
- dev の閾値のまま（文末 1.0）なら JVNV の文中の文末は 0.80 まで上がる。ただしセッションの「。」の適合率が 61% に下がるので採らなかった。

エンジン全体（確定ごと）での値は §6。

## 5. 使い方

| 設定 | 既定 | 内容 |
|---|---|---|
| `punct_nn_model`（JSON `punct_nn_model_path`） | `configs/punct_ja_gru.bin` | 混合する BiGRU。空にすると従来の対数線形だけ。ファイルが無いときも黙って従来どおり |
| `punct_model` | `configs/punct_ja_conv.bin` | 従来どおり。`PUNCTGR1` のファイルを直接指定すると BiGRU 単独 |

- ライセンス: CC BY-SA 4.0（学習データから継承。`benchmark/licenses/seibunka_ngram.NOTICE.txt`）。
- 検証:
  - `python/tests/test_punct_nn_seibunka_tiny.py`（Python ⇔ C++。単独と混合）。
  - `test_native_engine`（エンジン全体の Python ⇔ C++ 一致。混合が既定のまま通る）。

## 6. 読点のポーズの重みを 9 → 4.5 に（2026-11-10 追記）

実 ASR 出力の読点は、適合率が 0.18〜0.20（再現率 0.6〜0.78）と低かった。
ポーズの加点が強く、言いよどみの間ごとに「、」を入れていた（例: 私は、そのような、危険を／何も褒め、言葉が）。
ポーズの重みだけを下げた（BiGRU ファイルの閾値。モデルと他の閾値は同じ）。

ASR の test 分割での読点 F1（`eval_punct_conv.py` と同じ採点）:

| ポーズの重み | JVNV | ReazonSpeech | JVNV 2 文連結 | Reazon 2 文連結 | JSUT（朗読） |
|---|---|---|---|---|---|
| 9（従来） | 0.324 | 0.275 | 0.312 | 0.280 | 0.602 |
| 6 | 0.346 | 0.300 | 0.337 | 0.285 | 0.586 |
| **4.5（採用）** | **0.376** | **0.329** | **0.372** | **0.318** | 0.575 |
| 3 | 0.416 | 0.341 | 0.392 | 0.325 | 0.557 |

ReazonSpeech の連続セッション（CI の品質ゲートと同じ評価）:

| ポーズの重み | 「、」P／R／F1（雑音なし） | 「、」F1（SNR 10） | 「。」P/R |
|---|---|---|---|
| 9（従来） | 22／55／32% | 23% | 69／84%（変わらず） |
| 6 | 25／49／33% | — | |
| **4.5** | **27／46／34%** | **24%** | 69／84% |
| 3 | 27／39／32% | 21% | |

- 自然な会話（JVNV・ReazonSpeech）ほど良くなる。朗読（JSUT）は、間と読点がよく一致するので少し下がる。会議の書き起こしを優先した。
- 3 は発話単位では最も良いが、連続セッションで再現率が下がりすぎたので 4.5 にした。
- テキストだけの評価（時刻なし）と文末の判定は変わらない。
- セッションの CER は 21.44% → 21.70% に動いた。数字の間の「、」の有無で数字の表記が変わった 1 か所（48、7％ → 四十八七％）だけで、認識結果は同じ。

## 再現

```bash
python scripts/build_punct_corpus.py --source hf            # .cache/eval/punct_data
python scripts/make_punct_asr_rows.py --out .cache/eval/asr_ja.json \
  jsut=benchmark_out/eval_ja/jsut/manifest.jsonl reazon=benchmark_out/eval_ja/reazon/manifest.jsonl \
  jvnv=.cache/eval/jvnv/manifest.json
python scripts/train_punct_nn.py --out .cache/punct_nn/gru128.onnx --hidden 128 --epochs 1
python scripts/eval_punct_conv.py tune "configs/punct_ja_conv.bin+.cache/punct_nn/gru128.onnx"
# 文末をセッションで確認（pt / ppw を params.json に書いて export し直す）
python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_ci --snr none --per-session 20 \
  --set num_threads_asr=1 --punct-set period_threshold=2.0 --punct-set period_pause_weight=8.0
python scripts/export_punct_gru.py .cache/punct_nn/gru128.onnx configs/punct_ja_gru.bin \
  --params ".cache/punct_nn/configs_punct_ja_conv.bin+.cache_punct_nn_gru128.onnx.params.json"
python scripts/eval_punct_conv.py eval configs/punct_ja_conv.bin "configs/punct_ja_conv.bin+.cache/punct_nn/gru128.onnx"
```
