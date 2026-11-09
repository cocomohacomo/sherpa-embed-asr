# LLM 精度向上インターフェース（スキーマ `sherpa-embed-asr.llm-context/1`）

LLM（ローカル GGUF / ONNX、クラウド API など）で書き起こしの精度を上げるための**受け渡しの約束**。
エンジンは確定ごとに、LLM の推論に役立つ情報（確信度・かな読み・用語辞書・時刻・話者）をまとめて流す。
**出力のみ**: エンジンへの戻り値・修正の受け口は無く、確定文・書き起こし（`engine.transcript`）はエンジン側では変わらない。
LLM の実行・プロンプト・モデル選択・結果の扱い（表示・保存・差し替え）はすべて利用側が行う。

既定は OFF（`llm_context=false`）。OFF のときイベントは一切変わらない。
Python エンジンと C++ エンジン（C ABI / C#）の両方が同じレコードを出す（`tests/test_native_engine.py` で一致を確認）。

## 有効化
```json
{ "llm": { "context": true, "low_logprob": -0.5, "reading": "auto" } }
```
| 設定（Python 名） | 既定 | 意味 |
|---|---|---|
| `llm_context` | false | `llm_session` / `llm_context` を出し、確定に `id` を付ける |
| `llm_context_low_logprob` | -0.5 | トークンの対数確率がこれ未満の文字範囲を「低確信度」として列挙 |
| `llm_context_reading` | `auto` | かな読み: `auto`（`pykakasi` があれば使う。`pip install -e "./python[llm]"`）/ `off` |

読みは参考情報（pykakasi は「入った」→「いっった」のような誤りがある）。MeCab / UniDic などを持つ利用側は
`engine.set_llm_reading_provider(fn)`（`str -> str`）で差し替える。

## エンジン → LLM

### `llm_session`（`init()` 時に 1 回）
```json
{"type": "llm_session", "schema": "sherpa-embed-asr.llm-context/1", "language": "ja",
 "asr_model": "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01", "sample_rate": 16000,
 "dictionary": [{"term": "クバネティス", "reading": "くばねてぃす", "aliases": ["kube"], "boost": null}]}
```
`engine.llm_session()` でいつでも取り直せる。

### `llm_context`（確定 1 件ごと、`final` の直後、同じ `id`。例は一部省略・説明用に値を整えている）
```json
{"type": "llm_context", "schema": "sherpa-embed-asr.llm-context/1", "id": 2,
 "t0": 1.79, "t1": 8.298, "speech_t0": 2.14, "speech_t1": 7.73,
 "speaker": "spk_1", "overlapped": false, "backchannel": false,
 "text": "部屋に入った瞬間、異臭がして、私は気持ち悪くなってしまった。",
 "raw_text": "部屋に入った瞬間異臭がして私は気持ち悪くなってしまった",
 "cut_end": false,
 "tokens": [{"text": "部", "t": 1.79, "logprob": -0.2417}, {"text": "屋", "t": 1.97, "logprob": -0.0042}],
 "confidence": {"mean_logprob": -0.1089, "min_logprob": -0.461, "low": [[12, 14]]},
 "reading": "へやにはいったしゅんかん…",
 "dictionary_edits": [{"from": "たかだのばば", "to": "高田馬場", "kind": "reading"}],
 "postprocess": {"punctuation": "model", "numerals": "digits"}}
```
| フィールド | 内容 | LLM での使い道 |
|---|---|---|
| `id` | 確定の通し番号（エンジンの寿命の間一意。`final` にも同じ `id`） | `final` との対応付け |
| `t0` `t1` / `speech_t0` `speech_t1` | 認識に使った区間 / VAD の発話区間（秒、絶対） | 前後の文脈の取得、音声 LLM での聞き直し範囲 |
| `speaker` `overlapped` `backchannel` | 話者（会議中のラベル）、重なり、相槌 | 話者ごとの文脈、相槌の扱い |
| `text` / `raw_text` | 表示用の確定文（句読点・辞書・数字の後処理後） / 認識そのまま | 修正の対象 / 後処理前の根拠 |
| `cut_end` | 文の途中で区切られた（発話が続く） | 文末記号を付けない、次の確定と合わせて扱う |
| `tokens` | デコーダの単位ごとの文字・開始時刻（絶対）・対数確率 | 低確信度の箇所だけ直す |
| `confidence` | 平均・最小の対数確率、低確信度の文字範囲 `[a, b)`（`raw_text` の添字） | 修正するかどうかの判断 |
| `reading` | `raw_text` のかな読み（null 可） | 同音異字・変換違いの修正、辞書の読みとの照合 |
| `dictionary_edits` | 辞書で行った置き換え（`alias` / `reading` / `fuzzy`） | 辞書の誤置換の見直し |
| `postprocess` | 句読点・数字の後処理モード | 表記方針の把握 |

## 利用側での LLM 結果の扱い
エンジンは LLM の結果を受け取らない。利用側は `id` で `final` と `llm_context` を対応付け、LLM の修正案を
自分の表示・保存に反映する（エンジンの `transcript` の書き出しは認識結果のまま）。

LLM が内容を勝手に書き換えないよう、受け入れ判定の補助関数を用意している（任意。エンジンは呼ばない）:
```python
from sherpa_embed_asr.llm_context import check_correction
ok, reason = check_correction(ctx["text"], proposal, "punctuation")      # 句読点だけ
ok, reason = check_correction(ctx["text"], proposal, "terms", dictionary) # 辞書の用語だけ
```
| `kind` | 受け入れ条件 |
|---|---|
| `punctuation` | 句読点・空白以外の文字が 1 つも変わらない |
| `terms` | 変わった範囲がすべて、修正案の中の**辞書の用語 1 つの中**に収まる（それ以外の語の変更・削除は不可） |
| `free` | 条件なし（利用側が「提案」として扱う前提） |

## 精度向上の見込み（docs/DIAR_SAME_GENDER.md と同じデータでの誤り分析）
ReazonSpeech 400 発話（CER 13.28 %）の誤り 1,229 字の内訳: 読みが大きく違う 33 %、欠落のみ 30 %、挿入のみ 29 %、
読みが 1〜2 音違い 5 %、読みが同じ 4 %。文字列だけを見て直す LLM の余地は約 1 割（CER で最大 1 ポイント程度）。
有望なのは、`punctuation` ガードでの読点の付与（現状「、」F1 約 22 %）、`terms` ガードでの用語の修正、
`t0`〜`t1` の音声を音声 LLM で聞き直す方式（欠落・聞き間違いにも届く）。自由な書き換えは CER を悪化させやすい。
再現: `eval corpus run --dump <dir>` のあと `eval errors --dump <dir>/run_snrnone`（docs/EVAL.md）。

## C ABI / C#
- オプション `llm_context=1`、`llm_low_logprob=-0.5`（設定ファイルの `llm.context` / `llm.low_logprob`）。
- `ASR_EVENT_LLM_CONTEXT`（= 10、C# `AsrEventType.LlmContext`）: 各 `final` の直後に 1 件、`text` に `llm_context` の JSON。
  `id` は 1 から連番（`reset` でも戻らない）。出力のみで、修正を戻す関数は設けない。
- `asr_engine_llm_session_json`（C# `AsrEngine.LlmSessionJson()`）: `llm_session` の JSON。ホストが最初に一度送る。
- かな読み（`reading`）は C++ では `null`。ホストが付ける（Python の `NativeStreamingAsr` は `llm.reading` に従い pykakasi で付ける）。

## 次段階（未実装）
- 会話の文脈（直前の確定）を含めた LLM 呼び出しの参照実装（`polish` の非同期ワーカーの流用）と、その評価コマンド。
