# 評価コマンド（`python -m sherpa_embed_asr.eval`）

評価はすべて 1 つの入口から呼ぶ。`pip install -e ./python` 後は `sherpa-embed-asr-eval` でも同じ。

```bash
python -m sherpa_embed_asr.eval <command> [options]
python -m sherpa_embed_asr.eval              # コマンド一覧
python -m sherpa_embed_asr.eval der --help   # 1 コマンドのオプション
```

| command | 測るもの | 以前の入口（今も動く） |
|---|---|---|
| `rtf` | 1 本の WAV を流してイベントと RTF の要約 | `python -m sherpa_embed_asr.harness` |
| `cer` | JSUT / CV-JA の CER・RTF ゲート（`--ref/--hyp` でテキストだけの CER） | `python -m sherpa_embed_asr.cer_eval` |
| `der` | RTTM / reference.json に対する DER と合算 RTF | `python -m sherpa_embed_asr.der_eval` |
| `corpus` | ReazonSpeech を会議風につないだセッション評価（`fetch` / `run` / `gate`） | `python -m sherpa_embed_asr.corpus_eval` |
| `meeting` | 日本語会議セット（JVNV）の DER・cpCER・確定遅延 | `scripts/eval_ja_meeting.py` |
| `compare-suite` | 同じ WAV を whisper-diarization-suite でも測って並べる | `python -m sherpa_embed_asr.compare_suite` |

### 原因を調べるコマンド（以前は使い捨てのスクリプト）
| command | 調べるもの | 入力（既定） |
|---|---|---|
| `consistency` | 会議の確定文と話者ラベルの一致: 2 人分の発話を含む確定（`mixed_char_rate`）、文字が入る正解区間と違う話者のラベル（`label_wrong_char_rate_live` / `_relabeled`）、文字ゼロの区間、文字の出ない話者 | 会議セット `.cache/eval/ja_meet` |
| `boundaries` | 区切りの両側で同じ語が二重に出る件数を区切りの種類別に（話者交代 `change` / 早期・交代確定 `commit` / VAD `vad`）、片側が空の区切り、文字ゼロの区間 | `corpus fetch` のキャッシュ `.cache/reazon_test` |
| `errors` | CER の誤りの内訳: 欠落のみ・挿入のみ・読みが同じ・読みが 1〜2 音違い・読みが違う（LLM・辞書で直せる余地の見積もり。読みは製品のかな漢字表 `models/seibunka/kana_kanji.tsv` から付ける近似: 一般語は正しく、固有名詞は粗い） | `corpus run --dump` の出力フォルダ |
| `speakers` | 埋め込みモデルごとの話者の見分けやすさ: d′（同じ話者 vs 他の話者 / 同性の他の話者）、模擬会議での一括クラスタリングの正解率。そのまま / 会議全体の平均を引いた場合 | `.cache/eval/jvnv/manifest.json` |

## 評価データの置き場所
評価用のデータは `/tmp` ではなく **`<root>/.cache/eval/<名前>`**（git 管理外。再起動で消えない）に置く。
作成スクリプトの既定もここを向いている。

| データ | 作り方 | 置き場所 |
|---|---|---|
| ReazonSpeech 400 発話 | `python -m sherpa_embed_asr.eval corpus fetch --count 400 --cache .cache/reazon_test` | `.cache/reazon_test` |
| JVNV 話者クリップ（F1 F2 M1 M2） | `python scripts/fetch_jvnv_manifest.py --per-speaker 40` | `.cache/eval/jvnv`（`manifest.json` の `wav` はこのフォルダからの相対パス） |
| 日本語会議セット | `python scripts/make_ja_meeting_jvnv.py --files 10` | `.cache/eval/ja_meet` |
| 間の短い会議セット | `python scripts/make_ja_meeting_jvnv.py --files 10 --gap-min 0.02 --gap-max 0.1 --out-dir .cache/eval/ja_tight` | `.cache/eval/ja_tight` |
| 実音声会議（中国語・英語） | `git clone --depth 1 https://github.com/csukuangfj/sr-data .cache/eval/sr-data` → `scripts/make_real_voice_meeting.py` | `.cache/eval/sr-data`、`benchmark_out/real_voice` |
| 句読点の学習コーパス | `python scripts/build_punct_corpus.py` | `.cache/eval/punct_data`（作業用 `.cache/eval/punct_work`） |

`datasets-server.huggingface.co` に届かない環境（プロキシ）では、ReazonSpeech（`corpus fetch`）と JVNV（`fetch_jvnv_manifest.py`）は
huggingface.co にあるデータセットの parquet から同じ行順で読む（`pip install pyarrow`。parquet は `<cache>_parquet/`、
`.cache/eval/jvnv/parquet/` に保存）。

## 共通オプション（エンジンを動かすコマンド）

| オプション | 意味 |
|---|---|
| `--root` | モデル・設定の相対パスの基準（リポジトリ / 配布ルート） |
| `--config` | エンジン設定 JSON（既定 `configs/asr_default.json`。`der`・`meeting`・`consistency`・`boundaries` は `configs/asr_diarization.json`）。**指定したファイルが無ければエラー**（以前は黙って既定値で動いていた） |
| `--provider` | `cpu`（既定）/ `openvino:<config>`（opt-in） |
| `--set KEY=VALUE` | `AsrHarnessConfig` の項目を上書き（繰り返し可）。型は項目に合わせて変換し、無い項目名はエラー。例 `--set early_commit_sec=6 --set turn_commit=false` |

`der` では `--similarity` などの個別フラグより `--set` が後に効く。`meeting` は
`--dia KEY=VALUE` で `DiarizationConfig` の項目も上書きできる（従来の JSON 引数
`'{"dia.relabel_threshold": 0.5}'` も可）。

## 例

```bash
python -m sherpa_embed_asr.eval rtf testdata/fixtures/sample_16k.wav --quiet
python -m sherpa_embed_asr.eval cer --corpus jsut_basic5000 --limit 20 --json-out benchmark_out/cer.json
python -m sherpa_embed_asr.eval der --wav testdata/fixtures/multi_spk_synth_16k.wav \
  --rttm testdata/fixtures/multi_spk_synth_16k.rttm --regions --set parallel_workers=2
python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_ci --snr none,10 --set num_threads_asr=1 --out r.json
python -m sherpa_embed_asr.eval corpus gate --report r.json
python -m sherpa_embed_asr.eval meeting --set asr_unit=piece --dia relabel_threshold=0.5   # .cache/eval/ja_meet
python -m sherpa_embed_asr.eval consistency --json-out benchmark_out/consistency.json
python -m sherpa_embed_asr.eval boundaries --snr 10 --set diarization_change_cut=quietest
python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_test --snr none --dump benchmark_out/dump --out r.json
python -m sherpa_embed_asr.eval errors --dump benchmark_out/dump/run_snrnone
python -m sherpa_embed_asr.eval speakers --model models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --model models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
```

WAV は 16 bit PCM ならサンプリングレート・チャンネル数を問わない（モノラルに混合し、エンジンのレートへ
リサンプル。`sherpa_embed_asr.audio_io`）。
