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

## 共通オプション（エンジンを動かすコマンド）

| オプション | 意味 |
|---|---|
| `--root` | モデル・設定の相対パスの基準（リポジトリ / 配布ルート） |
| `--config` | エンジン設定 JSON（既定 `configs/asr_default.json`。`der`・`meeting` は `configs/asr_diarization.json`）。**指定したファイルが無ければエラー**（以前は黙って既定値で動いていた） |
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
python -m sherpa_embed_asr.eval meeting --dir /tmp/ja_meet --set asr_unit=piece --dia relabel_threshold=0.5
```

WAV は 16 bit PCM ならサンプリングレート・チャンネル数を問わない（モノラルに混合し、エンジンのレートへ
リサンプル。`sherpa_embed_asr.audio_io`）。
