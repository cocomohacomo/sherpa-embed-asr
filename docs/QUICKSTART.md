# sherpa-embed-asr クイックスタート（配布バンドル）

CPU だけで動く、日本語のストリーミング音声認識ライブラリです。話者分離（重なり発話・相槌つき）、句読点付与、
用語辞書に対応し、書き起こしを JSON / SRT / WebVTT / テキストで書き出せます。
Python・ネットワーク・環境変数は不要で、このフォルダを丸ごとコピーすれば動きます。

## 中身

| パス | 内容 |
|------|------|
| `lib/` / `bin/` | ネイティブライブラリとデモ。sherpa-onnx の C API と onnxruntime を同梱しているので、OS 側の別の版とは衝突しない |
| `include/sherpa_embed_asr/asr_c_api.h` | C ABI（C99 / C++ から使える） |
| `lib/cmake/sherpa_embed_asr/`、`lib/pkgconfig/sherpa-embed-asr.pc` | `find_package(sherpa_embed_asr)` / `pkg-config` 用 |
| `models/`、`configs/` | 既定構成で読むモデル（VAD・Zipformer 日本語・CAM++・segmentation-3.0）と句読点モデル |
| `bin/` | `asr_bundle_check`（同梱物の検査）、`asr_events_jsonl`（イベントを JSONL で出す）、`asr_demo_file` |
| `examples/c/` | 最小の C の利用例（WAV → SRT / JSON / テキスト） |
| `csharp/SherpaEmbedAsr/` | C# P/Invoke バインディング |
| `ベンチマーク起動.cmd` 他 | 同梱ベンチアプリ（Windows）。詳細は下節 |
| `python/` | Windows 配布: 埋め込み CPython（ベンチ用）。Linux 配布: 参照実装 wheel |
| `benchmark/` | ベンチ UI（suite 由来 MIT）+ Zipformer 接続 |
| `licenses/`、`sherpa_embed_asr_manifest.json` | 第三者ライセンス、全ファイルの sha256 |
| `docs/` | 設定（`CONFIG.md`）、会議中の修正（`REALTIME_FEEDBACK.md`）、話者ごとのマイク（`MULTICHANNEL_PLAN.md`）、自分の録音での評価（`USER_EVAL.md`）など |
| `scripts/eval_user_recordings.py` | 自分の録音で CER・話者別 CER を測る（`docs/USER_EVAL.md`） |

```bash
bin/asr_bundle_check          # "bundle: OK" なら同梱物はそろっている
```

## ベンチマークアプリ（Windows 同梱）

システム Python は不要です。フォルダ内の `python\python.exe` で動きます（ASR は **CPU** 既定、話者分離は **既定 OFF**）。

| 起動 | 内容 |
|------|------|
| `ベンチマーク起動.cmd` | ブラウザ版（推奨、`127.0.0.1`）。コンソールの画面を出さずに起動する。画面の「終了」でも、ブラウザのタブ・ウィンドウを閉じても（✗ など。再読み込みは除く）アプリごと終わる（閉じた知らせが届かないときも、画面が無いまま 5 分で終了）。もう動いていれば、その画面を開くだけ。ログ: `%LOCALAPPDATA%\sherpa-embed-asr\bench-web.log` |
| `asr-bench-web.cmd` | ブラウザ版をコンソールつきで起動（出力をその場で見るとき） |
| `asr-bench-console.cmd` | コンソール版 |
| `asr-bench.cmd` | ウィンドウ版（wx が無ければコンソール） |

### 利用者のデータ（ユーザーフォルダ）

画面で変えた設定・声紋・用語は、配布フォルダではなく**ユーザーフォルダ**に保存し、次の起動で戻します
（配布フォルダは読み取り専用や共有のことがあるため）。

| 場所 | |
|---|---|
| Windows | `%LOCALAPPDATA%\sherpa-embed-asr\` |
| Linux | `~/.local/share/sherpa-embed-asr/`（`$XDG_DATA_HOME`） |
| macOS | `~/Library/Application Support/sherpa-embed-asr/` |
| 変える | 環境変数 `SHERPA_EMBED_ASR_USER_DIR` |

| ファイル | 中身 |
|---|---|
| `settings.json` | デバイス、話者分離・声紋・会議向け閾値、テキスト処理（正文化など・複数チャンネル）、発話のまとめ方、会議中の用語（手で入れた語・訂正から学んだ語）、用語辞書の場所と強さ |
| `voiceprints.oed` | 声紋 DB（登録した話者の特徴量と名前）。以前の `<配布フォルダ>\.cache\bench\voiceprints.oed` は初回に移す |
| `terms.json` など | 画面で読み込んだ用語辞書 |
| `bench-web.log` | コンソール無しで起動したときの出力 |

- コマンドライン・環境変数で指定した項目はそちらが優先（保存した値は使わない）。`--no-user-settings` で設定を読まず保存もしない。
- 声紋 DB は生体情報。フォルダは本人だけが開ける場所（Windows の `%LOCALAPPDATA%`、Linux / macOS は 0700・ファイル 0600）。
  **ファイル自体は暗号化していない**（Windows のユーザーアカウントで守られる）。
- 消す: アプリを終了してからフォルダごと削除（設定は既定に、声紋は未登録に戻る）。
- リアルタイムの録音（「録音する」）は、これまでどおり一時フォルダに置き、終了時に消す（必要なものは画面から保存）。

話者分離を試す: `set ASR_ENABLE_DIARIZATION=1` のうえ起動、または `python benchmark\asr_bench.py --web --diarization`。
OpenVINO EP は default-on しません（`SHERPA_ONNX_OPENVINO=1` の opt-in）。

サンプル音声: `testdata\fixtures\mic_clip_5s.wav`。suite の CC BY-NC `samples/` は入れていません。
詳細は `benchmark/README.md`。

## C から使う

```bash
cmake -S examples/c -B /tmp/ex -DCMAKE_PREFIX_PATH="$PWD"
cmake --build /tmp/ex
/tmp/ex/transcribe meeting.wav srt > meeting.srt        # 16 kHz・モノラル・16 bit の WAV
```

または pkg-config で:

```bash
export PKG_CONFIG_PATH="$PWD/lib/pkgconfig"
cc app.c $(pkg-config --cflags --libs sherpa-embed-asr) -o app
```

最小の流れ（`examples/c/transcribe.c` 参照）:

```c
AsrConfig cfg; asr_config_init_defaults(&cfg); cfg.enable_diarization = 1;
AsrEngine* e = asr_engine_create_ex(&cfg, "emit_partials=0;dictionary=configs/terms.json");
asr_engine_set_callback(e, on_event, NULL);       /* FINAL / SPEAKER / OVERLAP / TURN / RELABEL … */
asr_engine_push_pcm(e, pcm, n);                   /* 16 kHz float、何回でも */
asr_engine_flush(e);                              /* 会議の終わり: 区間を確定し、話者を全体で見直す */
int len = asr_engine_export(e, "srt", NULL, 0);   /* 大きさを聞いてから */
asr_engine_export(e, "srt", buf, len + 1);
asr_engine_destroy(e);
```

- **モデルの場所**: ライブラリの場所から自動で見つかる（`root=` オプション → `SHERPA_EMBED_ASR_ROOT` → ライブラリのフォルダかその親 → カレント）
- **final イベント**: `char_times` / `char_count` に、`raw_text` の各文字（句読点を除く）の開始時刻（秒）が入る
- **話者の見直し**:
  - 会議中は 30 秒ごと（`live_relabel_sec`）に話者全体を分類し直し、以後の判定に反映する。その都度 `ASR_EVENT_RELABEL`（`text="live"`）を出す
  - flush 時に最終の見直し（`text="final"`）を出す。`asr_engine_export` はこの結果を反映した話者で書き出す
- **書き出し形式**: `json`（文字ごとの時刻つき）、`srt`、`vtt`、`txt`（話者ごとの段落）。`asr_engine_transcript_clear` で次の会議を始める
- **主なオプション**（`key=value;…`。全項目は `asr_c_api.h`）:
  - `dictionary=<用語 JSON>`、`hotwords_score=1.5`
  - `punct_model=configs/punct_ja_conv.bin`
  - `live_relabel_sec=30`
  - `asr_unit=segment`
  - `turn_commit=1`
  - `emit_partials=1`

## 会議中の修正・話者ごとのマイク（C API）

```c
/* 用語を会議の途中で足す（次の確定から効く。初回はビームサーチの認識器を裏で作る） */
asr_engine_set_hotwords(e, "落石\nヤンバルクイナ");
/* 確定文を利用者が直す（書き出しに反映。learn=1 で直した語を用語に追加） */
asr_engine_edit_final(e, t0, t1, "直した文", 1, added_json, sizeof added_json);
/* 話者の修正（RELABEL イベント text="user" で知らせる） */
asr_engine_rename_speaker(e, "spk_1", "田中");
asr_engine_merge_speakers(e, "spk_3", "spk_1");      /* 1 人が 2 人に分かれたとき */
asr_engine_move_segment(e, t0, t1, "spk_0", id, sizeof id);

/* 1 人 1 本のマイク（オーディオインターフェースの多チャンネル入力）:
   オプション input_mode=auto（または separate）で、回り込みを除いてマイクごとに文字起こし。
   重なった発言も両方取れ、話者 = マイク（ch_0, ch_1 …、channel_speakers=田中,佐藤 で名前） */
AsrEngine* m = asr_engine_create_ex(&cfg, "input_mode=auto");
asr_engine_push_pcm_interleaved(m, frames, n_frames, n_channels);   /* WAV / サウンドカードの並び */
```

- `input_mode`: `mix`（既定。平均して 1 チャンネル）／`separate`／`auto`（最初の約 3 秒の発話で判定。ステレオ録音機・ノート PC のマイクは mix）
- final / speaker / partial イベントの末尾に `channel`（チャンネル番号）。統計 JSON に `input_mode_used` など
- 模擬では話者別 CER 30.4% → 12〜14%（`docs/MULTICHANNEL_PLAN.md`）
- 自分の録音で測る: `python3 scripts/eval_user_recordings.py <フォルダ> --input-mode auto --report report.md`

## C# から使う

`csharp/SherpaEmbedAsr/` をプロジェクトに追加し、`lib/` の中身を実行ファイルの横に置く。

```csharp
using var asr = new AsrEngine(new AsrEngineOptions { EnableDiarization = true });
asr.Final += (_, e) => Console.WriteLine($"{e.SpkId}: {e.Text}  ({e.CharTimes.Length} chars timed)");
asr.PushPcm(samples); asr.Flush();
// 話者ごとのマイク（options に input_mode=auto）: asr.PushPcmInterleaved(frames, channels); e.Channel でチャンネル番号
File.WriteAllText("meeting.srt", asr.Export("srt"));
```

## Python から使う（参照実装）

```bash
pip install python/sherpa_embed_asr_harness-*.whl
```

```python
from pathlib import Path
from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr
cfg = AsrHarnessConfig.from_json("configs/asr_diarization.json").resolve(Path("."))
eng = SimulateStreamingAsr(cfg); eng.init()
for chunk in chunks: eng.push_pcm(chunk)
eng.flush()
eng.transcript.save("meeting.srt")      # .json / .vtt / .txt も
```

## ライセンス

- **ライブラリのコード**: リポジトリのライセンスに従う
- **同梱モデル・データ**: `licenses/` を参照
- **句読点モデル**: `configs/punct_ja_conv.bin` は **CC BY-SA 4.0**。CC0 で構成したい場合は `punct_model=configs/punct_ja_cv.tsv` を指定する
