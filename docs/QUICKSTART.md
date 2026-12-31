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

### 設定の引き継ぎ（ユーザーフォルダ）

画面で変えた設定・声紋・用語は **`%LOCALAPPDATA%\sherpa-embed-asr\`** に保存し、次の起動で引き継ぎます
（Linux `~/.local/share/sherpa-embed-asr/`、macOS `~/Library/Application Support/sherpa-embed-asr/`、
環境変数 `SHERPA_EMBED_ASR_USER_DIR` で変更可）。

| ファイル | 中身 |
|---|---|
| `settings.json` | デバイス、話者分離・声紋・会議向け閾値、テキスト処理（正文化など・複数チャンネル）、発話のまとめ方、会議中の用語（手で入れた語・訂正から学んだ語）、用語辞書の場所と強さ |
| `voiceprints.oed` | 声紋 DB。**AES-256-GCM で暗号化**（Windows は DPAPI でこのユーザー専用。[VOICEPRINT_ENCRYPTION.md](VOICEPRINT_ENCRYPTION.md)）。以前の `.cache\bench\` のものは初回に移して暗号化する |
| `terms.json` など | 画面で読み込んだ用語辞書 |
| `sessions\<日時-番号>\` | **保存した文字起こし**（`session.json` = 行・話者・直した文、`audio.wav` = その音声 16 kHz）。終わったファイル・リアルタイムごとに 1 つ |
| `bench-web.log` | コンソール無しで起動したときの出力 |

- コマンドライン・環境変数で指定した項目はそちらが優先。`--no-user-settings` で設定を読まず保存もしない。
- 声紋は「声紋」タブの一覧から**人ごとに抹消**できる（DB ファイルからもすぐ消える）。
- 文字起こしは、ファイルタブの「**履歴**」に並ぶ。「開く」で、直した文・話者ごと表示し直し、▶ で聞き直せる（開いたものを直すと自動で保存）。「削除」で文字起こしと音声を消す。`--no-save-transcripts` で保存しない。
  文字起こしと音声は暗号化していない（本人だけが読めるフォルダ・ファイル権限）。共有 PC では使い終わったら削除する。
- 初期状態に戻す: アプリを終了してフォルダを削除。

### 途中の文と確定文

話している間の文（途中の文）は、確定文の並びの新しい端（新しい順なら一番上）に点線の枠で出し、確定するとその行が確定文に置き換わります。
同時に話している人がいれば（話者ごとのマイク）、人ごとに途中の行が並びます。

### 保存（TXT・SRT・コピー）

ファイルもリアルタイムも、右の「表示と保存」から **TXT 保存・SRT 保存・コピー** ができます。リアルタイムは録音中でも、それまでの確定文を保存できます（途中の文は含みません）。

### 確定文の再生（▶）

文字起こしの各行の **▶** で、その区間の音声を再生します（もう一度押すと止まる）。話者ごとのマイクの入力では、その人のマイクの音を流します。
ファイルは 16 kHz に変換したもの、リアルタイムはマイクの音（「録音する」がオフでも再生用に一時フォルダに置く）を使い、**アプリの終了時に消します**（文字起こしが終わると、その音声の写しを「履歴」に保存します）。

話者分離を試す: `set ASR_ENABLE_DIARIZATION=1` のうえ起動、または `python benchmark\asr_bench.py --web --diarization`。
認識は CPU の ONNX Runtime だけです。OpenVINO は使いません。

サンプル音声: `testdata\fixtures\ja_synth_5s.wav`。suite の CC BY-NC `samples/` は入れていません。
詳細は `benchmark/README.md`。

## C から使う

```bash
cmake -S examples/c -B /tmp/ex -DCMAKE_PREFIX_PATH="$PWD"
cmake --build /tmp/ex
/tmp/ex/transcribe meeting.wav srt > meeting.srt        # モノラル・16 bit の WAV（サンプルレートは自由）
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
asr_engine_push_pcm(e, pcm, n);                   /* float、何回でも（16 kHz 以外は cfg.sample_rate に。変換は中で行う） */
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
  - `emit_partials=1`: 話している途中の文字も `ASR_EVENT_PARTIAL` で出す（既定は 0 = 確定だけ。CPU が増える）

## 会議中の修正・話者ごとのマイク（C API）

```c
/* 用語を会議の途中で足す（次の確定からデコーダに即反映。Init からビーム探索） */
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
pip install python/sherpa_embed_asr-*.whl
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
- **句読点モデル**: `configs/punct_ja_conv.bin`・`punct_ja_gru.bin`（既定で使う）は **CC BY-SA 4.0**。再配布するときは `licenses/punct_ja_conv.NOTICE.txt` を付ける。使わない場合は `punctuation=rule` にして 2 ファイルを外す
