# Phase 13 — 捨てない並列ストリーミングと残課題の実装

## 結論（2026-10-31）

| 項目 | 判定 |
|------|------|
| 追いつかない時に捨てる処理 | **廃止**。入力はディスクへ退避（spill）し順番どおり処理。縮退は partial（途中経過）だけ |
| 並列化 | utterance を段に分割し、無状態段をスレッドプールで並列。**逐次と出力完全一致**（実モデルで検証）、3 並列で 1.8–2.0 倍 |
| 過負荷（1 コア・10 倍速投入・108 s） | 新: 確定文 33 / 152 文字 = オフライン参照と同一、24.4 s。前回 commit: 16 / 57 文字 |
| Phase 12 残課題 | 録音・ジャーナル/復旧・再接続・一時停止・spill・例外階層/診断・辞書/句読点を実装。C ABI 移植は未 |

## 並列化の設計

計測（CPU 4 コア, 5 s 区間×12）:

| 方式 | 時間 |
|------|-----:|
| 認識器 1 個・ORT 内部 2 スレッド・逐次 | 3.02 s |
| 認識器 1 個・ORT 内部 4 スレッド・逐次 | 2.89 s |
| `decode_streams` バッチ | 3.80 s |
| **認識器 1 個を 2 Python スレッドで共有（内部 1 スレッド）** | **1.80 s** |

sherpa-onnx は `decode_stream` / 話者埋め込み計算中に GIL を解放し、ORT セッションは並行 `Run` が安全
（34 区間で逐次と文字列完全一致・埋め込み差 0.0）。認識器は 1 個 ≈ 270 MB なので**共有**し、
プロセス並列（認識器×N の RAM）は 3.8 GB 機では採らない。区間内並列（ORT intra-op）より
**区間間並列**が効く。

```
 push() ─► SpillBuffer (RAM→disk) ─► [A] VAD・区間確定 (session worker, 順序)
                                          │ _UtteranceJob(seq)
                                          ▼
                       [B] pool: _analyze_job  (窓埋め込み・変化点・segmentation) 無状態
                                          ▼
                       [C] label thread: _label_job (オンライン話者クラスタ) 順序
                                          ▼
                       [D] pool: _run_asr per piece 無状態
                                          ▼
                       [E] emit thread: _emit_job (final/speaker/overlap/turn/journal) 順序
```

- `OnlineSpeakerClusterer.label_segment` を `analyze()`（無状態）+ `label_analyzed()`（順序）に分割
- 状態を持つのは C（クラスタ）と E（ターン結合・metrics）だけで、どちらも単一スレッド → 決定的
- `max_pending`（既定 32 区間）で RAM を上限化。超えると A がブロック → 入力は spill に溜まる（捨てない）
- partial は「待ち final が無いときだけ」プールへ（使い捨てなので負荷時は自然に止まる）
- community-1 ラベラーはスレッド非安全のため自動で逐次
- `parallel_workers`: 1=逐次, 0=自動（コア数−1, 最大 4）。製品設定 `asr_diarization.json` は 0

分散（複数マシン）への拡張点: B と D は入力（音声）だけに依存する純関数なので、
RPC / プロセスプールへ置き換え可能。C・E は 1 箇所に残す。今回は単一機で十分な速度が出るため未実装。

## 捨てない（zero-loss）

| | Phase 12 | Phase 13 |
|---|---|---|
| バックログ上限超え | 同じ長さの無音に置換（`audio_dropped`） | `SpillBuffer` で一時ファイルへ（5 分ごとの部分、読み終えたら削除） |
| 縮退 Lv1 | partial + segmentation 停止 | partial のみ停止 |
| 縮退 Lv2 | 話者割当も停止 | 同上（finals・話者・重なりは常に処理） |
| 最終手段 | — | ディスク不可 / `max_spill_seconds`(4 h) 超過時のみ無音置換＋`audio_lost` |
| `PushResult` | QUEUED / DROPPED / FAILED | QUEUED / **SPILLED** / PAUSED / LOST / FAILED |

## 過負荷試験

`taskset -c 0`（1 コア）で `real_voice_7spk_s3`（108 s, 7 話者）を 10 倍速で `push()`:

| 経路 | finals | 文字数 | 終了まで |
|------|------:|------:|------:|
| 参照: オフライン逐次 | 33 | 152 | — |
| 前回 commit の StreamingSession | 16 | 57 | 62.5 s |
| 新 StreamingSession（逐次） | **33** | **152** | 37.8 s |
| 新 StreamingSession（並列 自動） | **33** | **152** | **24.4 s** |

前回版は破棄秒数 0 と報告しつつ文字が減った。縮退 Lv2 で話者分割が止まり、結合された長区間を
一括 ASR したためと推測（未検証）。新版は縮退しても分割・ASR を省かないので参照と同一。

## 品質の回帰確認（重なり＋相槌セット, E2E, 並列 自動）

DER 0.294 / 重なり区間 DER 0.431 / 重なり P 0.81 R 0.57 / 相槌ヒット 0.525 — **Phase 12 と同値**
（並列でも出力が同一のため）。`rtf_combined` は 0.198 → 0.286 になるが、これは区間ごとの
壁時計の**合計**÷音声長で、並列時は競合で各区間の時間が伸びる分だけ大きく出る。実際の経過時間は
上表のとおり短縮（スループット指標は経過時間 ÷ 音声長で見る）。

## 実装した残課題

| 機能 | モジュール | 内容 |
|------|-----------|------|
| 録音 WAV | `recorder.AudioRecorder` | 16 bit/16 kHz、2 s ごとにヘッダ更新＋fsync（異常終了でも再生可）、上書き拒否 |
| ジャーナル / 復旧 | `journal.Journal`, `recover_segments` | final ごとに JSONL＋fsync。復旧はジャーナル末尾以降の録音だけ再文字起こし（`recovered: true`） |
| マイク再接続 | `capture.ReconnectingCapture`, `sounddevice_opener` | 例外・終了・3 s 無音で再オープン、途切れた時間は無音で埋めて時刻維持。sounddevice は任意 |
| 一括 | `live.LiveTranscriber` | 取り込みスレッド → セッション（spill・録音・ジャーナル・一時停止） |
| 一時停止 | `StreamingSession.pause/resume` | 停止中は録音にも文字起こしにも入れない（時刻は詰める） |
| 例外・診断 | `errors` | `SherpaEmbedAsrError`（`retryable`）、`ModelNotReadyError`(⊂FileNotFoundError) 等。警告は `Diagnostic(code,message,source)` として `engine.diagnostics` / `on_diagnostic` |
| 用語辞書 | `textpost.TermDictionary` | Suite JSON 形式、1 回の正規表現で置換（連鎖なし）、同一文字種の語中には当てない |
| 句読点 | `textpost.punctuate_rule` | 文末に「。」/「？」（依存なし）。`raw_text` に元テキスト |

## 未対応
- ネイティブ C ABI への移植（Python が参照実装）
- 複数マシン分散（拡張点のみ）
- 長い結合区間の途中確定（遅延 p90 の改善）
- 実会議 JA 音声・目標 PC（i5-10310U）での再計測
